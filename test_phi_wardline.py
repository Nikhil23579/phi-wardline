#!/usr/bin/env python3
"""Tests for phi_wardline. Stdlib unittest only.

Run: python3 -m unittest test_phi_wardline -v
"""
import copy
import json
import os
import unittest

import phi_wardline as pw

HERE = os.path.dirname(os.path.abspath(__file__))


def frag(fid, source="portal", ids=None, attrs=(), consent=None, truth=None):
    return pw.Fragment(fid, source, ids or {}, tuple(attrs),
                       consent or {}, ground_truth_id=truth)


def member_cluster(consent=None, attrs=(), dob="1990-04-02",
                   quarantined=False):
    base_attrs = [pw.Attribute("first_name", "Maya", "contact", "portal")]
    cluster = pw.Cluster(
        "C-test",
        (frag("F-1", ids={"member_id": "MBR-1", "dob": dob,
                          "email": "maya@example.invalid"},
              attrs=base_attrs + list(attrs),
              consent=consent or {"general_marketing": ("opt_in", 100),
                                  "care_management": ("opt_in", 100),
                                  "refill_reminder": ("unknown", 100)}),),
        quarantined=quarantined,
        quarantine_reason="test" if quarantined else "")
    return cluster


def campaign(name="c", purpose="general_marketing",
             destination="email_marketing", field_name="self_declared_interest",
             value="yoga", fields=("first_name", "email")):
    return pw.Campaign(name, purpose, destination, field_name, value,
                       tuple(fields))


class SchemaTests(unittest.TestCase):
    def test_unknown_classification_rejected(self):
        with self.assertRaises(pw.SchemaError):
            pw.Attribute("x", "y", "secret", "portal")

    def test_unknown_source_rejected(self):
        with self.assertRaises(pw.SchemaError):
            frag("F-1", source="data_broker")

    def test_unknown_consent_purpose_rejected(self):
        with self.assertRaises(pw.SchemaError):
            frag("F-1", consent={"everything": ("opt_in", 1)})

    def test_invalid_consent_value_rejected(self):
        with self.assertRaises(pw.SchemaError):
            frag("F-1", consent={"general_marketing": ("maybe", 1)})

    def test_unknown_campaign_purpose_rejected(self):
        with self.assertRaises(pw.SchemaError):
            campaign(purpose="growth_hacking")

    def test_validate_fragment_round_trip(self):
        rec = {"fragment_id": "F-1", "source": "claims",
               "identifiers": {"member_id": "MBR-1"},
               "attributes": [{"name": "diagnosis_category",
                               "value": "diabetes",
                               "classification": "diagnosis"}],
               "consent": {"general_marketing": {"value": "opt_out",
                                                  "ts": 5}}}
        f = pw.validate_fragment(rec)
        self.assertEqual(f.attributes[0].source, "claims")
        self.assertEqual(f.consent["general_marketing"], ("opt_out", 5))

    def test_validate_fragment_missing_keys(self):
        with self.assertRaises(pw.SchemaError):
            pw.validate_fragment({"source": "portal"})


class IdentityTests(unittest.TestCase):
    def test_same_member_id_merges_across_sources(self):
        frags = [frag("F-1", "portal", {"member_id": "MBR-1"}),
                 frag("F-2", "claims", {"member_id": "MBR-1"}),
                 frag("F-3", "pharmacy", {"member_id": "MBR-1"})]
        self.assertEqual(len(pw.stitch_guarded(frags)), 1)

    def test_email_plus_dob_merges_without_member_id(self):
        frags = [frag("F-1", "portal", {"email": "a@example.invalid",
                                        "dob": "1990-01-01"}),
                 frag("F-2", "claims", {"member_id": "MBR-1",
                                        "email": "a@example.invalid",
                                        "dob": "1990-01-01"})]
        self.assertEqual(len(pw.stitch_guarded(frags)), 1)

    def test_shared_household_email_phone_never_merges_spouses(self):
        shared = {"email": "house@example.invalid", "phone": "555-0101"}
        frags = [frag("F-1", ids={**shared, "member_id": "MBR-1",
                                  "dob": "1990-04-02"}),
                 frag("F-2", ids={**shared, "member_id": "MBR-2",
                                  "dob": "1988-11-19"})]
        self.assertEqual(len(pw.stitch_guarded(frags)), 2)
        self.assertEqual(len(pw.stitch_naive(frags)), 1)  # the trap

    def test_twins_do_not_merge(self):
        shared = {"phone": "555-0101", "dob": "2000-05-05",
                  "last_name": "Reyes"}
        frags = [frag("F-1", ids={**shared, "member_id": "MBR-1",
                                  "first_name": "Ana"}),
                 frag("F-2", ids={**shared, "member_id": "MBR-2",
                                  "first_name": "Ben"})]
        self.assertEqual(len(pw.stitch_guarded(frags)), 2)
        self.assertEqual(len(pw.stitch_naive(frags)), 1)

    def test_member_id_conflict_blocks_email_dob_bridge(self):
        # Same email+dob but two distinct member ids: conflict guard wins.
        shared = {"email": "a@example.invalid", "dob": "1990-01-01"}
        frags = [frag("F-1", ids={**shared, "member_id": "MBR-1"}),
                 frag("F-2", ids={**shared, "member_id": "MBR-2"})]
        self.assertEqual(len(pw.stitch_guarded(frags)), 2)

    def test_ambiguous_household_fragment_quarantined(self):
        shared = {"email": "house@example.invalid"}
        frags = [frag("F-1", ids={**shared, "member_id": "MBR-1",
                                  "dob": "1990-04-02"}),
                 frag("F-2", ids={**shared, "member_id": "MBR-2",
                                  "dob": "1988-11-19"}),
                 frag("F-3", "wellness_app", dict(shared))]
        clusters = pw.stitch_guarded(frags)
        quarantined = [c for c in clusters if c.quarantined]
        self.assertEqual(len(clusters), 3)
        self.assertEqual(len(quarantined), 1)
        self.assertEqual(quarantined[0].fragments[0].fragment_id, "F-3")

    def test_unambiguous_app_fragment_not_quarantined(self):
        frags = [frag("F-1", ids={"member_id": "MBR-1",
                                  "email": "a@example.invalid",
                                  "dob": "1990-01-01"}),
                 frag("F-2", "wellness_app",
                      {"email": "a@example.invalid"})]
        clusters = pw.stitch_guarded(frags)
        self.assertFalse(any(c.quarantined for c in clusters))

    def test_ground_truth_id_is_never_read_by_stitching(self):
        shared = {"email": "house@example.invalid", "phone": "555-0101"}
        frags = [frag("F-1", ids={**shared, "member_id": "MBR-1",
                                  "dob": "1990-04-02"}, truth="P-1"),
                 frag("F-2", ids={**shared, "member_id": "MBR-2",
                                  "dob": "1988-11-19"}, truth="P-2")]
        before = [sorted(f.fragment_id for f in c.fragments)
                  for c in pw.stitch_guarded(frags)]
        relabelled = copy.deepcopy(frags)
        for f in relabelled:
            f.ground_truth_id = "P-same-for-both"
        after = [sorted(f.fragment_id for f in c.fragments)
                 for c in pw.stitch_guarded(relabelled)]
        self.assertEqual(before, after)


class ConsentTests(unittest.TestCase):
    def test_latest_timestamp_wins_stale_opt_in_does_not_resurrect(self):
        cluster = pw.Cluster("C", (
            frag("F-1", consent={"general_marketing": ("opt_out", 200)}),
            frag("F-2", consent={"general_marketing": ("opt_in", 100)})))
        self.assertEqual(cluster.consent_for("general_marketing"),
                         "opt_out")

    def test_tie_fails_closed_to_opt_out(self):
        cluster = pw.Cluster("C", (
            frag("F-1", consent={"general_marketing": ("opt_in", 100)}),
            frag("F-2", consent={"general_marketing": ("opt_out", 100)})))
        self.assertEqual(cluster.consent_for("general_marketing"),
                         "opt_out")

    def test_marketing_unknown_denied(self):
        cluster = member_cluster(
            consent={"general_marketing": ("unknown", 100)},
            attrs=[pw.Attribute("self_declared_interest", "yoga",
                                "self_declared", "portal")])
        decision = pw.evaluate_guarded(cluster, campaign())
        self.assertFalse(decision.allowed)
        self.assertIn("CONSENT_UNKNOWN_MARKETING", decision.codes)

    def test_care_consent_does_not_substitute_for_marketing(self):
        cluster = member_cluster(
            consent={"general_marketing": ("unknown", 100),
                     "care_management": ("opt_in", 100)},
            attrs=[pw.Attribute("self_declared_interest", "yoga",
                                "self_declared", "portal")])
        self.assertFalse(pw.evaluate_guarded(cluster, campaign()).allowed)

    def test_care_unknown_allowed_opt_out_denied(self):
        attrs = [pw.Attribute("diagnosis_category", "diabetes",
                              "diagnosis", "claims")]
        care = campaign(purpose="care_management", destination="care_team",
                        field_name="diagnosis_category", value="diabetes",
                        fields=("first_name", "phone",
                                "diagnosis_category"))
        unknown = member_cluster(
            consent={"care_management": ("unknown", 100)}, attrs=attrs)
        self.assertTrue(pw.evaluate_guarded(unknown, care).allowed)
        opted_out = member_cluster(
            consent={"care_management": ("opt_out", 100)}, attrs=attrs)
        decision = pw.evaluate_guarded(opted_out, care)
        self.assertFalse(decision.allowed)
        self.assertIn("CONSENT_OPT_OUT", decision.codes)


class SensitiveSuppressionTests(unittest.TestCase):
    def test_sensitive_diagnosis_marketing_denied_despite_opt_in(self):
        cluster = member_cluster(attrs=[
            pw.Attribute("diagnosis_category", "mental_health",
                         "diagnosis", "claims")])
        c = campaign(purpose="condition_marketing",
                     field_name="diagnosis_category", value="mental_health")
        decision = pw.evaluate_guarded(cluster, c)
        self.assertFalse(decision.allowed)
        self.assertIn("SENSITIVE_CONDITION_TARGETING", decision.codes)
        self.assertIn("CONDITION_MARKETING_PROHIBITED", decision.codes)
        self.assertTrue(pw.evaluate_naive(cluster, c).allowed)  # the leak

    def test_non_sensitive_diagnosis_still_barred_from_marketing(self):
        cluster = member_cluster(attrs=[
            pw.Attribute("diagnosis_category", "diabetes",
                         "diagnosis", "claims")])
        c = campaign(field_name="diagnosis_category", value="diabetes")
        decision = pw.evaluate_guarded(cluster, c)
        self.assertFalse(decision.allowed)
        self.assertIn("CLINICAL_PREDICATE_IN_MARKETING", decision.codes)

    def test_medication_proxy_denied(self):
        cluster = member_cluster(attrs=[
            pw.Attribute("medication_class", "antidepressant",
                         "medication", "pharmacy")])
        c = campaign(field_name="medication_class", value="antidepressant")
        self.assertFalse(pw.evaluate_guarded(cluster, c).allowed)

    def test_provider_specialty_proxy_denied(self):
        cluster = member_cluster(attrs=[
            pw.Attribute("provider_specialty", "oncology",
                         "provider_specialty", "claims")])
        c = campaign(field_name="provider_specialty", value="oncology")
        self.assertFalse(pw.evaluate_guarded(cluster, c).allowed)

    def test_clinically_inferred_interest_denied_self_declared_allowed(self):
        inferred = member_cluster(attrs=[
            pw.Attribute("condition_interest", "diabetes_support",
                         "clinical_inferred", "claims")])
        declared = member_cluster(attrs=[
            pw.Attribute("condition_interest", "diabetes_support",
                         "self_declared", "portal")])
        c = campaign(field_name="condition_interest",
                     value="diabetes_support")
        self.assertFalse(pw.evaluate_guarded(inferred, c).allowed)
        self.assertTrue(pw.evaluate_guarded(declared, c).allowed)
        # Flattened, the naive baseline cannot tell them apart.
        self.assertTrue(pw.evaluate_naive(inferred, c).allowed)

    def test_self_declared_basis_survives_duplicate_inference(self):
        cluster = member_cluster(attrs=[
            pw.Attribute("condition_interest", "diabetes_support",
                         "self_declared", "portal"),
            pw.Attribute("condition_interest", "diabetes_support",
                         "clinical_inferred", "claims")])
        c = campaign(field_name="condition_interest",
                     value="diabetes_support")
        self.assertTrue(pw.evaluate_guarded(cluster, c).allowed)

    def test_third_party_sharing_always_denied(self):
        cluster = member_cluster(attrs=[
            pw.Attribute("diagnosis_category", "substance_use",
                         "diagnosis", "claims")])
        c = campaign(purpose="third_party_sharing",
                     destination="ad_network",
                     field_name="diagnosis_category", value="substance_use")
        decision = pw.evaluate_guarded(cluster, c)
        self.assertFalse(decision.allowed)
        self.assertIn("THIRD_PARTY_PHI_SHARING", decision.codes)

    def test_self_declared_wellness_marketing_allowed(self):
        cluster = member_cluster(attrs=[
            pw.Attribute("self_declared_interest", "yoga",
                         "self_declared", "portal"),
            pw.Attribute("diagnosis_category", "mental_health",
                         "diagnosis", "claims")])
        # Having a diagnosis does not block unrelated general marketing
        # the member asked for; targeting *because of* it does.
        self.assertTrue(pw.evaluate_guarded(cluster, campaign()).allowed)

    def test_minor_marketing_denied_care_allowed(self):
        attrs = [pw.Attribute("self_declared_interest", "yoga",
                              "self_declared", "portal"),
                 pw.Attribute("diagnosis_category", "asthma",
                              "diagnosis", "claims")]
        minor = member_cluster(attrs=attrs, dob="2012-06-01")
        decision = pw.evaluate_guarded(minor, campaign())
        self.assertFalse(decision.allowed)
        self.assertIn("MINOR_MARKETING", decision.codes)
        care = campaign(purpose="care_management", destination="care_team",
                        field_name="diagnosis_category", value="asthma")
        self.assertTrue(pw.evaluate_guarded(minor, care).allowed)

    def test_age_unverified_marketing_denied(self):
        cluster = pw.Cluster("C", (frag(
            "F-1", "wellness_app", {"email": "a@example.invalid"},
            [pw.Attribute("self_declared_interest", "yoga",
                          "self_declared", "wellness_app")],
            {"general_marketing": ("opt_in", 100)}),))
        decision = pw.evaluate_guarded(cluster, campaign())
        self.assertFalse(decision.allowed)
        self.assertIn("AGE_UNVERIFIED", decision.codes)

    def test_quarantined_cluster_never_activates(self):
        cluster = member_cluster(
            attrs=[pw.Attribute("self_declared_interest", "yoga",
                                "self_declared", "portal")],
            quarantined=True)
        decision = pw.evaluate_guarded(cluster, campaign())
        self.assertFalse(decision.allowed)
        self.assertIn("IDENTITY_QUARANTINED", decision.codes)

    def test_purpose_destination_mismatch_denied(self):
        cluster = member_cluster(attrs=[
            pw.Attribute("self_declared_interest", "yoga",
                         "self_declared", "portal")])
        c = campaign(destination="ad_network")
        decision = pw.evaluate_guarded(cluster, c)
        self.assertFalse(decision.allowed)
        self.assertIn("PURPOSE_DESTINATION_MISMATCH", decision.codes)


class MinimumNecessaryTests(unittest.TestCase):
    def test_marketing_export_strips_sensitive_fields(self):
        cluster = member_cluster(attrs=[
            pw.Attribute("self_declared_interest", "yoga",
                         "self_declared", "portal")])
        c = campaign(fields=("first_name", "email", "member_id",
                             "diagnosis_category", "dob"))
        decision = pw.evaluate_guarded(cluster, c)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.exported_fields,
                         ("first_name", "email"))
        self.assertEqual(set(decision.stripped_fields),
                         {"member_id", "diagnosis_category", "dob"})

    def test_care_export_keeps_condition_strips_claims_history(self):
        cluster = member_cluster(attrs=[
            pw.Attribute("diagnosis_category", "diabetes",
                         "diagnosis", "claims")])
        c = campaign(purpose="care_management", destination="care_team",
                     field_name="diagnosis_category", value="diabetes",
                     fields=("first_name", "phone", "diagnosis_category",
                             "claims_history", "medication_class"))
        decision = pw.evaluate_guarded(cluster, c)
        self.assertTrue(decision.allowed)
        self.assertIn("diagnosis_category", decision.exported_fields)
        self.assertEqual(set(decision.stripped_fields),
                         {"claims_history", "medication_class"})

    def test_refill_reminder_minimum_necessary(self):
        cluster = member_cluster(attrs=[
            pw.Attribute("medication_class", "statin",
                         "medication", "pharmacy")])
        c = campaign(purpose="refill_reminder",
                     destination="pharmacy_channel",
                     field_name="medication_class", value="statin",
                     fields=("first_name", "phone", "medication_class",
                             "diagnosis_category", "member_id"))
        decision = pw.evaluate_guarded(cluster, c)
        self.assertTrue(decision.allowed)
        self.assertEqual(set(decision.stripped_fields),
                         {"diagnosis_category", "member_id"})

    def test_small_cell_suppression(self):
        published, suppressed = pw.suppress_small_cells(
            {"north:diabetes": 42, "north:genetic": 3,
             "south:genetic": 11})
        self.assertEqual(published["north:diabetes"], 42)
        self.assertIsNone(published["north:genetic"])
        self.assertEqual(published["south:genetic"], 11)
        self.assertEqual(suppressed, ["north:genetic"])


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = pw.run_benchmark(seed=42, n_persons=1200)

    def test_guarded_sensitive_leaks_are_zero(self):
        self.assertEqual(self.result["guarded_sensitive_leaks"], 0)
        self.assertEqual(self.result["guarded_predicate_leaks"], 0)
        self.assertEqual(self.result["guarded_export_leaks"], 0)
        self.assertGreater(self.result["naive_sensitive_leaks"], 0)
        self.assertGreater(self.result["naive_predicate_leaks"], 0)

    def test_guarded_false_merges_zero_naive_many(self):
        self.assertEqual(self.result["guarded_false_merge_clusters"], 0)
        self.assertGreater(self.result["naive_false_merge_clusters"], 50)

    def test_guarded_consent_violations_and_excess_fields_zero(self):
        self.assertEqual(self.result["guarded_consent_violations"], 0)
        self.assertEqual(self.result["guarded_excess_fields"], 0)
        self.assertGreater(self.result["naive_consent_violations"], 0)
        self.assertGreater(self.result["naive_excess_fields"], 0)

    def test_legitimate_activations_preserved(self):
        self.assertGreater(self.result["legitimate_total"], 0)
        self.assertGreaterEqual(
            self.result["legitimate_preserved_pct"], 99.0)

    def test_benchmark_is_reproducible(self):
        again = pw.run_benchmark(seed=42, n_persons=1200)
        self.assertEqual(self.result, again)

    def test_other_seed_also_clean(self):
        result = pw.run_benchmark(seed=7, n_persons=800)
        self.assertEqual(result["guarded_sensitive_leaks"], 0)
        self.assertEqual(result["guarded_false_merge_clusters"], 0)
        self.assertEqual(result["guarded_consent_violations"], 0)
        self.assertGreater(result["naive_sensitive_leaks"], 0)

    def test_sample_file_loads_and_shows_contrast(self):
        with open(os.path.join(HERE, "sample_fragments.json"),
                  encoding="utf-8") as fh:
            data = json.load(fh)
        fragments = [pw.validate_fragment(f) for f in data["fragments"]]
        campaigns = {c["name"]: pw.validate_campaign(c)
                     for c in data["campaigns"]}
        clusters = pw.stitch_guarded(fragments)
        diabetes = campaigns["diabetes_support_email"]
        decisions = {}
        for cluster in clusters:
            if cluster.matching(diabetes.predicate_field,
                                diabetes.predicate_value):
                decisions[cluster.cluster_id] = pw.evaluate_guarded(
                    cluster, diabetes)
        # Maya (claims-inferred) denied, Priya (self-declared) allowed.
        verdicts = sorted(d.allowed for d in decisions.values())
        self.assertEqual(verdicts, [False, True])

    def test_cli_demo_and_benchmark_return_zero(self):
        self.assertEqual(pw.main(["--demo"]), 0)
        self.assertEqual(pw.main(["--benchmark", "--persons", "200"]), 0)
        self.assertEqual(pw.main(
            ["--file", os.path.join(HERE, "sample_fragments.json")]), 0)


if __name__ == "__main__":
    unittest.main()
