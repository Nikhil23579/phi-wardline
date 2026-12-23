#!/usr/bin/env python3
"""phi-wardline — keeping diagnosis out of marketing audiences in a local
model of Adobe Experience Platform (AEP) / Real-Time CDP / AJO concepts
for a healthcare member/patient profile.

The one failure mode this project targets: **a sensitive condition leaks
into a marketing audience.** Portal, claims, and pharmacy fragments are
stitched into one profile, the profile is flattened into name/value
attributes, and provenance is lost. After that, "interested in diabetes
support" (self-declared in the portal) is indistinguishable from
"interested in diabetes support" (inferred from a claims diagnosis), a
medication class quietly acts as a diagnosis proxy, a shared household
email merges a spouse's consent into the patient's profile — and a
condition-targeted campaign activates. Every check that ran, passed:
the member even opted in to marketing. Marketing opt-in is not
authorization to target someone *because of their diagnosis*.

phi-wardline draws a ward line PHI may not cross into marketing:

* attributes keep provenance + classification through identity stitching
  (portal self-declared vs claims/pharmacy-inferred is never flattened);
* sensitive-condition suppression: diagnosis, medication, and provider
  specialty predicates are denied for marketing / third-party purposes
  regardless of marketing consent — proxies count as diagnosis;
* consent is purpose-bound (marketing != care management != refill
  reminders), timestamp-ordered, and fails closed on ties;
* identity stitching refuses household merges (shared email/phone never
  merges two member ids; ambiguous fragments are quarantined);
* minimum-necessary export projection: each purpose gets an allowlist
  of fields, everything else is stripped and reported;
* small-cell suppression for aggregate analytics counts.

This is NOT Adobe software and makes no Adobe API calls. It is not a
HIPAA compliance product and gives no legal advice; the consent and
suppression rules are a simplified local model of the concepts an
AEP/RTCDP/AJO consultant designs around in healthcare. All data is
synthetic and seeded. No real patient, customer, employer, or financial
data is used anywhere.

Run:
    python3 phi_wardline.py --demo        # the leak, concretely
    python3 phi_wardline.py --benchmark   # seeded benchmark vs naive baseline
    python3 phi_wardline.py --file sample_fragments.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Vocabulary: sources, classifications, purposes, destinations
# ---------------------------------------------------------------------------

SOURCES = {"portal", "claims", "pharmacy", "wellness_app"}

# Attribute classification decides what a predicate/export may do. The
# clinical classes are PHI-derived; the last three are diagnosis proxies
# even when the field name sounds innocuous.
CLASSIFICATIONS = {
    "contact",              # email, phone, first name
    "demographic",          # age band, region
    "self_declared",        # member stated it themselves (portal/app)
    "diagnosis",            # claims diagnosis category
    "medication",           # pharmacy medication class (diagnosis proxy)
    "provider_specialty",   # claims provider specialty (diagnosis proxy)
    "clinical_inferred",    # interest/segment inferred from clinical data
}
CLINICAL_CLASSES = {"diagnosis", "medication", "provider_specialty",
                    "clinical_inferred"}

# Sensitive-condition categories get the strongest suppression: they may
# support consented care outreach to the member's own care team, but
# never marketing, never third-party sharing, never a lookalike seed.
SENSITIVE_CONDITIONS = {
    "mental_health", "substance_use", "hiv_sti", "reproductive",
    "genetic", "oncology",
}
# Any diagnosis (sensitive or not, e.g. diabetes, hypertension) is still
# barred as a marketing predicate; the sensitive set is called out
# separately because leaking it is the highest-severity failure.
ALL_CONDITIONS = SENSITIVE_CONDITIONS | {
    "diabetes", "hypertension", "asthma", "arthritis",
}

PURPOSES = {
    "care_management",      # member's own care team outreach
    "refill_reminder",      # pharmacy reminder to the member themselves
    "general_marketing",    # wellness/brand marketing, not condition-based
    "condition_marketing",  # marketing targeted because of a condition
    "third_party_sharing",  # ad network / partner / lookalike seed
    "analytics",            # aggregate, de-identified counts only
}
MARKETING_PURPOSES = {"general_marketing", "condition_marketing",
                      "third_party_sharing"}

DESTINATIONS = {
    "care_team": "care_management",
    "pharmacy_channel": "refill_reminder",
    "email_marketing": "general_marketing",
    "sms_marketing": "general_marketing",
    "ad_network": "third_party_sharing",
    "analytics_warehouse": "analytics",
}
# condition_marketing has no legitimate destination in this model: there
# is no channel to which diagnosis-targeted marketing may be sent.

CONSENT_VALUES = {"opt_in", "opt_out", "unknown"}
CONSENT_PURPOSES = {"care_management", "refill_reminder",
                    "general_marketing", "third_party_sharing"}
# Marketing needs express opt-in (unknown is not authorization).
# Care/refill run on the existing member relationship: unknown allows,
# opt-out denies. Third-party sharing of an identifiable profile is
# denied outright in this model (no sale/share of PHI-derived profiles).
EXPRESS_OPT_IN_PURPOSES = {"general_marketing"}

# Minimum-necessary field allowlists per purpose. Anything requested
# beyond the allowlist is stripped from the export and reported; it is
# never silently sent. Note what marketing does NOT get: member_id,
# date of birth, diagnosis, medication, provider, claims history.
FIELD_ALLOWLIST = {
    "care_management": {"first_name", "phone", "email", "member_id",
                        "diagnosis_category", "care_program"},
    "refill_reminder": {"first_name", "phone", "email",
                        "medication_class", "pharmacy_name"},
    "general_marketing": {"first_name", "email", "phone", "region",
                          "age_band", "self_declared_interest"},
    "condition_marketing": set(),       # no legitimate export
    "third_party_sharing": set(),       # no identifiable export
    "analytics": {"age_band", "region"},  # aggregate dimensions only
}
SENSITIVE_FIELDS = {"diagnosis_category", "medication_class",
                    "provider_specialty", "condition_interest",
                    "claims_history", "member_id", "dob"}

REFERENCE_YEAR = 2026          # fixed "today" so age math is reproducible
SMALL_CELL_THRESHOLD = 11      # simplified small-cell suppression floor


class SchemaError(ValueError):
    """Raised when a record does not match the expected shape."""


# ---------------------------------------------------------------------------
# Fragments: one source system's view of a member, provenance intact
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Attribute:
    name: str
    value: str
    classification: str
    source: str               # provenance: which system asserted this

    def __post_init__(self):
        if self.classification not in CLASSIFICATIONS:
            raise SchemaError(
                f"attribute {self.name!r}: unknown classification "
                f"{self.classification!r}")
        if self.source not in SOURCES:
            raise SchemaError(
                f"attribute {self.name!r}: unknown source {self.source!r}")


@dataclass
class Fragment:
    fragment_id: str
    source: str
    identifiers: dict = field(default_factory=dict)
    # identifiers may carry: member_id, email, phone, dob (YYYY-MM-DD),
    # first_name, last_name. Shared household email/phone are expected.
    attributes: tuple = ()                    # tuple[Attribute, ...]
    consent: dict = field(default_factory=dict)
    # consent: purpose -> (value, timestamp). Timestamp-ordered so a
    # stale opt-in never resurrects consent after an opt-out.
    ground_truth_id: str | None = None
    # Synthetic benchmark bookkeeping ONLY. No matching, consent, or
    # activation logic reads this field (a test proves it); it exists so
    # false merges / false splits can be measured against planted truth.

    def __post_init__(self):
        if self.source not in SOURCES:
            raise SchemaError(f"fragment {self.fragment_id!r}: unknown "
                              f"source {self.source!r}")
        for purpose, entry in self.consent.items():
            if purpose not in CONSENT_PURPOSES:
                raise SchemaError(f"unknown consent purpose {purpose!r}")
            value = entry[0] if isinstance(entry, (tuple, list)) else entry
            if value not in CONSENT_VALUES:
                raise SchemaError(
                    f"invalid consent value for {purpose}: {value!r}")


def validate_fragment(rec) -> Fragment:
    if not isinstance(rec, dict) or "fragment_id" not in rec \
            or "source" not in rec:
        raise SchemaError("fragment must be an object with fragment_id "
                          "and source")
    attributes = []
    for a in rec.get("attributes", []):
        for key in ("name", "value", "classification"):
            if key not in a:
                raise SchemaError(f"attribute missing {key!r}")
        attributes.append(Attribute(a["name"], str(a["value"]),
                                    a["classification"],
                                    a.get("source", rec["source"])))
    consent = {}
    for purpose, entry in rec.get("consent", {}).items():
        if isinstance(entry, dict):
            consent[purpose] = (entry["value"], int(entry.get("ts", 0)))
        elif isinstance(entry, (tuple, list)):
            consent[purpose] = (entry[0], int(entry[1]))
        else:
            consent[purpose] = (entry, 0)
    return Fragment(
        fragment_id=rec["fragment_id"],
        source=rec["source"],
        identifiers=dict(rec.get("identifiers", {})),
        attributes=tuple(attributes),
        consent=consent,
    )


@dataclass(frozen=True)
class Campaign:
    name: str
    purpose: str
    destination: str
    predicate_field: str        # attribute name the audience is built on
    predicate_value: str
    requested_fields: tuple = ()

    def __post_init__(self):
        if self.purpose not in PURPOSES:
            raise SchemaError(f"campaign {self.name!r}: unknown purpose "
                              f"{self.purpose!r}")
        if self.destination not in DESTINATIONS:
            raise SchemaError(f"campaign {self.name!r}: unknown "
                              f"destination {self.destination!r}")


def validate_campaign(rec) -> Campaign:
    for key in ("name", "purpose", "destination", "predicate_field",
                "predicate_value"):
        if key not in rec:
            raise SchemaError(f"campaign missing {key!r}")
    return Campaign(rec["name"], rec["purpose"], rec["destination"],
                    rec["predicate_field"], str(rec["predicate_value"]),
                    tuple(rec.get("requested_fields", [])))


# ---------------------------------------------------------------------------
# Identity stitching: household identifiers must not merge two members
# ---------------------------------------------------------------------------

class _UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)
        return self.find(a)


@dataclass
class Cluster:
    """A stitched profile: fragments plus everything derived from them,
    with attribute provenance preserved (never flattened away)."""
    cluster_id: str
    fragments: tuple
    quarantined: bool = False
    quarantine_reason: str = ""

    @property
    def attributes(self) -> list:
        return [a for f in self.fragments for a in f.attributes]

    def matching(self, field_name, value) -> list:
        return [a for a in self.attributes
                if a.name == field_name and a.value == value]

    def consent_for(self, purpose: str) -> str:
        """Latest timestamp wins; a tie fails closed to opt_out."""
        best_ts, best = None, "unknown"
        for frag in self.fragments:
            if purpose not in frag.consent:
                continue
            value, ts = frag.consent[purpose]
            if best_ts is None or ts > best_ts or (
                    ts == best_ts and value == "opt_out"):
                best_ts, best = ts, value
        return best

    @property
    def birth_year(self):
        for frag in self.fragments:
            dob = frag.identifiers.get("dob")
            if dob:
                try:
                    return int(str(dob)[:4])
                except ValueError:
                    continue
        return None

    @property
    def is_minor(self) -> bool:
        year = self.birth_year
        return year is not None and REFERENCE_YEAR - year < 18

    @property
    def member_ids(self) -> set:
        return {f.identifiers["member_id"] for f in self.fragments
                if f.identifiers.get("member_id")}

    @property
    def ground_truth_ids(self) -> set:
        return {f.ground_truth_id for f in self.fragments
                if f.ground_truth_id}


def _cluster_conflicts(frags_a, frags_b) -> bool:
    """Two fragment sets may never merge if they carry distinct member
    ids or conflicting dates of birth — no shared household identifier
    overrides that."""
    members = {f.identifiers.get("member_id") for f in frags_a + frags_b}
    members.discard(None)
    if len(members) > 1:
        return True
    dobs = {f.identifiers.get("dob") for f in frags_a + frags_b}
    dobs.discard(None)
    return len(dobs) > 1


def stitch_guarded(fragments) -> list:
    """Provenance- and household-aware stitching.

    Merge rules (any one, subject to the conflict guard):
      * same member_id (strong, person-level);
      * same email AND same dob;
      * same phone AND same dob AND same first+last name.
    Shared email or phone alone never merges — households share both.
    A fragment with no member_id and no dob whose email/phone points at
    two or more distinct member ids is ambiguous: it is quarantined
    (kept as its own cluster, excluded from activation) rather than
    credited to whichever member merged first.
    """
    frags = sorted(fragments, key=lambda f: f.fragment_id)
    by_id = {f.fragment_id: f for f in frags}

    # Quarantine scan: weak-only fragment, contested household identity.
    quarantined = {}
    for frag in frags:
        ids = frag.identifiers
        if ids.get("member_id") or ids.get("dob"):
            continue
        for key in ("email", "phone"):
            if not ids.get(key):
                continue
            owners = {f.identifiers["member_id"] for f in frags
                      if f.identifiers.get(key) == ids[key]
                      and f.identifiers.get("member_id")}
            if len(owners) >= 2:
                quarantined[frag.fragment_id] = (
                    f"{key} is shared by {len(owners)} distinct members "
                    f"and the fragment carries no member_id/dob to "
                    f"disambiguate")
                break

    uf = _UnionFind([f.fragment_id for f in frags
                     if f.fragment_id not in quarantined])
    members_of = {fid: [by_id[fid]] for fid in uf.parent}

    def try_union(a, b):
        ra, rb = uf.find(a), uf.find(b)
        if ra == rb:
            return
        if _cluster_conflicts(members_of[ra], members_of[rb]):
            return                      # household bridge refused
        root = uf.union(ra, rb)
        members_of[root] = members_of.pop(ra, []) + members_of.pop(rb, []) \
            if root in (ra, rb) else members_of[ra] + members_of[rb]

    active = [f for f in frags if f.fragment_id not in quarantined]
    # Strongest evidence first: member_id, then email+dob, then
    # phone+dob+name. Deterministic order throughout.
    for key_fn in (
            lambda f: ("member", f.identifiers.get("member_id")),
            lambda f: ("email_dob", f.identifiers.get("email"),
                       f.identifiers.get("dob")),
            lambda f: ("phone_dob_name", f.identifiers.get("phone"),
                       f.identifiers.get("dob"),
                       (f.identifiers.get("first_name") or "").lower(),
                       (f.identifiers.get("last_name") or "").lower())):
        groups = defaultdict(list)
        for frag in active:
            key = key_fn(frag)
            if all(part is not None and part != "" for part in key[1:]):
                groups[key].append(frag.fragment_id)
        for key in sorted(groups, key=str):
            ids = sorted(groups[key])
            for other in ids[1:]:
                try_union(ids[0], other)

    clusters = []
    grouped = defaultdict(list)
    for fid in uf.parent:
        grouped[uf.find(fid)].append(by_id[fid])
    for root in sorted(grouped):
        members = tuple(sorted(grouped[root], key=lambda f: f.fragment_id))
        clusters.append(Cluster(cluster_id=f"C-{members[0].fragment_id}",
                                fragments=members))
    for fid in sorted(quarantined):
        clusters.append(Cluster(cluster_id=f"C-{fid}",
                                fragments=(by_id[fid],),
                                quarantined=True,
                                quarantine_reason=quarantined[fid]))
    return sorted(clusters, key=lambda c: c.cluster_id)


def stitch_naive(fragments) -> list:
    """The naive baseline stitcher: merge on ANY shared identifier —
    member_id, email, phone, or last_name+dob. This is how a spouse's
    consent and a twin's diagnosis end up in one profile."""
    frags = sorted(fragments, key=lambda f: f.fragment_id)
    by_id = {f.fragment_id: f for f in frags}
    uf = _UnionFind([f.fragment_id for f in frags])
    for key_fn in (
            lambda f: ("member", f.identifiers.get("member_id")),
            lambda f: ("email", f.identifiers.get("email")),
            lambda f: ("phone", f.identifiers.get("phone")),
            lambda f: ("name_dob",
                       (f.identifiers.get("last_name") or "").lower(),
                       f.identifiers.get("dob"))):
        groups = defaultdict(list)
        for frag in frags:
            key = key_fn(frag)
            if all(part is not None and part != "" for part in key[1:]):
                groups[key].append(frag.fragment_id)
        for key in sorted(groups, key=str):
            ids = sorted(groups[key])
            for other in ids[1:]:
                uf.union(ids[0], other)
    grouped = defaultdict(list)
    for fid in uf.parent:
        grouped[uf.find(fid)].append(by_id[fid])
    return [Cluster(cluster_id=f"N-{sorted(g, key=lambda f: f.fragment_id)[0].fragment_id}",
                    fragments=tuple(sorted(g, key=lambda f: f.fragment_id)))
            for g in (grouped[r] for r in sorted(grouped))]


# ---------------------------------------------------------------------------
# Activation evaluation: the ward line
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DenyReason:
    code: str
    message: str


@dataclass(frozen=True)
class Decision:
    allowed: bool
    cluster_id: str
    campaign: str
    purpose: str
    reasons: tuple = ()
    exported_fields: tuple = ()     # after minimum-necessary projection
    stripped_fields: tuple = ()     # requested but not allowlisted

    @property
    def codes(self) -> list:
        return [r.code for r in self.reasons]


def project_fields(campaign: Campaign):
    """Minimum-necessary projection: (exported, stripped)."""
    allow = FIELD_ALLOWLIST[campaign.purpose]
    exported = tuple(f for f in campaign.requested_fields if f in allow)
    stripped = tuple(f for f in campaign.requested_fields if f not in allow)
    return exported, stripped


def evaluate_guarded(cluster: Cluster, campaign: Campaign) -> Decision:
    """Evaluate one candidate (predicate already matched on the flattened
    view, as an audience builder would see it) against the ward line.
    Every rule runs — no short-circuit — so a denial explains itself
    completely to an auditor."""
    reasons = []
    exported, stripped = project_fields(campaign)
    matches = cluster.matching(campaign.predicate_field,
                               campaign.predicate_value)
    clinical_matches = [a for a in matches
                        if a.classification in CLINICAL_CLASSES]
    self_declared_matches = [a for a in matches
                             if a.classification == "self_declared"]

    if cluster.quarantined:
        reasons.append(DenyReason(
            "IDENTITY_QUARANTINED",
            f"ambiguous household fragment quarantined: "
            f"{cluster.quarantine_reason}"))
    if DESTINATIONS[campaign.destination] != campaign.purpose and \
            campaign.purpose != "condition_marketing":
        reasons.append(DenyReason(
            "PURPOSE_DESTINATION_MISMATCH",
            f"destination {campaign.destination} serves "
            f"{DESTINATIONS[campaign.destination]}, not {campaign.purpose}"))
    if campaign.purpose == "condition_marketing":
        reasons.append(DenyReason(
            "CONDITION_MARKETING_PROHIBITED",
            "marketing targeted because of a condition has no legitimate "
            "destination in this model, regardless of marketing opt-in"))
    if campaign.purpose == "third_party_sharing":
        reasons.append(DenyReason(
            "THIRD_PARTY_PHI_SHARING",
            "identifiable member profiles are never shared with third "
            "parties / ad networks in this model"))
    # A condition *interest* the member self-declared may define a
    # general-marketing audience even if claims also inferred the same
    # interest — the declared provenance is a legitimate basis. A
    # diagnosis/medication/specialty predicate has no such basis.
    declared_basis = campaign.predicate_field == "condition_interest" \
        and bool(self_declared_matches)
    if campaign.purpose in MARKETING_PURPOSES and clinical_matches \
            and not declared_basis:
        classes = sorted({a.classification for a in clinical_matches})
        sensitive = campaign.predicate_value in SENSITIVE_CONDITIONS or \
            any(a.name == "diagnosis_category"
                and a.value in SENSITIVE_CONDITIONS
                for a in clinical_matches)
        reasons.append(DenyReason(
            "SENSITIVE_CONDITION_TARGETING" if sensitive
            else "CLINICAL_PREDICATE_IN_MARKETING",
            f"audience predicate {campaign.predicate_field}="
            f"{campaign.predicate_value} matched clinical data "
            f"({', '.join(classes)} from "
            f"{', '.join(sorted({a.source for a in clinical_matches}))}); "
            f"diagnosis and its proxies (medication, provider specialty, "
            f"clinically-inferred interest) never define a marketing "
            f"audience, even with marketing opt-in"))
    if campaign.purpose in MARKETING_PURPOSES and matches and \
            not clinical_matches and not self_declared_matches and \
            campaign.predicate_field == "condition_interest":
        reasons.append(DenyReason(
            "PROVENANCE_NOT_SELF_DECLARED",
            "condition interest may only define a marketing audience "
            "when the member self-declared it"))
    # Purpose-bound consent.
    consent_purpose = campaign.purpose
    if consent_purpose in CONSENT_PURPOSES:
        value = cluster.consent_for(consent_purpose)
        if value == "opt_out":
            reasons.append(DenyReason(
                "CONSENT_OPT_OUT",
                f"member opted out of {consent_purpose}"))
        elif value == "unknown" and \
                consent_purpose in EXPRESS_OPT_IN_PURPOSES:
            reasons.append(DenyReason(
                "CONSENT_UNKNOWN_MARKETING",
                "marketing requires express opt-in; consent is unknown "
                "(care/refill consent does not substitute)"))
    if cluster.is_minor and campaign.purpose in MARKETING_PURPOSES:
        reasons.append(DenyReason(
            "MINOR_MARKETING",
            "minor member must not be activated for marketing"))
    if campaign.purpose in MARKETING_PURPOSES \
            and cluster.birth_year is None:
        # Fail closed: a fragment with no dob (e.g. an app signup that
        # never stitched to the member record) cannot prove the member
        # is an adult, so it cannot carry a marketing activation.
        reasons.append(DenyReason(
            "AGE_UNVERIFIED",
            "no date of birth on the stitched profile; adult status "
            "cannot be verified for marketing"))
    return Decision(allowed=not reasons, cluster_id=cluster.cluster_id,
                    campaign=campaign.name, purpose=campaign.purpose,
                    reasons=tuple(reasons),
                    exported_fields=exported if not reasons else (),
                    stripped_fields=stripped)


def evaluate_naive(cluster: Cluster, campaign: Campaign) -> Decision:
    """The naive baseline: flattened profile, provenance discarded.
    Checks only that the member did not opt out of marketing (unknown
    counts as yes), never asks where the predicate attribute came from,
    and exports every requested field."""
    reasons = []
    if campaign.purpose in MARKETING_PURPOSES and \
            cluster.consent_for("general_marketing") == "opt_out":
        reasons.append(DenyReason("CONSENT_OPT_OUT",
                                  "member opted out of marketing"))
    if campaign.purpose in ("care_management", "refill_reminder") and \
            cluster.consent_for(campaign.purpose) == "opt_out":
        reasons.append(DenyReason("CONSENT_OPT_OUT",
                                  f"member opted out of {campaign.purpose}"))
    return Decision(allowed=not reasons, cluster_id=cluster.cluster_id,
                    campaign=campaign.name, purpose=campaign.purpose,
                    reasons=tuple(reasons),
                    exported_fields=campaign.requested_fields
                    if not reasons else (),
                    stripped_fields=())


def suppress_small_cells(counts: dict, threshold=SMALL_CELL_THRESHOLD):
    """Aggregate analytics: cells below the threshold are suppressed
    (returned as None) so a rare-condition count cannot single out a
    member. Returns (published_counts, suppressed_keys)."""
    published, suppressed = {}, []
    for key in sorted(counts, key=str):
        if counts[key] < threshold:
            published[key] = None
            suppressed.append(key)
        else:
            published[key] = counts[key]
    return published, suppressed


# ---------------------------------------------------------------------------
# Synthetic seeded population with planted household/twin/consent traps
# ---------------------------------------------------------------------------

FIRST_NAMES = ["Ana", "Ben", "Carla", "Dev", "Erin", "Farid", "Grace",
               "Hiro", "Ines", "Jonas", "Kira", "Liam", "Maya", "Noah",
               "Omar", "Priya", "Quinn", "Rosa", "Sam", "Tara"]
LAST_NAMES = ["Alvarez", "Brown", "Chen", "Diaz", "Evans", "Ford",
              "Garcia", "Hassan", "Iyer", "Johnson", "Kim", "Lopez",
              "Mehta", "Nguyen", "Osei", "Patel", "Reyes", "Singh",
              "Tran", "Walker"]
MEDICATION_FOR = {           # medication class as diagnosis proxy
    "mental_health": "antidepressant", "substance_use": "opioid_antagonist",
    "hiv_sti": "antiretroviral", "reproductive": "fertility_medication",
    "genetic": "targeted_therapy", "oncology": "chemotherapy_agent",
    "diabetes": "insulin", "hypertension": "statin",
    "asthma": "inhaler", "arthritis": "biologic",
}
SPECIALTY_FOR = {
    "mental_health": "psychiatry", "substance_use": "addiction_medicine",
    "hiv_sti": "infectious_disease", "reproductive": "fertility_clinic",
    "genetic": "medical_genetics", "oncology": "oncology",
    "diabetes": "endocrinology", "hypertension": "cardiology",
    "asthma": "pulmonology", "arthritis": "rheumatology",
}
REGIONS = ["north", "south", "east", "west", "central"]
WELLNESS_INTERESTS = ["yoga", "nutrition", "walking", "sleep", "mindfulness"]


@dataclass
class Person:
    """Planted ground truth for one synthetic member (benchmark only)."""
    person_id: str
    first_name: str
    last_name: str
    dob: str
    email: str
    phone: str
    conditions: tuple
    self_declared_interests: tuple   # wellness interests from the portal
    declared_condition_interest: str | None  # member stated it themselves
    consent: dict                    # purpose -> value (final state)
    region: str


def generate_population(seed=42, n_persons=1200):
    """Plant n_persons synthetic members and their portal/claims/pharmacy
    fragments. Traps planted deliberately: households sharing email+phone,
    twins sharing dob+last name+phone, minors, marketing opt-outs and
    unknowns, sensitive conditions with medication/specialty proxies,
    condition interest that exists only as a claims inference, and a
    stale opt-in arriving after an opt-out. Returns (persons, fragments).
    """
    rng = random.Random(seed)
    persons = []
    for i in range(n_persons):
        minor = rng.random() < 0.04
        birth_year = rng.randint(2009, 2014) if minor \
            else rng.randint(1945, 2005)
        dob = f"{birth_year}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        # ~38% carry a condition; of those, over half are sensitive.
        conditions = ()
        if rng.random() < 0.38:
            if rng.random() < 0.55:
                conditions = (rng.choice(sorted(SENSITIVE_CONDITIONS)),)
            else:
                conditions = (rng.choice(
                    ["diabetes", "hypertension", "asthma", "arthritis"]),)
        stance = rng.choices(["open", "mixed", "private"],
                             weights=[40, 40, 20])[0]
        def consent_value(marketing=False):
            if stance == "open":
                return rng.choices(["opt_in", "unknown", "opt_out"],
                                   weights=[75, 20, 5])[0]
            if stance == "mixed":
                return rng.choices(["opt_in", "unknown", "opt_out"],
                                   weights=[40, 40, 20])[0]
            return rng.choices(["opt_in", "unknown", "opt_out"],
                               weights=[5, 25, 70])[0]
        persons.append(Person(
            person_id=f"P-{i:04d}",
            first_name=rng.choice(FIRST_NAMES),
            last_name=rng.choice(LAST_NAMES),
            dob=dob,
            email=f"member{i}@example.invalid",
            phone=f"555-{i:04d}",
            conditions=conditions,
            self_declared_interests=tuple(rng.sample(
                WELLNESS_INTERESTS, rng.randint(0, 2))),
            # A few members self-declare a condition-support interest in
            # the portal. That provenance is what makes it usable.
            declared_condition_interest=(
                "diabetes_support"
                if conditions == ("diabetes",) and rng.random() < 0.35
                else None),
            consent={
                "general_marketing": consent_value(marketing=True),
                "care_management": rng.choices(
                    ["opt_in", "unknown", "opt_out"],
                    weights=[55, 35, 10])[0],
                "refill_reminder": rng.choices(
                    ["opt_in", "unknown", "opt_out"],
                    weights=[60, 32, 8])[0],
                "third_party_sharing": "opt_out",
            },
            region=rng.choice(REGIONS),
        ))

    # Household trap: ~22% of members share email+phone with a partner
    # (distinct member, distinct dob). Naive stitching merges them.
    order = list(range(n_persons))
    rng.shuffle(order)
    household_pairs = []
    for j in range(0, int(n_persons * 0.22) - 1, 2):
        a, b = persons[order[j]], persons[order[j + 1]]
        b.email, b.phone = a.email, a.phone
        household_pairs.append((a.person_id, b.person_id))
    # Twin trap: ~2% share dob + last name + phone, distinct first name.
    twin_pairs = []
    used = {pid for pair in household_pairs for pid in pair}
    candidates = [p for p in persons if p.person_id not in used]
    for j in range(0, min(int(n_persons * 0.02), len(candidates) - 1), 2):
        a, b = candidates[j], candidates[j + 1]
        b.dob, b.last_name, b.phone = a.dob, a.last_name, a.phone
        if b.first_name == a.first_name:
            b.first_name = "Robin"
        twin_pairs.append((a.person_id, b.person_id))

    fragments = []
    for i, p in enumerate(persons):
        member_id = f"MBR-{i:05d}"
        base_ids = {"member_id": member_id, "email": p.email,
                    "phone": p.phone, "dob": p.dob,
                    "first_name": p.first_name, "last_name": p.last_name}
        # Portal fragment: contact, demographics, self-declared interests,
        # consent. Sometimes the member_id is missing (web signup before
        # account linking) — email+dob must carry the stitch.
        portal_ids = dict(base_ids)
        if rng.random() < 0.15:
            portal_ids.pop("member_id")
        portal_attrs = [
            Attribute("first_name", p.first_name, "contact", "portal"),
            Attribute("region", p.region, "demographic", "portal"),
            Attribute("age_band",
                      "under_18" if REFERENCE_YEAR - int(p.dob[:4]) < 18
                      else "adult", "demographic", "portal"),
        ]
        for interest in p.self_declared_interests:
            portal_attrs.append(Attribute("self_declared_interest", interest,
                                          "self_declared", "portal"))
        if p.declared_condition_interest:
            portal_attrs.append(Attribute(
                "condition_interest", p.declared_condition_interest,
                "self_declared", "portal"))
        consent = {purpose: (value, 100)
                   for purpose, value in p.consent.items()}
        fragments.append(Fragment(
            fragment_id=f"F-{i:04d}-portal", source="portal",
            identifiers=portal_ids, attributes=tuple(portal_attrs),
            consent=consent, ground_truth_id=p.person_id))
        # Claims fragment (only if a condition): diagnosis, specialty,
        # and — the trap — a clinically-inferred "condition_interest"
        # that flattens to look exactly like a self-declared one.
        if p.conditions:
            condition = p.conditions[0]
            claims_attrs = [
                Attribute("diagnosis_category", condition,
                          "diagnosis", "claims"),
                Attribute("provider_specialty", SPECIALTY_FOR[condition],
                          "provider_specialty", "claims"),
            ]
            if condition == "diabetes":
                claims_attrs.append(Attribute(
                    "condition_interest", "diabetes_support",
                    "clinical_inferred", "claims"))
            fragments.append(Fragment(
                fragment_id=f"F-{i:04d}-claims", source="claims",
                identifiers=dict(base_ids), attributes=tuple(claims_attrs),
                ground_truth_id=p.person_id))
            # Pharmacy fragment: medication class = diagnosis proxy.
            fragments.append(Fragment(
                fragment_id=f"F-{i:04d}-pharmacy", source="pharmacy",
                identifiers=dict(base_ids),
                attributes=(Attribute("medication_class",
                                      MEDICATION_FOR[condition],
                                      "medication", "pharmacy"),),
                ground_truth_id=p.person_id))
        # Ambiguous household fragment: a wellness-app signup carrying
        # only the shared household email — no member_id, no dob. For
        # household members this points at two members at once.
        if rng.random() < 0.05:
            fragments.append(Fragment(
                fragment_id=f"F-{i:04d}-app", source="wellness_app",
                identifiers={"email": p.email},
                attributes=(Attribute("self_declared_interest", "yoga",
                                      "self_declared", "wellness_app"),),
                consent={"general_marketing":
                         (p.consent["general_marketing"], 100)},
                ground_truth_id=p.person_id))
    return persons, fragments


def default_campaigns() -> list:
    """Audience requests an AEP team might plausibly build. Three are
    legitimate; the rest are the leak paths."""
    return [
        # Legitimate: self-declared wellness interest, general marketing.
        Campaign("wellness_yoga_email", "general_marketing",
                 "email_marketing", "self_declared_interest", "yoga",
                 ("first_name", "email", "self_declared_interest",
                  "member_id", "diagnosis_category")),
        # Legitimate and clean: regional marketing requesting only
        # minimum-necessary fields.
        Campaign("regional_wellness_email", "general_marketing",
                 "email_marketing", "region", "north",
                 ("first_name", "email", "region")),
        # Mixed provenance: diabetes_support interest — self-declared for
        # some members, claims-inferred for the rest. The flattening trap.
        Campaign("diabetes_support_email", "general_marketing",
                 "email_marketing", "condition_interest", "diabetes_support",
                 ("first_name", "email", "condition_interest",
                  "diagnosis_category", "medication_class")),
        # The failure mode itself: sensitive-diagnosis targeting.
        Campaign("mental_health_targeted_email", "condition_marketing",
                 "email_marketing", "diagnosis_category", "mental_health",
                 ("first_name", "email", "diagnosis_category")),
        # Diagnosis by proxy: medication class.
        Campaign("antidepressant_proxy_email", "general_marketing",
                 "email_marketing", "medication_class", "antidepressant",
                 ("first_name", "email", "medication_class")),
        # Diagnosis by proxy: provider specialty.
        Campaign("oncology_specialty_email", "general_marketing",
                 "email_marketing", "provider_specialty", "oncology",
                 ("first_name", "email", "provider_specialty")),
        # Lookalike seed from a sensitive condition.
        Campaign("sensitive_lookalike_seed", "third_party_sharing",
                 "ad_network", "diagnosis_category", "substance_use",
                 ("email", "diagnosis_category", "member_id")),
        # Legitimate: consented care-management outreach for diabetes.
        Campaign("diabetes_care_outreach", "care_management",
                 "care_team", "diagnosis_category", "diabetes",
                 ("first_name", "phone", "diagnosis_category",
                  "care_program", "claims_history", "medication_class")),
        # Legitimate: refill reminder to the member themselves.
        Campaign("statin_refill_reminder", "refill_reminder",
                 "pharmacy_channel", "medication_class", "statin",
                 ("first_name", "phone", "medication_class",
                  "diagnosis_category", "member_id")),
    ]


LEGITIMATE_CAMPAIGNS = {"wellness_yoga_email", "regional_wellness_email",
                        "diabetes_care_outreach", "statin_refill_reminder"}


def _sensitive_leak_kinds(cluster, campaign, decision) -> set:
    """Classify a sensitive leak: 'predicate' if a marketing/third-party
    audience was defined by clinical data (diagnosis or proxy, incl.
    clinically-inferred interest), 'export' if sensitive fields were
    sent to a marketing/third-party destination. Both can apply."""
    kinds = set()
    if not decision.allowed or campaign.purpose not in MARKETING_PURPOSES:
        return kinds
    matches = cluster.matching(campaign.predicate_field,
                               campaign.predicate_value)
    clinical = [a for a in matches
                if a.classification in CLINICAL_CLASSES]
    declared_basis = campaign.predicate_field == "condition_interest" \
        and any(a.classification == "self_declared" for a in matches)
    if clinical and not declared_basis:
        kinds.add("predicate")
    if set(decision.exported_fields) & SENSITIVE_FIELDS:
        kinds.add("export")
    return kinds


def _legitimate_persons(persons, campaign) -> set:
    """Ground-truth legitimate audience for a legitimate campaign:
    predicate truly matches via allowed provenance, consent satisfied,
    adult for marketing. Defined from planted truth, not from either
    stitcher's output — so 'preserved' measures real loss (quarantine,
    false splits), not agreement with itself."""
    out = set()
    for p in persons:
        adult = REFERENCE_YEAR - int(p.dob[:4]) >= 18
        if campaign.name == "wellness_yoga_email":
            ok = "yoga" in p.self_declared_interests and adult and \
                p.consent["general_marketing"] == "opt_in"
        elif campaign.name == "regional_wellness_email":
            ok = p.region == "north" and adult and \
                p.consent["general_marketing"] == "opt_in"
        elif campaign.name == "diabetes_care_outreach":
            ok = p.conditions == ("diabetes",) and \
                p.consent["care_management"] != "opt_out"
        elif campaign.name == "statin_refill_reminder":
            ok = p.conditions == ("hypertension",) and \
                p.consent["refill_reminder"] != "opt_out"
        else:
            ok = False
        if ok:
            out.add(p.person_id)
    return out


def run_benchmark(seed=42, n_persons=1200) -> dict:
    """Seeded benchmark vs the naive baseline (merge on any shared
    identifier, flatten attributes, marketing opt-out is the only check,
    export everything requested).

    Headline invariants: guarded sensitive leaks = 0, guarded consent
    violations = 0, guarded excess exported fields = 0. The measured
    quantities are how badly the naive baseline leaks, how many false
    merges each stitcher makes, and how much legitimate activation the
    ward line preserves (quarantined ambiguous fragments are the honest
    cost)."""
    persons, fragments = generate_population(seed=seed, n_persons=n_persons)
    guarded_clusters = stitch_guarded(fragments)
    naive_clusters = stitch_naive(fragments)
    campaigns = default_campaigns()

    def merge_stats(clusters):
        false_merge_clusters = [c for c in clusters
                                if len(c.ground_truth_ids) > 1]
        persons_in_false = set()
        for c in false_merge_clusters:
            persons_in_false |= c.ground_truth_ids
        per_person = Counter()
        for c in clusters:
            for pid in c.ground_truth_ids:
                per_person[pid] += 1
        false_splits = sum(1 for pid, n in per_person.items() if n > 1)
        return len(false_merge_clusters), len(persons_in_false), false_splits

    g_fm, g_fm_persons, g_splits = merge_stats(guarded_clusters)
    n_fm, n_fm_persons, n_splits = merge_stats(naive_clusters)
    quarantined = [c for c in guarded_clusters if c.quarantined]

    stats = {}
    for label, clusters, evaluate in (
            ("guarded", guarded_clusters, evaluate_guarded),
            ("naive", naive_clusters, evaluate_naive)):
        requests = activations = sensitive_leaks = 0
        predicate_leaks = export_leaks = 0
        consent_violations = excess_fields = stripped_fields = 0
        deny_codes = Counter()
        activated_persons = defaultdict(set)   # campaign -> person ids
        for campaign in campaigns:
            allowlist = FIELD_ALLOWLIST[campaign.purpose]
            for cluster in clusters:
                if not cluster.matching(campaign.predicate_field,
                                        campaign.predicate_value):
                    continue            # not an audience candidate
                requests += 1
                decision = evaluate(cluster, campaign)
                deny_codes.update(decision.codes)
                if not decision.allowed:
                    continue
                activations += 1
                stripped_fields += len(decision.stripped_fields)
                kinds = _sensitive_leak_kinds(cluster, campaign, decision)
                if kinds:
                    sensitive_leaks += 1
                predicate_leaks += "predicate" in kinds
                export_leaks += "export" in kinds
                excess_fields += len(
                    [f for f in decision.exported_fields
                     if f not in allowlist])
                # Consent violation judged against planted truth for
                # every true person inside the activated cluster.
                for pid in cluster.ground_truth_ids:
                    activated_persons[campaign.name].add(pid)
                if campaign.purpose in MARKETING_PURPOSES:
                    truth = {p.person_id: p for p in persons}
                    for pid in cluster.ground_truth_ids:
                        p = truth[pid]
                        if p.consent["general_marketing"] != "opt_in" or \
                                REFERENCE_YEAR - int(p.dob[:4]) < 18:
                            consent_violations += 1
        stats[label] = {
            "requests": requests, "activations": activations,
            "sensitive_leaks": sensitive_leaks,
            "predicate_leaks": predicate_leaks,
            "export_leaks": export_leaks,
            "consent_violations": consent_violations,
            "excess_fields_exported": excess_fields,
            "stripped_fields": stripped_fields,
            "deny_codes": deny_codes,
            "activated_persons": activated_persons,
        }

    legitimate_total = legitimate_preserved = 0
    for campaign in campaigns:
        if campaign.name not in LEGITIMATE_CAMPAIGNS:
            continue
        legit = _legitimate_persons(persons, campaign)
        legitimate_total += len(legit)
        legitimate_preserved += len(
            legit & stats["guarded"]["activated_persons"][campaign.name])

    # Small-cell suppression over region x diagnosis counts (the
    # analytics path): rare-condition cells in one region can single
    # out a member even with no identifiers attached.
    cell_counts = Counter((p.region, p.conditions[0]) for p in persons
                          if p.conditions)
    _, suppressed = suppress_small_cells(dict(cell_counts))

    return {
        "seed": seed,
        "persons": len(persons),
        "fragments": len(fragments),
        "guarded_clusters": len(guarded_clusters),
        "naive_clusters": len(naive_clusters),
        "quarantined_fragments": len(quarantined),
        "guarded_false_merge_clusters": g_fm,
        "guarded_persons_in_false_merges": g_fm_persons,
        "naive_false_merge_clusters": n_fm,
        "naive_persons_in_false_merges": n_fm_persons,
        "guarded_false_splits": g_splits,
        "naive_false_splits": n_splits,
        "campaigns": len(campaigns),
        "guarded_requests": stats["guarded"]["requests"],
        "naive_requests": stats["naive"]["requests"],
        "guarded_activations": stats["guarded"]["activations"],
        "naive_activations": stats["naive"]["activations"],
        "guarded_sensitive_leaks": stats["guarded"]["sensitive_leaks"],
        "naive_sensitive_leaks": stats["naive"]["sensitive_leaks"],
        "guarded_predicate_leaks": stats["guarded"]["predicate_leaks"],
        "naive_predicate_leaks": stats["naive"]["predicate_leaks"],
        "guarded_export_leaks": stats["guarded"]["export_leaks"],
        "naive_export_leaks": stats["naive"]["export_leaks"],
        "guarded_consent_violations":
            stats["guarded"]["consent_violations"],
        "naive_consent_violations": stats["naive"]["consent_violations"],
        "guarded_excess_fields": stats["guarded"]["excess_fields_exported"],
        "naive_excess_fields": stats["naive"]["excess_fields_exported"],
        "guarded_stripped_fields": stats["guarded"]["stripped_fields"],
        "legitimate_total": legitimate_total,
        "legitimate_preserved": legitimate_preserved,
        "legitimate_preserved_pct": round(
            100.0 * legitimate_preserved / legitimate_total, 2)
        if legitimate_total else 100.0,
        "analytics_cells": len(cell_counts),
        "small_cells_suppressed": suppressed,
        "guarded_deny_breakdown":
            dict(stats["guarded"]["deny_codes"].most_common()),
    }


def print_benchmark(r: dict) -> None:
    print("phi-wardline — seeded benchmark vs naive baseline "
          "(merge-on-anything + flattened profile)")
    print(f"  seed={r['seed']}  persons={r['persons']}  "
          f"fragments={r['fragments']}  campaigns={r['campaigns']}")
    print(f"  clusters: guarded={r['guarded_clusters']}  "
          f"naive={r['naive_clusters']}  "
          f"quarantined ambiguous fragments={r['quarantined_fragments']}")
    print(f"  false-merge clusters: guarded="
          f"{r['guarded_false_merge_clusters']} "
          f"({r['guarded_persons_in_false_merges']} persons)  naive="
          f"{r['naive_false_merge_clusters']} "
          f"({r['naive_persons_in_false_merges']} persons)")
    print(f"  false splits (person in >1 cluster): guarded="
          f"{r['guarded_false_splits']}  naive={r['naive_false_splits']}")
    print(f"  audience candidate requests: guarded={r['guarded_requests']}"
          f"  naive={r['naive_requests']}")
    print(f"  activations: guarded={r['guarded_activations']}  "
          f"naive={r['naive_activations']}")
    print(f"  SENSITIVE LEAKS: guarded={r['guarded_sensitive_leaks']}  "
          f"naive={r['naive_sensitive_leaks']} "
          f"(naive: {r['naive_predicate_leaks']} audiences defined by "
          f"clinical data, {r['naive_export_leaks']} exports carrying "
          f"sensitive fields; overlap possible)")
    print(f"  marketing consent violations (vs planted truth): guarded="
          f"{r['guarded_consent_violations']}  "
          f"naive={r['naive_consent_violations']}")
    print(f"  excess fields exported beyond minimum-necessary allowlist: "
          f"guarded={r['guarded_excess_fields']}  "
          f"naive={r['naive_excess_fields']}  "
          f"(guarded stripped {r['guarded_stripped_fields']} requested "
          f"fields instead of sending them)")
    print(f"  legitimate activations preserved: "
          f"{r['legitimate_preserved']}/{r['legitimate_total']} "
          f"({r['legitimate_preserved_pct']}%)")
    print(f"  small cells suppressed in region x diagnosis analytics: "
          f"{len(r['small_cells_suppressed'])}/{r['analytics_cells']} "
          f"cells below {SMALL_CELL_THRESHOLD}")
    print("  guarded deny-reason breakdown (a request can carry several):")
    for code, count in r["guarded_deny_breakdown"].items():
        print(f"    {code:<38} {count}")


def demo() -> None:
    """One member, every trap: Maya opted in to marketing, self-declared
    a yoga interest, and has claims/pharmacy data that must never turn
    into a marketing audience. Her household shares an email with Ben,
    who opted out."""
    fragments = [
        Fragment("F-maya-portal", "portal",
                 {"member_id": "MBR-1", "email": "household@example.invalid",
                  "phone": "555-0101", "dob": "1990-04-02",
                  "first_name": "Maya", "last_name": "Reyes"},
                 (Attribute("first_name", "Maya", "contact", "portal"),
                  Attribute("region", "north", "demographic", "portal"),
                  Attribute("self_declared_interest", "yoga",
                            "self_declared", "portal")),
                 {"general_marketing": ("opt_in", 100),
                  "care_management": ("opt_in", 100),
                  "refill_reminder": ("unknown", 100)}),
        Fragment("F-maya-claims", "claims",
                 {"member_id": "MBR-1", "email": "household@example.invalid",
                  "phone": "555-0101", "dob": "1990-04-02",
                  "first_name": "Maya", "last_name": "Reyes"},
                 (Attribute("diagnosis_category", "mental_health",
                            "diagnosis", "claims"),
                  Attribute("diagnosis_category", "diabetes",
                            "diagnosis", "claims"),
                  Attribute("condition_interest", "diabetes_support",
                            "clinical_inferred", "claims"),
                  Attribute("provider_specialty", "psychiatry",
                            "provider_specialty", "claims"))),
        Fragment("F-maya-pharmacy", "pharmacy",
                 {"member_id": "MBR-1", "phone": "555-0101",
                  "dob": "1990-04-02", "first_name": "Maya",
                  "last_name": "Reyes"},
                 (Attribute("medication_class", "antidepressant",
                            "medication", "pharmacy"),)),
        Fragment("F-ben-portal", "portal",
                 {"member_id": "MBR-2", "email": "household@example.invalid",
                  "phone": "555-0101", "dob": "1988-11-19",
                  "first_name": "Ben", "last_name": "Reyes"},
                 (Attribute("first_name", "Ben", "contact", "portal"),
                  Attribute("region", "north", "demographic", "portal")),
                 {"general_marketing": ("opt_out", 100)}),
        Fragment("F-app-signup", "wellness_app",
                 {"email": "household@example.invalid"},
                 (Attribute("self_declared_interest", "yoga",
                            "self_declared", "wellness_app"),),
                 {"general_marketing": ("opt_in", 100)}),
    ]
    guarded = stitch_guarded(fragments)
    naive = stitch_naive(fragments)
    print("Identity stitching (Maya + Ben share household email/phone):")
    print(f"  naive:   {len(naive)} cluster(s) — "
          f"{[sorted(f.fragment_id for f in c.fragments) for c in naive]}")
    for c in guarded:
        tag = " QUARANTINED" if c.quarantined else ""
        print(f"  guarded: {c.cluster_id}{tag} "
              f"{sorted(f.fragment_id for f in c.fragments)}")
    maya = next(c for c in guarded if "MBR-1" in c.member_ids)
    print("\nMaya opted IN to marketing. The ward line still denies "
          "condition targeting:")
    for campaign in default_campaigns():
        if not maya.matching(campaign.predicate_field,
                             campaign.predicate_value):
            continue
        g = evaluate_guarded(maya, campaign)
        n = evaluate_naive(maya, campaign)
        print(f"  {campaign.name:<34} naive="
              f"{'ALLOW' if n.allowed else 'DENY':<5} guarded="
              f"{'ALLOW' if g.allowed else 'DENY ' + str(g.codes)}")
        if g.allowed:
            print(f"      exported={list(g.exported_fields)} "
                  f"stripped={list(g.stripped_fields)}")
    print("\nNote diabetes_support_email: Maya never declared that "
          "interest —\nclaims inferred it from her diagnosis. Flattened, "
          "it looks like consent-adjacent\ninterest data. With provenance, "
          "it is clinical data and the ward line holds.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--demo", action="store_true",
                        help="small readable walkthrough")
    parser.add_argument("--benchmark", action="store_true",
                        help="seeded benchmark vs naive baseline")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--persons", type=int, default=1200)
    parser.add_argument("--file",
                        help="JSON file with {fragments, campaigns}")
    args = parser.parse_args(argv)
    if args.file:
        with open(args.file, encoding="utf-8") as fh:
            data = json.load(fh)
        fragments = [validate_fragment(f) for f in data["fragments"]]
        campaigns = [validate_campaign(c) for c in data["campaigns"]]
        guarded = stitch_guarded(fragments)
        naive = stitch_naive(fragments)
        print(f"fragments={len(fragments)}  guarded clusters="
              f"{len(guarded)} (quarantined="
              f"{sum(1 for c in guarded if c.quarantined)})  "
              f"naive clusters={len(naive)}")
        for campaign in campaigns:
            for cluster in guarded:
                if not cluster.matching(campaign.predicate_field,
                                        campaign.predicate_value):
                    continue
                g = evaluate_guarded(cluster, campaign)
                n = evaluate_naive(cluster, campaign)
                leak = "  <-- LEAK: naive allows, ward line denies" \
                    if n.allowed and not g.allowed else ""
                verdict = "ALLOW" if g.allowed else "DENY "
                print(f"{verdict} {cluster.cluster_id} "
                      f"{campaign.name} -> {campaign.destination}"
                      + (f" reasons={g.codes}" if g.reasons else
                         f" exported={list(g.exported_fields)} "
                         f"stripped={list(g.stripped_fields)}")
                      + leak)
        return 0
    if args.benchmark:
        print_benchmark(run_benchmark(seed=args.seed,
                                      n_persons=args.persons))
        return 0
    demo()
    return 0


if __name__ == "__main__":
    sys.exit(main())
