# phi-wardline

Hunting one specific failure mode in healthcare Adobe Experience
Platform (AEP) / Real-Time CDP / AJO design: **a sensitive condition
leaking into a marketing audience.** Portal, claims, and pharmacy
fragments get stitched into one member profile, the profile is flattened
into name/value attributes, and provenance is lost. After that,
"interested in diabetes support" (self-declared in the portal) is
indistinguishable from "interested in diabetes support" (inferred from
a claims diagnosis), a medication class quietly acts as a diagnosis
proxy, a shared household email merges a spouse's consent into the
patient's profile — and a condition-targeted campaign activates. Every
check that ran, passed. The member may even have opted in to marketing:
marketing opt-in is not authorization to target someone *because of
their diagnosis*.

phi-wardline draws a ward line PHI may not cross into marketing:
attributes keep provenance and classification through stitching,
sensitive-condition suppression denies diagnosis — and its proxies —
as a marketing predicate regardless of marketing consent, consent is
purpose-bound, household identifiers never merge two members, and every
export is projected down to a minimum-necessary field allowlist.
Stdlib-only Python, synthetic seeded data.

**This is not Adobe software.** It makes no Adobe API calls and uses no
employer, patient, customer, or financial data. It is a local model of
the AEP/RTCDP/AJO *concepts* a consultant designs around in healthcare
(identity stitching, profile attributes, audience predicates, consent,
activation destinations), so the logic can be run, tested, and explained
in an interview. It is also **not a HIPAA compliance product and not
legal advice** — the consent and suppression rules are a simplified
local model of HIPAA-style principles (purpose limitation,
minimum-necessary, marketing authorization), not a regulatory reading.

## Run it

```bash
python3 phi_wardline.py --demo        # the leak, concretely
python3 phi_wardline.py --benchmark   # seeded benchmark vs naive baseline
python3 phi_wardline.py --file sample_fragments.json
python3 -m unittest test_phi_wardline -v   # 44 tests, stdlib only
```

No dependencies, no network, no API key. Python 3.10+.

## The failure mode, concretely

From `--demo` — Maya opted in to marketing and self-declared a yoga
interest; she never declared a diabetes-support interest (claims
inferred it), and she shares a household email/phone with Ben, who
opted out:

```
naive:   1 cluster — Maya, Ben, and the app signup all merged
guarded: Maya stitched across portal/claims/pharmacy; Ben separate;
         the email-only app signup quarantined as ambiguous

wellness_yoga_email            naive=ALLOW guarded=ALLOW (member_id, diagnosis stripped)
regional_wellness_email        naive=ALLOW guarded=ALLOW
diabetes_support_email         naive=ALLOW guarded=DENY [CLINICAL_PREDICATE_IN_MARKETING]
mental_health_targeted_email   naive=ALLOW guarded=DENY [CONDITION_MARKETING_PROHIBITED,
                                                         SENSITIVE_CONDITION_TARGETING]
antidepressant_proxy_email     naive=ALLOW guarded=DENY [CLINICAL_PREDICATE_IN_MARKETING]
diabetes_care_outreach         naive=ALLOW guarded=ALLOW (claims_history, medication stripped)
```

The same person, the same opt-in: general marketing she asked for and
care outreach from her own care team pass; anything whose audience is
*defined by* her diagnosis, her medication, or an interest inferred
from her claims does not. In `sample_fragments.json`, Priya — who
self-declared the identical `diabetes_support` interest in the portal —
is allowed that email. Flattened, Maya and Priya look the same. With
provenance, they are opposites.

## What it does

- **Provenance-carrying attributes** — every attribute keeps its source
  system (portal / claims / pharmacy / wellness app) and classification
  (`contact`, `demographic`, `self_declared`, `diagnosis`, `medication`,
  `provider_specialty`, `clinical_inferred`) through identity stitching.
  Nothing is flattened to name/value.
- **Sensitive-condition suppression** — diagnosis, medication class,
  provider specialty, and clinically-inferred interest are all clinical
  predicates; none may define a marketing or third-party audience, even
  with marketing opt-in. Sensitive categories (mental health, substance
  use, HIV/STI, reproductive, genetic, oncology) are denied with a
  distinct, higher-severity code; non-sensitive diagnoses (diabetes,
  hypertension, …) are still barred from marketing. `condition_marketing`
  as a purpose has no legitimate destination, and identifiable profiles
  are never shared to an ad network / lookalike seed in this model.
  Having a diagnosis does not block unrelated general marketing the
  member asked for — targeting *because of* it does.
- **Purpose-bound consent** — `care_management`, `refill_reminder`,
  `general_marketing`, and `third_party_sharing` are separate consents.
  Marketing requires express opt-in (unknown denies; care consent does
  not substitute). Care/refill run on the member relationship (unknown
  allows, opt-out denies). Consent is timestamp-ordered across fragments
  and fails closed on ties, so a stale opt-in never resurrects consent
  after an opt-out. Minors are never marketed to, and a profile with no
  date of birth cannot prove adult status, so it cannot carry a
  marketing activation (`AGE_UNVERIFIED`).
- **Household-safe identity stitching** — fragments merge on member_id,
  or email+dob, or phone+dob+full name, subject to a conflict guard
  (distinct member ids or conflicting dobs never merge). Shared
  household email/phone alone merges nobody — spouses and twins stay
  separate. A fragment with no member_id/dob whose email/phone points
  at two or more members is **quarantined**: kept, explained, excluded
  from activation, rather than credited to whoever merged first.
- **Minimum-necessary export projection** — each purpose has a field
  allowlist (marketing gets first name/contact/region/self-declared
  interest — never member_id, dob, diagnosis, or medication; care
  outreach gets the condition it is treating but not claims history;
  refill reminders get the medication but not the diagnosis). Excess
  requested fields are stripped and reported, never silently sent.
- **Small-cell suppression** — aggregate region × diagnosis analytics
  cells below 11 are suppressed, so a rare-condition count in one
  region cannot single out a member.
- **Explainable denials** — every rule runs, no short-circuit; a denial
  lists every reason with a stable code (`SENSITIVE_CONDITION_TARGETING`,
  `CONSENT_UNKNOWN_MARKETING`, `IDENTITY_QUARANTINED`, …).

## Measured against the naive baseline

Seeded synthetic benchmark (`--benchmark`, seed 42): 1,200 planted
members, 2,182 portal/claims/pharmacy/app fragments, 9 campaigns (4
legitimate: self-declared wellness, regional marketing, diabetes care
outreach, refill reminder; 5 leak paths: claims-inferred interest,
sensitive-diagnosis targeting, medication proxy, specialty proxy,
lookalike seed). Planted traps: households sharing email+phone, twins
sharing dob+last name+phone, minors, marketing opt-outs/unknowns,
sensitive conditions with medication/specialty proxies, ambiguous
email-only app signups. The baseline is the build most teams actually
ship: merge on any shared identifier, flatten attributes, check only
marketing opt-out, export every requested field. A **sensitive leak** is
a marketing/third-party activation whose audience was defined by
clinical data (predicate leak) or whose export carried sensitive fields
(export leak). Legitimate activations are defined from planted ground
truth (allowed provenance + consent + adult), not from either system's
output, so "preserved" measures real loss. Guarded leaks are 0 by
construction of the rules; the measured quantities are how badly the
baseline leaks, the false-merge counts, and that legitimate activation
survives.

| Metric | phi-wardline | Naive baseline |
| --- | ---: | ---: |
| Clusters from 2,182 fragments | 1,256 (9 quarantined) | 1,054 |
| **False-merge clusters** (>1 true member) | **0** (0 members) | **144** (290 members) |
| False splits (member in >1 cluster) | 56 | 0 |
| Audience candidate requests | 864 | 836 |
| Activations | 312 | 611 |
| **Sensitive leaks** | **0** | **357** |
| — audiences defined by clinical data | 0 | 158 |
| — exports carrying sensitive fields | 0 | 357 |
| Marketing consent violations (vs planted truth) | 0 | 241 |
| Excess fields exported beyond allowlist | 0 (420 stripped) | 927 |
| Legitimate activations preserved | 306/306 (100%) | — |
| Region × diagnosis cells suppressed (<11) | 38/50 | — |

Top guarded deny reasons: `CONSENT_OPT_OUT` 230,
`CONSENT_UNKNOWN_MARKETING` 178, `SENSITIVE_CONDITION_TARGETING` 139,
`CLINICAL_PREDICATE_IN_MARKETING` 83, `AGE_UNVERIFIED` 56,
`CONDITION_MARKETING_PROHIBITED` 54, `THIRD_PARTY_PHI_SHARING` 53
(a request can carry several).

The honest cost is visible in the table: the ward line trades false
merges for false splits. 56 members have an unstitched app fragment
that cannot carry marketing (no dob to verify adult status, or a
contested household email), where the naive stitcher "succeeds" by
merging them into someone else. Legitimate activation is unaffected
because those members' real profiles still activate.

Reproduce with `python3 phi_wardline.py --benchmark` (also try
`--seed 7 --persons 800`: 232 naive sensitive leaks, 96 naive
false-merge clusters, guarded 0 and 0, legitimate preserved 232/232).

## Architecture

```
portal fragment ────┐  self-declared interest, consent, contact
claims fragment ────┤  diagnosis, specialty, inferred interest
pharmacy fragment ──┤  medication class (diagnosis proxy)
app fragment ───────┘  email-only signup (ambiguous?)
        │
        ▼
household-safe stitching ──▶ clusters (provenance intact) + quarantine
        │                              │
        ▼                              ▼
campaign predicate ──────▶ ward-line evaluation ──▶ ALLOW + projected export
(purpose, destination,      sensitive suppression    or DENY + every reason
 requested fields)          purpose-bound consent
                            minimum-necessary fields
```

Single file, `phi_wardline.py`; tests in `test_phi_wardline.py`
(44 tests: schema validation, household/twin identity traps, quarantine,
consent ordering and purpose binding, sensitive/proxy/inferred
suppression, self-declared contrast, minimum-necessary projection,
small-cell suppression, benchmark invariants, seeded reproducibility,
and a proof that stitching never reads the planted ground-truth id).

## Limits — say this in an interview

This is a local simulation of AEP healthcare *concepts*, not Adobe
Experience Platform and not a HIPAA compliance system: no Adobe API, no
real identity graph, consent service, or audience engine, no real
patient data — every record is synthetic and seeded, and the rules are
a simplified model (for example, care/refill outreach on unknown
consent, the sensitive-category list, and the small-cell threshold of
11 are modelling choices, not legal readings; real programmes need
privacy counsel, BAAs, and purpose-specific authorization analysis).
Four honest limits of the approach itself: (1) suppression is only as
good as the classification — an attribute mislabelled `self_declared`
at ingestion, or a proxy nobody listed (a wellness-content view pattern
that correlates with a condition), crosses the line undetected, which
is why real designs pair this with ingestion contracts and proxy
audits; (2) the model denies condition marketing outright, where a
real member might validly authorize condition-specific communications —
the model chooses the fail-closed side of that trade; (3) identity
rules are deterministic and conservative, so nickname/name-change and
missing-dob fragments split rather than merge (56 false splits in the
benchmark) — probabilistic matching with review queues is the real-world
complement; (4) small-cell suppression at this population size removes
most region × diagnosis cells (38/50), a real utility/privacy trade
that has to be tuned, not just asserted. What it does show is the logic
underneath: why provenance must survive profile stitching, why proxies
count as diagnosis, why marketing consent cannot authorize condition
targeting, and how to make every denial explainable to an auditor.

## Skills this shows

Adobe Experience Platform / Real-Time CDP / AJO concepts for healthcare
(identity stitching, profile fragments, audience predicates, consent
purposes, activation destinations), HIPAA-style purpose limitation and
minimum-necessary design, sensitive-condition suppression, Python, unit
testing, benchmarking against a baseline. All are on the author's
resume; no employer data, systems, or proprietary configuration are
used here.
