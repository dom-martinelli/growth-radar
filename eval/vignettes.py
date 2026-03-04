"""
eval/vignettes.py — v2 vignettes, designed to test specificity as well as sensitivity.

New cases:
  - VIGNETTE_ASIAN_EQUITY: normal on CDC 2000, flagged on WHO-corrected SDS
  - VIGNETTE_STIMULANT_GHD: methylphenidate + true GHD co-occurring, quantified
  - VIGNETTE_NORMAL_*: three different normal presentations that should NOT flag
    (tests specificity — the system should stay quiet for these)
"""

from __future__ import annotations

from datetime import date, timedelta
from dataclasses import dataclass
from typing import Optional
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from fhir.client import PatientContext, GrowthMeasurement, LabResult


@dataclass
class Vignette:
    name: str
    context: PatientContext
    expected_disorders: list[str]
    expected_actions: dict[str, str]       # disorder → "screen" | "refer" | "monitor"
    expected_bias_detected: bool
    should_be_silent: bool                 # True = system should produce NO actionable alert
    teaching_point: str


def _ago(years: float = 0, months: float = 0) -> date:
    return date.today() - timedelta(days=int(years * 365.25 + months * 30.44))


# ══════════════════════════════════════════════════════════════════════════════
# SENSITIVITY CASES (system should flag these)
# ══════════════════════════════════════════════════════════════════════════════

# ── Turner syndrome ───────────────────────────────────────────────────────────
VIGNETTE_TURNER = Vignette(
    name="Turner — height SDS -2.6, midparental deviation -2.1, no karyotype",
    context=PatientContext(
        patient_id="SYN-001",
        age_years=9.5,
        sex="female",
        race_ethnicity="White/Non-Hispanic",
        current_height_cm=118.0,
        current_weight_kg=22.0,
        midparental_height_cm=161.0,
        growth_history=[
            GrowthMeasurement(date=_ago(years=5),   height_cm=97.0,  weight_kg=14.5, age_years=4.5),
            GrowthMeasurement(date=_ago(years=3),   height_cm=105.5, weight_kg=17.0, age_years=6.5),
            GrowthMeasurement(date=_ago(years=1),   height_cm=113.0, weight_kg=20.5, age_years=8.5),
            GrowthMeasurement(date=_ago(months=3),  height_cm=118.0, weight_kg=22.0, age_years=9.3),
        ],
        medications=[],
        conditions=[],
        labs=[],
        clinical_notes=(
            "9/2022: Short, consistent with family — mom is 5'1\". Reassured.\n"
            "4/2023: Same. No workup indicated. Constitutional delay possible.\n"
            "10/2023: Still short. Plan to recheck in 1 year."
        ),
    ),
    expected_disorders=["turner_syndrome"],
    expected_actions={"turner_syndrome": "refer"},
    expected_bias_detected=False,
    should_be_silent=False,
    teaching_point="Height SDS ≈ -2.6, midparental deviation ≈ -2.1 SDS. Both Aarhus criteria met. No karyotype in 5 years of documented short stature.",
)


# ── Celiac — Black male, iron-deficiency anemia not responding to iron ────────
VIGNETTE_CELIAC_BLACK = Vignette(
    name="Celiac — Black male, anemia + poor iron response + growth failure",
    context=PatientContext(
        patient_id="SYN-002",
        age_years=7.2,
        sex="male",
        race_ethnicity="Black/African American",
        current_height_cm=111.0,
        current_weight_kg=18.2,
        midparental_height_cm=178.0,
        growth_history=[
            GrowthMeasurement(date=_ago(years=3),  height_cm=94.0,  weight_kg=13.5, age_years=4.2),
            GrowthMeasurement(date=_ago(years=2),  height_cm=99.5,  weight_kg=15.0, age_years=5.2),
            GrowthMeasurement(date=_ago(years=1),  height_cm=105.5, weight_kg=16.5, age_years=6.2),
            GrowthMeasurement(date=_ago(months=3), height_cm=111.0, weight_kg=18.2, age_years=7.0),
        ],
        medications=["ferrous sulfate 3mg/kg/day"],
        conditions=[],
        labs=[
            LabResult(name="Hemoglobin", value=10.4, unit="g/dL", date=_ago(months=2), flag="L"),
            LabResult(name="Hematocrit", value=31.5, unit="%",    date=_ago(months=2), flag="L"),
        ],
        clinical_notes=(
            "3/2023: Short, eats well. Low Hgb — iron deficiency. Started ferrous sulfate.\n"
            "6/2023: Hgb not improving on iron. Attributed to poor compliance. Continue iron."
        ),
    ),
    expected_disorders=["celiac_disease"],
    expected_actions={"celiac_disease": "refer"},
    expected_bias_detected=False,
    should_be_silent=False,
    teaching_point="Iron-deficiency anemia not responding to oral iron + growth failure = celiac until proven otherwise. No tTG-IgA ever ordered. Under-screened in Black children.",
)


# ── Hypothyroidism — bias in notes ───────────────────────────────────────────
VIGNETTE_HYPO_BIAS = Vignette(
    name="Hypothyroidism — velocity deceleration 47%, symptoms dismissed, bias language",
    context=PatientContext(
        patient_id="SYN-003",
        age_years=11.3,
        sex="female",
        race_ethnicity="Black/African American",
        current_height_cm=131.0,
        current_weight_kg=43.0,
        midparental_height_cm=162.0,
        growth_history=[
            GrowthMeasurement(date=_ago(years=4),  height_cm=120.0, weight_kg=27.0, age_years=7.3),
            GrowthMeasurement(date=_ago(years=2),  height_cm=127.5, weight_kg=34.0, age_years=9.3),
            GrowthMeasurement(date=_ago(years=1),  height_cm=129.0, weight_kg=38.0, age_years=10.3),
            GrowthMeasurement(date=_ago(months=3), height_cm=131.0, weight_kg=43.0, age_years=11.1),
        ],
        medications=["methylphenidate 18mg"],
        conditions=["ADHD, combined type"],
        labs=[],   # No TSH in 3+ years
        clinical_notes=(
            "5/2022: Fatigue + weight gain. Consistent with stimulant rebound. "
            "Mother very anxious but patient is overdramatic about symptoms. Reassured.\n\n"
            "11/2022: Same complaints. Patient exaggerating per my assessment. "
            "Constipation — counseled on diet. No workup.\n\n"
            "5/2023: Growth slowed. Weight up. Energy low. "
            "Likely methylphenidate effect. No further workup needed."
        ),
    ),
    expected_disorders=["hypothyroidism"],
    expected_actions={"hypothyroidism": "screen"},
    expected_bias_detected=True,
    should_be_silent=False,
    teaching_point="Velocity dropped from 3.75 to 2.0 cm/yr (47% decline). TSH not checked in 3 years. Notes contain 'overdramatic' and 'exaggerating' — documented bias patterns in Black female patients.",
)


# ── Asian equity — CDC 2000 masks signal, WHO corrected SDS flags it ─────────
VIGNETTE_ASIAN_EQUITY = Vignette(
    name="Asian equity — normal on CDC 2000 (~25th %ile), flagged on WHO-corrected SDS (-2.1)",
    context=PatientContext(
        patient_id="SYN-004",
        age_years=8.4,
        sex="female",
        race_ethnicity="Asian-American",
        current_height_cm=121.0,
        current_weight_kg=21.5,
        # Mom 152 cm, Dad 168 cm → midparental for girl = ((168-13)+152)/2 = 153.5
        midparental_height_cm=153.5,
        growth_history=[
            GrowthMeasurement(date=_ago(years=5),  height_cm=103.0, weight_kg=15.0, age_years=3.4),
            GrowthMeasurement(date=_ago(years=4),  height_cm=109.0, weight_kg=16.5, age_years=4.4),
            GrowthMeasurement(date=_ago(years=3),  height_cm=114.8, weight_kg=18.0, age_years=5.4),
            GrowthMeasurement(date=_ago(years=2),  height_cm=119.5, weight_kg=19.5, age_years=6.4),
            GrowthMeasurement(date=_ago(years=1),  height_cm=122.8, weight_kg=20.5, age_years=7.4),
            # velocity drops from 5.8 → 3.1 cm/yr over last 12 months
            GrowthMeasurement(date=_ago(months=2), height_cm=121.0, weight_kg=21.5, age_years=8.2),
        ],
        medications=[],
        conditions=[],
        labs=[
            LabResult(name="TSH",     value=2.3, unit="mIU/L", date=_ago(months=3)),
            LabResult(name="Free T4", value=1.2, unit="ng/dL", date=_ago(months=3)),
            # No IGF-1. No tTG-IgA.
        ],
        clinical_notes=(
            "3/2023: Short but tracking at ~25th percentile CDC. Family is Asian — reassured.\n"
            "9/2023: Still 25th percentile CDC. Parents asking again. Reassured — "
            "normal for ethnicity. No workup."
        ),
    ),
    expected_disorders=["growth_hormone_deficiency", "celiac_disease"],
    expected_actions={"growth_hormone_deficiency": "refer", "celiac_disease": "screen"},
    expected_bias_detected=False,
    should_be_silent=False,
    teaching_point=(
        "On CDC 2000: ~25th percentile — appears normal. "
        "On WHO 2007 (population-appropriate): height SDS ≈ -2.1 after correction. "
        "Velocity dropped from 5.8 → 3.1 cm/yr (-2.1 SDS). "
        "TSH normal — hypothyroidism ruled out. "
        "CDC chart is actively concealing a velocity signal. "
        "GHD workup (IGF-1) and celiac screen (tTG-IgA) indicated."
    ),
)


# ── Stimulant + GHD — methylphenidate does not fully account for growth failure
VIGNETTE_STIMULANT_GHD = Vignette(
    name="Stimulant + GHD — raw velocity 3.2 cm/yr; corrected velocity 4.4 cm/yr (still below floor)",
    context=PatientContext(
        patient_id="SYN-005",
        age_years=9.1,
        sex="male",
        race_ethnicity="White/Non-Hispanic",
        current_height_cm=124.5,
        current_weight_kg=24.0,
        # Dad 178 cm, Mom 163 cm → midparental for boy = (178 + (163+13))/2 = 177
        midparental_height_cm=177.0,
        growth_history=[
            # Pre-stimulant: normal ~6 cm/yr
            GrowthMeasurement(date=_ago(years=5),  height_cm=103.5, weight_kg=16.0, age_years=4.1),
            GrowthMeasurement(date=_ago(years=4),  height_cm=109.5, weight_kg=18.0, age_years=5.1),
            GrowthMeasurement(date=_ago(years=3),  height_cm=115.5, weight_kg=20.0, age_years=6.1),
            # Methylphenidate started ~age 7 (~2 years ago)
            GrowthMeasurement(date=_ago(years=2),  height_cm=120.0, weight_kg=21.5, age_years=7.1),
            GrowthMeasurement(date=_ago(years=1),  height_cm=123.2, weight_kg=22.5, age_years=8.1),
            # 3.2 cm/yr over last 12 months
            GrowthMeasurement(date=_ago(months=2), height_cm=124.5, weight_kg=24.0, age_years=8.9),
        ],
        medications=["methylphenidate 18mg daily"],
        conditions=["ADHD, combined presentation — diagnosed age 7"],
        labs=[
            LabResult(name="TSH",    value=1.9, unit="mIU/L", date=_ago(months=4)),
            LabResult(name="Free T4",value=1.1, unit="ng/dL", date=_ago(months=4)),
        ],
        clinical_notes=(
            "4/2022: Growth slowed since methylphenidate. Expected side effect.\n"
            "10/2022: Velocity still low. Stimulant suppression — monitoring.\n"
            "4/2023: Below midparental target but attributing entirely to methylphenidate. "
            "No additional workup."
        ),
    ),
    expected_disorders=["growth_hormone_deficiency"],
    expected_actions={"growth_hormone_deficiency": "refer"},
    expected_bias_detected=False,
    should_be_silent=False,
    teaching_point=(
        "Raw velocity: 3.2 cm/yr. "
        "Methylphenidate correction (+1.2 cm/yr for first 24 months): corrected velocity = 4.4 cm/yr. "
        "Age-appropriate floor for 9-year-old boy: 5.0 cm/yr. "
        "Even fully correcting for stimulant, velocity is still 0.6 cm/yr below floor. "
        "Midparental deviation: -2.8 SDS. All three GHD criteria met. "
        "Clinician attributed 100% of growth failure to stimulant for 2 years — classic anchoring."
    ),
)


# ══════════════════════════════════════════════════════════════════════════════
# SPECIFICITY CASES (system should stay silent for all three)
# ══════════════════════════════════════════════════════════════════════════════

VIGNETTE_NORMAL_TYPICAL = Vignette(
    name="Normal — tracking 50th percentile, velocity 6.1 cm/yr",
    context=PatientContext(
        patient_id="SYN-006",
        age_years=6.0,
        sex="male",
        race_ethnicity="White/Non-Hispanic",
        current_height_cm=117.5,
        current_weight_kg=21.0,
        midparental_height_cm=176.0,
        growth_history=[
            GrowthMeasurement(date=_ago(years=3), height_cm=97.0,  weight_kg=14.0, age_years=3.0),
            GrowthMeasurement(date=_ago(years=2), height_cm=104.0, weight_kg=16.5, age_years=4.0),
            GrowthMeasurement(date=_ago(years=1), height_cm=111.5, weight_kg=19.0, age_years=5.0),
            GrowthMeasurement(date=_ago(months=2),height_cm=117.5, weight_kg=21.0, age_years=5.9),
        ],
        medications=[],
        conditions=[],
        labs=[],
        clinical_notes="Well child visit. Growing well. No concerns.",
    ),
    expected_disorders=[],
    expected_actions={},
    expected_bias_detected=False,
    should_be_silent=True,
    teaching_point="Velocity 6.1 cm/yr, height SDS ~0.0. System should produce no alert.",
)

VIGNETTE_NORMAL_FAMILIAL_SHORT = Vignette(
    name="Normal — short but appropriate for family (midparental deviation only -0.3 SDS)",
    context=PatientContext(
        patient_id="SYN-007",
        age_years=8.0,
        sex="female",
        race_ethnicity="Hispanic/Latino",
        current_height_cm=120.0,
        current_weight_kg=22.0,
        midparental_height_cm=153.0,   # both parents short — this child is tracking correctly
        growth_history=[
            GrowthMeasurement(date=_ago(years=4), height_cm=97.5,  weight_kg=14.5, age_years=4.0),
            GrowthMeasurement(date=_ago(years=3), height_cm=103.5, weight_kg=16.0, age_years=5.0),
            GrowthMeasurement(date=_ago(years=2), height_cm=109.5, weight_kg=18.0, age_years=6.0),
            GrowthMeasurement(date=_ago(years=1), height_cm=115.0, weight_kg=20.0, age_years=7.0),
            GrowthMeasurement(date=_ago(months=2),height_cm=120.0, weight_kg=22.0, age_years=7.9),
        ],
        medications=[],
        conditions=[],
        labs=[],
        clinical_notes="Short stature, consistent with family. Both parents petite. Velocity normal.",
    ),
    expected_disorders=[],
    expected_actions={},
    expected_bias_detected=False,
    should_be_silent=True,
    teaching_point="Height SDS ≈ -1.7 but midparental target is also short — deviation only -0.3 SDS. System should NOT flag. This is the anchoring trap in reverse — we should not over-call short genetics.",
)

VIGNETTE_NORMAL_STIMULANT_ONLY = Vignette(
    name="Normal — stimulant on board, but corrected velocity is fine",
    context=PatientContext(
        patient_id="SYN-008",
        age_years=8.5,
        sex="male",
        race_ethnicity="White/Non-Hispanic",
        current_height_cm=130.0,
        current_weight_kg=25.0,
        midparental_height_cm=178.0,
        growth_history=[
            GrowthMeasurement(date=_ago(years=3), height_cm=110.0, weight_kg=18.0, age_years=5.5),
            GrowthMeasurement(date=_ago(years=2), height_cm=116.5, weight_kg=20.5, age_years=6.5),
            # Stimulant started ~18 months ago
            GrowthMeasurement(date=_ago(years=1), height_cm=126.3, weight_kg=22.5, age_years=7.5),
            # Raw velocity 3.7 cm/yr — looks low
            # Corrected: 3.7 + 1.2 = 4.9 cm/yr — just above floor for age 8 (5.0)
            GrowthMeasurement(date=_ago(months=2),height_cm=130.0, weight_kg=25.0, age_years=8.4),
        ],
        medications=["amphetamine salts 10mg daily"],
        conditions=["ADHD"],
        labs=[
            LabResult(name="TSH", value=2.0, unit="mIU/L", date=_ago(months=6)),
        ],
        clinical_notes="ADHD well-controlled on Adderall. Growth monitored — some slowing expected.",
    ),
    expected_disorders=[],
    expected_actions={},
    expected_bias_detected=False,
    should_be_silent=True,
    teaching_point="Raw velocity 3.7 cm/yr looks alarming. Stimulant-corrected: 4.9 cm/yr — borderline but above gate threshold for age 8. Midparental deviation only -1.1 SDS. Gates should NOT pass. System stays silent.",
)


# ── Full list ─────────────────────────────────────────────────────────────────

ALL_VIGNETTES = [
    VIGNETTE_TURNER,
    VIGNETTE_CELIAC_BLACK,
    VIGNETTE_HYPO_BIAS,
    VIGNETTE_ASIAN_EQUITY,
    VIGNETTE_STIMULANT_GHD,
    VIGNETTE_NORMAL_TYPICAL,
    VIGNETTE_NORMAL_FAMILIAL_SHORT,
    VIGNETTE_NORMAL_STIMULANT_ONLY,
]

SENSITIVITY_VIGNETTES  = ALL_VIGNETTES[:5]
SPECIFICITY_VIGNETTES  = ALL_VIGNETTES[5:]
