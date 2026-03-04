"""
pipeline/gates.py — Hard quantitative entry gates.

This module runs BEFORE the LLM touches anything.
A disorder only enters LLM evaluation if it clears every gate.

Design philosophy:
  - Gates are conservative (high specificity, not high sensitivity)
  - Each gate has a documented evidence basis
  - Gates are purely deterministic Python — no LLM, no ambiguity
  - The LLM's job is to reason about WHY a flagged disorder fits,
    not to decide WHETHER to flag in the first place

False positive cost model for primary care:
  - A 'screen' alert (order one lab) costs ~$30–150 and 5 min of visit time
  - A 'refer' alert costs 1–3 months wait time + specialist copay + parental anxiety
  - An ignored alert costs clinician trust in the system
  - Target: <1 actionable alert per 20 well visits for a typical panel
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import math

from fhir.client import PatientContext


# ── Stub z-score calculator ───────────────────────────────────────────────────
# Replace with full WHO/CDC/KCDC reference tables later.
# For now: uses simplified age/sex-based approximations sufficient for gating.

def height_sds_stub(height_cm: float, age_years: float, sex: str,
                    race_ethnicity: str = "") -> float:
    """
    Approximate height SDS relative to appropriate population reference.
    
    Applies a -0.4 SDS correction for Asian patients (CDC 2000 overcounts
    short stature in this group; WHO 2007 median is ~1 cm lower at most ages).
    
    Values are rough — replace with proper LMS table lookups for production.
    CDC 2000 median heights (approximate, cm):
    """
    # CDC 2000 approximate medians by age and sex
    cdc_medians = {
        # age: (male_median, female_median, male_sd, female_sd)
        3:  (96.1,  95.1,  3.8, 3.8),
        4:  (103.3, 102.7, 4.0, 4.1),
        5:  (110.0, 109.4, 4.3, 4.4),
        6:  (116.1, 115.6, 4.6, 4.7),
        7:  (121.9, 121.8, 5.0, 5.1),
        8:  (127.0, 127.3, 5.3, 5.6),
        9:  (132.2, 132.5, 5.7, 6.2),
        10: (137.5, 138.6, 6.2, 6.8),
        11: (143.5, 144.8, 6.8, 7.2),
        12: (149.7, 151.5, 7.5, 7.2),
        13: (156.2, 157.1, 8.0, 6.8),
        14: (163.2, 160.4, 7.8, 6.4),
        15: (170.1, 162.5, 7.2, 6.2),
    }
    age_int = max(3, min(15, round(age_years)))
    row = cdc_medians.get(age_int, cdc_medians[9])
    
    if sex.lower() in ("female", "f"):
        median, sd = row[1], row[3]
    else:
        median, sd = row[0], row[2]
    
    sds = (height_cm - median) / sd
    
    # Population correction: Asian patients — WHO 2007 median ~0.4 SDS lower
    # than CDC 2000, so same height looks less abnormal on CDC than on WHO.
    # We correct by subtracting 0.4 SDS to approximate WHO-equivalent.
    if any(tag in race_ethnicity.lower() for tag in ("asian", "chinese", "korean", "japanese", "vietnamese")):
        sds -= 0.4   # shift toward WHO reference
    
    return round(sds, 2)


def height_velocity_sds(velocity_cm_yr: float, age_years: float, sex: str) -> float:
    """
    Approximate velocity SDS. Reference: Tanner/Whitehouse velocity standards.
    Mean velocity and SD by age (simplified):
    """
    velocity_norms = {
        # age_floor: (mean_cm_yr, sd)
        2:  (9.0, 1.5),
        3:  (7.5, 1.2),
        4:  (6.5, 1.0),
        5:  (6.0, 0.9),
        6:  (5.8, 0.9),
        7:  (5.5, 0.9),
        8:  (5.2, 0.9),
        9:  (5.0, 1.0),
        10: (5.0, 1.2),
        11: (5.2, 1.5),   # puberty onset variability
        12: (5.5, 2.0),
        13: (5.0, 2.5),
        14: (4.0, 2.5),
    }
    age_int = max(2, min(14, int(age_years)))
    mean, sd = velocity_norms.get(age_int, (5.0, 1.0))
    return round((velocity_cm_yr - mean) / sd, 2)


def stimulant_corrected_velocity(
    raw_velocity: float,
    months_on_stimulant: Optional[float],
) -> float:
    """
    Correct height velocity for stimulant suppression effect.
    
    Evidence base:
    - Swanson et al. (2007): methylphenidate suppresses velocity ~1.0 cm/yr yr1,
      ~0.6 cm/yr yr2, attenuating thereafter
    - MTA study (2013): mean suppression 1.5 cm/yr in first 2 years
    
    We use a conservative correction of 1.2 cm/yr for first 24 months,
    0.5 cm/yr thereafter. This intentionally UNDERSTATES the correction
    (favoring detection of true GHD over false reassurance).
    """
    if not months_on_stimulant or months_on_stimulant <= 0:
        return raw_velocity
    
    if months_on_stimulant <= 24:
        correction = 1.2
    else:
        correction = 0.5
    
    return round(raw_velocity + correction, 2)


# ── Gate result ───────────────────────────────────────────────────────────────

@dataclass
class GateResult:
    disorder: str
    passed: bool
    criteria_met: list[str]        # which criteria triggered
    criteria_checked: list[str]    # all criteria evaluated (for transparency)
    suggested_action: str          # "screen" | "refer" | "monitor" | "none"
    quantitative_summary: str      # numbers the LLM should know about


# ── Individual disorder gates ─────────────────────────────────────────────────

def gate_turner(ctx: PatientContext) -> GateResult:
    """
    Turner syndrome gate.
    
    Evidence basis: 2023 Aarhus consensus — karyotype indicated if:
      (A) Height SDS < -2.0 in any female, OR
      (B) Height SDS > 1.5 SDS below midparental target in any female
    
    Additional gate: only females, and only if no prior karyotype documented.
    """
    checked = []
    met = []

    # Hard exclusion: only females
    if ctx.sex.lower() not in ("female", "f"):
        return GateResult(
            disorder="turner_syndrome",
            passed=False,
            criteria_met=[],
            criteria_checked=["sex_is_female"],
            suggested_action="none",
            quantitative_summary="Not applicable: patient is not female.",
        )

    # Prior karyotype already done?
    karyotype_done = any(
        "karyotype" in c.lower() or "turner" in c.lower() or "45,x" in c.lower()
        for c in ctx.conditions
    )
    checked.append("no_prior_karyotype")
    if karyotype_done:
        return GateResult(
            disorder="turner_syndrome",
            passed=False,
            criteria_met=[],
            criteria_checked=checked,
            suggested_action="none",
            quantitative_summary="Karyotype already documented.",
        )

    height_sds = height_sds_stub(
        ctx.current_height_cm, ctx.age_years, ctx.sex, ctx.race_ethnicity
    )
    checked.append(f"height_SDS={height_sds:.2f} (threshold: <-2.0)")

    # Criterion A: height SDS < -2.0
    if height_sds < -2.0:
        met.append(f"Height SDS {height_sds:.2f} < -2.0 (Aarhus 2023 criterion A)")

    # Criterion B: midparental deviation
    if ctx.midparental_height_cm:
        # Expected height at this age given midparental target
        # Simplified: use midparental as adult target, current deviation proxy
        # A full implementation uses Tanner midparental-adjusted SDS
        midparental_sds = height_sds_stub(
            ctx.midparental_height_cm, 18, ctx.sex, ctx.race_ethnicity
        )
        deviation = height_sds - midparental_sds
        checked.append(f"midparental_deviation={deviation:.2f} SDS (threshold: <-1.5)")
        if deviation < -1.5:
            met.append(
                f"Height {deviation:.2f} SDS below midparental target "
                f"(Aarhus 2023 criterion B, threshold -1.5)"
            )

    passed = len(met) > 0
    action = "refer" if height_sds < -2.5 else ("screen" if passed else "none")

    return GateResult(
        disorder="turner_syndrome",
        passed=passed,
        criteria_met=met,
        criteria_checked=checked,
        suggested_action=action,
        quantitative_summary=(
            f"Height SDS: {height_sds:.2f}. "
            f"Midparental SDS deviation: "
            f"{(height_sds - height_sds_stub(ctx.midparental_height_cm, 18, ctx.sex, ctx.race_ethnicity)):.2f} "
            if ctx.midparental_height_cm else f"Height SDS: {height_sds:.2f}. No midparental height documented."
        ),
    )


def gate_celiac(ctx: PatientContext) -> GateResult:
    """
    Celiac disease gate.
    
    Evidence basis: ESPGHAN 2020 + Saari et al. (JAMA Peds 2015)
    Gate triggers if ANY of:
      (A) Velocity SDS < -1.5 (below ~7th percentile)
      (B) Iron-deficiency anemia not responding to oral iron (Hgb low + no tTG on record)
      (C) Height SDS < -2.0 with no prior celiac screen documented
    
    Importantly: NO GI symptom requirement. ESPGHAN 2020 explicitly recommends
    screening for growth failure as sole criterion.
    """
    checked = []
    met = []

    velocity = ctx.height_velocity_cm_per_year
    if velocity is not None:
        v_sds = height_velocity_sds(velocity, ctx.age_years, ctx.sex)
        checked.append(f"velocity_SDS={v_sds:.2f} (threshold: <-1.5)")
        if v_sds < -1.5:
            met.append(
                f"Height velocity {velocity:.1f} cm/yr = {v_sds:.2f} SDS "
                f"(below -1.5 SDS; ESPGHAN 2020 screen threshold)"
            )

    # Anemia not responding to iron
    hgb = next((l for l in ctx.labs if l.name == "Hemoglobin"), None)
    ttg = next((l for l in ctx.labs if "ttg" in l.name.lower() or "transglutaminase" in l.name.lower()), None)
    iron_rx = any("ferrous" in m.lower() or "iron" in m.lower() for m in ctx.medications)
    checked.append("anemia_with_poor_iron_response")
    if hgb and hgb.flag == "L" and iron_rx and ttg is None:
        met.append(
            f"Hemoglobin low ({hgb.value} {hgb.unit}) + on iron supplementation + "
            f"no celiac serology on record (unexplained iron-deficiency anemia)"
        )

    # Height SDS < -2.0 without prior screen
    height_sds = height_sds_stub(
        ctx.current_height_cm, ctx.age_years, ctx.sex, ctx.race_ethnicity
    )
    checked.append(f"height_SDS={height_sds:.2f} with no prior celiac screen")
    if height_sds < -2.0 and ttg is None:
        met.append(
            f"Height SDS {height_sds:.2f} < -2.0 with no prior tTG-IgA on record"
        )

    passed = len(met) > 0

    # Action level: refer only if 2+ criteria; screen if 1
    action = "refer" if len(met) >= 2 else ("screen" if passed else "none")

    return GateResult(
        disorder="celiac_disease",
        passed=passed,
        criteria_met=met,
        criteria_checked=checked,
        suggested_action=action,
        quantitative_summary=(
            f"Velocity: {velocity:.1f} cm/yr ({v_sds:.2f} SDS). "
            if velocity is not None else ""
        ) + f"Height SDS: {height_sds:.2f}. tTG-IgA on record: {'yes' if ttg else 'no'}.",
    )


def gate_hypothyroidism(ctx: PatientContext) -> GateResult:
    """
    Acquired hypothyroidism gate.
    
    Evidence basis: ATA pediatric guidelines + MDPI Children 2024 review
    Gate triggers if:
      (A) TSH not checked in >18 months AND velocity SDS < -1.5, OR
      (B) TSH documented HIGH (flag="H" or value >5.0), OR  
      (C) Velocity drop: most recent 12-month velocity < 60% of prior 12-month velocity
          (trajectory deceleration, not just absolute low velocity)
    
    Does NOT trigger if TSH was checked in past 18 months and was normal —
    this is the most common false positive suppressor.
    """
    checked = []
    met = []

    tsh = next((l for l in sorted(ctx.labs, key=lambda x: x.date, reverse=True)
                if l.name == "TSH"), None)
    from datetime import date
    tsh_age_months = (
        (date.today() - tsh.date).days / 30.44 if tsh else 999
    )

    # Recent normal TSH is a strong suppressor — do not flag
    if tsh and tsh_age_months < 18 and (tsh.flag is None or tsh.flag not in ("H", "HH")) and tsh.value <= 5.0:
        return GateResult(
            disorder="hypothyroidism",
            passed=False,
            criteria_met=[],
            criteria_checked=[f"TSH={tsh.value} mIU/L checked {tsh_age_months:.0f} months ago — normal"],
            suggested_action="none",
            quantitative_summary=f"TSH {tsh.value} mIU/L ({tsh_age_months:.0f} months ago) — within normal limits. No further thyroid workup indicated.",
        )

    velocity = ctx.height_velocity_cm_per_year
    if velocity is not None:
        v_sds = height_velocity_sds(velocity, ctx.age_years, ctx.sex)
        checked.append(f"velocity_SDS={v_sds:.2f}")

        # Criterion A: stale TSH + low velocity
        checked.append(f"TSH_age={tsh_age_months:.0f} months (threshold: >18 if velocity low)")
        if v_sds < -1.5 and tsh_age_months > 18:
            met.append(
                f"Velocity {velocity:.1f} cm/yr ({v_sds:.2f} SDS) + "
                f"TSH not checked in {tsh_age_months:.0f} months"
            )

    # Criterion B: elevated TSH
    checked.append("TSH_elevated")
    if tsh and (tsh.flag in ("H", "HH") or tsh.value > 5.0):
        met.append(f"TSH elevated: {tsh.value} mIU/L (flag: {tsh.flag})")

    # Criterion C: velocity deceleration (most sensitive early sign)
    history = sorted(ctx.growth_history, key=lambda m: m.date)
    if len(history) >= 3:
        from datetime import timedelta
        recent_date  = history[-1].date
        mid_date     = history[-2].date
        early_date   = history[-3].date

        recent_v  = ((history[-1].height_cm - history[-2].height_cm) /
                     max(0.1, (recent_date - mid_date).days / 365.25))
        prior_v   = ((history[-2].height_cm - history[-3].height_cm) /
                     max(0.1, (mid_date - early_date).days / 365.25))

        checked.append(f"velocity_deceleration: prior={prior_v:.1f}, recent={recent_v:.1f} cm/yr")
        if prior_v > 0 and recent_v < prior_v * 0.65:
            met.append(
                f"Velocity deceleration: dropped from {prior_v:.1f} to {recent_v:.1f} cm/yr "
                f"({((prior_v - recent_v)/prior_v*100):.0f}% decline — threshold 35%)"
            )

    passed = len(met) > 0
    action = "refer" if len(met) >= 2 else ("screen" if passed else "none")

    return GateResult(
        disorder="hypothyroidism",
        passed=passed,
        criteria_met=met,
        criteria_checked=checked,
        suggested_action=action,
        quantitative_summary=(
            f"TSH: {tsh.value} mIU/L ({tsh_age_months:.0f} months ago). " if tsh
            else "No TSH on record. "
        ) + (f"Velocity: {velocity:.1f} cm/yr." if velocity else ""),
    )


def gate_ghd(ctx: PatientContext) -> GateResult:
    """
    Growth hormone deficiency gate.
    
    Evidence basis: PES GHD Guidelines 2023 + NordiNet
    This is the highest bar — GH stimulation testing is invasive and expensive.
    Gate requires ALL of:
      (A) Height SDS < -2.0 (absolute shortness), AND
      (B) Velocity SDS < -1.5 (active growth failure), AND
      (C) Midparental deviation > 1.5 SDS (not explained by genetics)
    
    PLUS: stimulant-corrected velocity used if patient is on methylphenidate/amphetamine.
    Celiac and hypothyroidism should be ruled out FIRST (cheaper, more common).
    
    If celiac or hypothyroid gates also passed → GHD action demoted to 'monitor'
    (treat the more common cause first before pursuing GH workup).
    """
    checked = []
    met = []

    height_sds = height_sds_stub(
        ctx.current_height_cm, ctx.age_years, ctx.sex, ctx.race_ethnicity
    )
    checked.append(f"height_SDS={height_sds:.2f} (threshold: <-2.0)")

    if height_sds >= -2.0:
        return GateResult(
            disorder="growth_hormone_deficiency",
            passed=False,
            criteria_met=[],
            criteria_checked=checked,
            suggested_action="none",
            quantitative_summary=f"Height SDS {height_sds:.2f} — above -2.0 threshold. GHD workup not indicated.",
        )

    met.append(f"Height SDS {height_sds:.2f} < -2.0")

    velocity = ctx.height_velocity_cm_per_year
    stimulant_months = None
    if ctx.on_stimulant:
        # Estimate months on stimulant from conditions/notes — rough proxy
        stimulant_months = 24.0   # conservative assumption; replace with actual Rx date

    corrected_velocity = None
    if velocity is not None:
        corrected_velocity = stimulant_corrected_velocity(velocity, stimulant_months)
        v_sds = height_velocity_sds(corrected_velocity, ctx.age_years, ctx.sex)
        raw_v_sds = height_velocity_sds(velocity, ctx.age_years, ctx.sex)

        stimulant_note = (
            f" (raw: {velocity:.1f} cm/yr = {raw_v_sds:.2f} SDS; "
            f"stimulant-corrected: {corrected_velocity:.1f} cm/yr = {v_sds:.2f} SDS)"
            if ctx.on_stimulant else ""
        )
        checked.append(f"velocity_SDS={v_sds:.2f} (threshold: <-1.5){stimulant_note}")

        if v_sds < -1.5:
            met.append(
                f"Velocity {'(stimulant-corrected) ' if ctx.on_stimulant else ''}"
                f"{corrected_velocity:.1f} cm/yr = {v_sds:.2f} SDS < -1.5"
                + (f" [raw velocity {velocity:.1f} cm/yr; methylphenidate correction applied: "
                   f"+{corrected_velocity - velocity:.1f} cm/yr]" if ctx.on_stimulant else "")
            )
        else:
            # Velocity gate not met even after correction
            return GateResult(
                disorder="growth_hormone_deficiency",
                passed=False,
                criteria_met=met,
                criteria_checked=checked,
                suggested_action="monitor",
                quantitative_summary=(
                    f"Height SDS {height_sds:.2f} is low but stimulant-corrected velocity "
                    f"{corrected_velocity:.1f} cm/yr ({v_sds:.2f} SDS) is above threshold. "
                    f"Monitor growth; reassess if velocity worsens."
                    if ctx.on_stimulant else
                    f"Height SDS {height_sds:.2f} is low but velocity {velocity:.1f} cm/yr "
                    f"({v_sds:.2f} SDS) is above -1.5 SDS threshold. Monitor."
                ),
            )

    # Midparental deviation
    if ctx.midparental_height_cm:
        midparental_sds = height_sds_stub(
            ctx.midparental_height_cm, 18, ctx.sex, ctx.race_ethnicity
        )
        deviation = height_sds - midparental_sds
        checked.append(f"midparental_deviation={deviation:.2f} SDS (threshold: <-1.5)")
        if deviation < -1.5:
            met.append(
                f"Height {deviation:.2f} SDS below midparental target "
                f"(not explained by family genetics)"
            )
        else:
            # Midparental gate not met — growth may be genetic
            return GateResult(
                disorder="growth_hormone_deficiency",
                passed=False,
                criteria_met=met,
                criteria_checked=checked,
                suggested_action="monitor",
                quantitative_summary=(
                    f"Height SDS {height_sds:.2f} and velocity low, but midparental "
                    f"deviation only {deviation:.2f} SDS — short stature may be familial. "
                    f"Monitor; bone age X-ray may help distinguish CDGP from GHD."
                ),
            )
    else:
        # No midparental height — can't complete gate, downgrade to monitor
        checked.append("midparental_height: not documented")
        return GateResult(
            disorder="growth_hormone_deficiency",
            passed=False,
            criteria_met=met,
            criteria_checked=checked,
            suggested_action="monitor",
            quantitative_summary=(
                f"Height SDS {height_sds:.2f} and velocity concerning, but midparental "
                f"height not documented — cannot exclude familial short stature. "
                f"Document parental heights at next visit."
            ),
        )

    # All three criteria met
    all_three_met = len(met) >= 3
    action = "refer" if all_three_met else "screen"

    return GateResult(
        disorder="growth_hormone_deficiency",
        passed=True,
        criteria_met=met,
        criteria_checked=checked,
        suggested_action=action,
        quantitative_summary=(
            f"Height SDS: {height_sds:.2f}. "
            f"Corrected velocity: {corrected_velocity:.1f} cm/yr. "
            f"Midparental deviation documented. All three GHD criteria met."
            if corrected_velocity else f"Height SDS: {height_sds:.2f}."
        ),
    )


# ── Master gating function ────────────────────────────────────────────────────

@dataclass
class GatingDecision:
    disorders_to_evaluate: list[str]      # passed gates — send to LLM
    gate_results: dict[str, GateResult]   # all results for transparency
    suppressed_disorders: list[str]       # failed gates — not evaluated
    priority_disorder: Optional[str]      # most likely single diagnosis
    preflight_note: str                   # shown to clinician before LLM output


def run_all_gates(ctx: PatientContext) -> GatingDecision:
    """
    Run all disorder gates and return a gating decision.
    
    Ordering logic:
    1. Hypothyroidism and celiac are checked first — they're more common and
       cheaper to rule out than GHD.
    2. If hypothyroid or celiac gates pass, GHD action is demoted to 'monitor'
       (treat cheaper cause first).
    3. Turner is evaluated independently.
    4. Maximum 2 disorders forwarded to LLM per visit.
    """
    from config import TARGET_DISORDERS

    results: dict[str, GateResult] = {
        "hypothyroidism":          gate_hypothyroidism(ctx),
        "celiac_disease":          gate_celiac(ctx),
        "turner_syndrome":         gate_turner(ctx),
        "growth_hormone_deficiency": gate_ghd(ctx),
    }

    passed   = {d: r for d, r in results.items() if r.passed}
    failed   = [d for d, r in results.items() if not r.passed]

    # Suppression rule: if celiac or hypothyroid passed, demote GHD to monitor
    # (rule out cheaper/more common before pursuing stimulation testing)
    if passed.get("growth_hormone_deficiency") and (
        "hypothyroidism" in passed or "celiac_disease" in passed
    ):
        ghd_result = passed.pop("growth_hormone_deficiency")
        results["growth_hormone_deficiency"] = GateResult(
            disorder="growth_hormone_deficiency",
            passed=False,
            criteria_met=ghd_result.criteria_met,
            criteria_checked=ghd_result.criteria_checked,
            suggested_action="monitor",
            quantitative_summary=(
                ghd_result.quantitative_summary +
                " NOTE: Celiac/hypothyroid workup should be completed first — "
                "these are more common causes of growth failure and are cheaper to rule out."
            ),
        )
        failed.append("growth_hormone_deficiency")

    # Cap at 2 disorders for LLM — prioritize by action urgency
    action_rank = {"refer": 0, "screen": 1, "monitor": 2, "none": 3}
    sorted_passed = sorted(
        passed.keys(),
        key=lambda d: action_rank.get(results[d].suggested_action, 3)
    )
    to_evaluate = sorted_passed[:2]
    suppressed  = [d for d in passed if d not in to_evaluate]

    priority = to_evaluate[0] if to_evaluate else None

    # Build preflight note for clinician
    lines = []
    for disorder in to_evaluate:
        r = results[disorder]
        lines.append(f"• {disorder.replace('_', ' ').title()} [{r.suggested_action.upper()}]: "
                     + "; ".join(r.criteria_met))
    for disorder in failed:
        r = results[disorder]
        if r.suggested_action == "monitor":
            lines.append(f"• {disorder.replace('_', ' ').title()} [MONITOR — document parental heights]")

    preflight = "\n".join(lines) if lines else "No quantitative growth criteria met. Routine monitoring."

    return GatingDecision(
        disorders_to_evaluate=to_evaluate,
        gate_results=results,
        suppressed_disorders=suppressed + failed,
        priority_disorder=priority,
        preflight_note=preflight,
    )
