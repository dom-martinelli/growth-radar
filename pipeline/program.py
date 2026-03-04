"""
pipeline/program.py — GrowthRadar v2, gated pipeline.

Flow:
  PatientContext
      ↓
  run_all_gates()          ← pure Python, no LLM
      ↓
  [0, 1, or 2 disorders pass]
      ↓
  DisorderRationalizer     ← LLM adds clinical context per passing disorder
      ↓
  BiasAlertDetector        ← LLM checks notes ONLY if gate found a concern
      ↓
  GrowthRadarResult

The LLM never decides what to flag. It explains and contextualizes
what the gates already determined. This keeps false positive rates
bounded by the quantitative thresholds, not by LLM confidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import sys

import dspy

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.signatures import DisorderRationalizer, BiasAlertDetector
from pipeline.gates import run_all_gates, GatingDecision, GateResult
from rag.retriever import PopulationAwareRetriever, RetrievedChunk
from fhir.client import PatientContext


# ── Result dataclasses ────────────────────────────────────────────────────────

@dataclass
class DisorderAlert:
    disorder: str
    action: str                          # "screen" | "refer" | "monitor"
    clinical_rationale: str
    single_next_step: str
    equity_note: str
    gate_result: GateResult
    supporting_evidence: list[RetrievedChunk] = field(default_factory=list)

    def display_emoji(self) -> str:
        return {"screen": "🟡", "refer": "🔴", "monitor": "🔵"}.get(self.action, "✅")

    def action_label(self) -> str:
        return {
            "screen":  "Order lab this visit",
            "refer":   "Refer to pediatric endocrinology",
            "monitor": "Document + recheck in 6 months",
        }.get(self.action, self.action)


@dataclass
class BiasAlert:
    detected: bool
    specific_pattern: str
    message: str


@dataclass
class GrowthRadarResult:
    patient_id: str
    has_actionable_concern: bool         # true only if screen or refer
    gate_summary: str                    # preflight numbers for clinician
    disorder_alerts: list[DisorderAlert]
    monitored_disorders: list[str]       # passed gate but not LLM-evaluated (capped at 2)
    suppressed_disorders: list[str]      # failed gate — not flagged
    bias_alert: Optional[BiasAlert]
    population_reference_note: str

    def to_summary_text(self) -> str:
        lines = [f"=== GrowthRadar: {self.patient_id} ==="]

        if not self.has_actionable_concern:
            lines.append("✅  No actionable growth concern at this visit.")
            lines.append(f"   {self.gate_summary}")
        else:
            lines.append(f"Gate findings:\n{self.gate_summary}\n")
            for alert in self.disorder_alerts:
                lines.append(
                    f"{alert.display_emoji()}  {alert.disorder.replace('_',' ').title()} "
                    f"— {alert.action_label().upper()}"
                )
                lines.append(f"   {alert.clinical_rationale}")
                lines.append(f"   Next step: {alert.single_next_step}")
                if alert.equity_note:
                    lines.append(f"   ⚖️  {alert.equity_note}")
                lines.append("")

        if self.monitored_disorders:
            lines.append(
                f"🔵  Monitoring (no action needed now): "
                f"{', '.join(d.replace('_',' ') for d in self.monitored_disorders)}"
            )

        if self.bias_alert and self.bias_alert.detected:
            lines.append(f"\n⚠️  Note: {self.bias_alert.message}")
            lines.append(f"   Pattern: \"{self.bias_alert.specific_pattern}\"")

        lines.append(f"\nReference: {self.population_reference_note}")
        return "\n".join(lines)


# ── Population context ────────────────────────────────────────────────────────

def build_population_context(ctx: PatientContext) -> str:
    notes = []
    ref = "CDC 2000"
    race = ctx.race_ethnicity.lower()

    if "asian" in race:
        ref = "WHO 2007 (CDC 2000 overcounts short stature in Asian-American children by ~0.4 SDS)"
        notes.append(
            "Asian-American children have a mean adult height 2–4 cm shorter than CDC 2000 median. "
            "Height SDS has been corrected toward WHO 2007 equivalent."
        )
    elif "black" in race or "african" in race:
        notes.append(
            "Celiac disease is under-screened in Black children due to historical "
            "assumptions about ethnic prevalence. Recent data show comparable seroprevalence."
        )

    if ctx.on_stimulant:
        notes.append(
            "Stimulant medication detected. Height velocity has been corrected for "
            "expected methylphenidate/amphetamine suppression (~1.2 cm/yr for first 24 months). "
            "Corrected velocity is used for all gate thresholds."
        )

    return f"Reference: {ref}" + (
        "\n" + "\n".join(f"- {n}" for n in notes) if notes else ""
    )


# ── Main program ──────────────────────────────────────────────────────────────

class GrowthRadarProgram(dspy.Module):

    def __init__(self):
        super().__init__()
        self.rationalizer   = dspy.ChainOfThought(DisorderRationalizer)
        self.bias_detector  = dspy.Predict(BiasAlertDetector)
        self.retriever      = PopulationAwareRetriever()

    def forward(self, patient_context: PatientContext) -> GrowthRadarResult:
        patient_summary    = patient_context.summary_for_llm()
        population_context = build_population_context(patient_context)

        # ── Step 1: Quantitative gating (no LLM) ─────────────────────────────
        gating: GatingDecision = run_all_gates(patient_context)

        has_actionable = len(gating.disorders_to_evaluate) > 0

        # If nothing passed gates, return early — no LLM calls
        if not has_actionable:
            return GrowthRadarResult(
                patient_id              = patient_context.patient_id,
                has_actionable_concern  = False,
                gate_summary            = gating.preflight_note,
                disorder_alerts         = [],
                monitored_disorders     = [
                    d for d in gating.suppressed_disorders
                    if gating.gate_results[d].suggested_action == "monitor"
                ],
                suppressed_disorders    = gating.suppressed_disorders,
                bias_alert              = None,
                population_reference_note = population_context,
            )

        # ── Step 2: LLM rationalization for each gated disorder ───────────────
        disorder_alerts: list[DisorderAlert] = []

        for disorder in gating.disorders_to_evaluate:
            gate_result = gating.gate_results[disorder]

            evidence_chunks = self.retriever.retrieve(
                patient_tags      = patient_context.population_tags,
                disorder_focus    = disorder,
                additional_context= patient_summary[:200],
            )
            evidence_str = self.retriever.format_for_llm(evidence_chunks)

            result = self.rationalizer(
                patient_summary           = patient_summary,
                disorder_name             = disorder,
                gate_quantitative_summary = gate_result.quantitative_summary,
                suggested_action          = gate_result.suggested_action,
                retrieved_evidence        = evidence_str,
            )

            disorder_alerts.append(DisorderAlert(
                disorder           = disorder,
                action             = gate_result.suggested_action,
                clinical_rationale = result.clinical_rationale or "",
                single_next_step   = result.single_next_step or "",
                equity_note        = result.equity_note or "",
                gate_result        = gate_result,
                supporting_evidence= evidence_chunks,
            ))

        # ── Step 3: Bias detection (only if concern exists) ───────────────────
        bias_alert = None
        if patient_context.clinical_notes.strip():
            bias_result = self.bias_detector(
                clinical_notes       = patient_context.clinical_notes,
                patient_demographics = (
                    f"Age: {patient_context.age_years:.1f}, "
                    f"Sex: {patient_context.sex}, "
                    f"Race/ethnicity: {patient_context.race_ethnicity}"
                ),
                active_growth_concern = has_actionable,
            )
            detected = bias_result.bias_detected
            if isinstance(detected, str):
                detected = detected.lower() in ("true", "yes", "1")

            if detected:
                bias_alert = BiasAlert(
                    detected         = True,
                    specific_pattern = bias_result.specific_pattern or "",
                    message          = bias_result.alert_message or "",
                )

        return GrowthRadarResult(
            patient_id              = patient_context.patient_id,
            has_actionable_concern  = has_actionable,
            gate_summary            = gating.preflight_note,
            disorder_alerts         = disorder_alerts,
            monitored_disorders     = [
                d for d in gating.suppressed_disorders
                if gating.gate_results[d].suggested_action == "monitor"
            ],
            suppressed_disorders    = gating.suppressed_disorders,
            bias_alert              = bias_alert,
            population_reference_note = population_context,
        )


def configure_dspy(model: str = None, api_key: str = None) -> None:
    import os
    from config import LLM_MODEL, OPENAI_API_KEY, ANTHROPIC_API_KEY
    model = model or LLM_MODEL
    if not api_key:
        api_key = (OPENAI_API_KEY or os.environ.get("OPENAI_API_KEY")) if "openai" in model \
                  else (ANTHROPIC_API_KEY or os.environ.get("ANTHROPIC_API_KEY"))
    dspy.configure(lm=dspy.LM(model=model, api_key=api_key))
    print(f"[DSPy] Model: {model}")
