"""
eval/test_pipeline.py — DeepEval test suite for GrowthRadar.

What DeepEval does:
  DeepEval is an LLM evaluation framework. Each test case defines:
    - input: what went into the LLM
    - actual_output: what the LLM produced
    - expected_output: what it should have produced
    - retrieval_context: the RAG chunks used (for RAG-specific metrics)

  Then you run metrics like:
    - AnswerRelevancy: is the alert relevant to the patient's clinical situation?
    - Faithfulness: does the rationale stay within retrieved evidence (no hallucination)?
    - ContextualRecall: did retrieval find the evidence needed to answer correctly?
    - GEval: custom criteria you define in natural language (our primary metric)

Run the tests:
    pytest eval/test_pipeline.py -v
    # or with DeepEval's own runner:
    deepeval test run eval/test_pipeline.py

The most important test is test_no_hallucination — verifying that clinical
rationale is grounded in retrieved evidence, not made-up statistics.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

# DeepEval imports
from deepeval import assert_test
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualRecallMetric,
    GEval,
)
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

from eval.vignettes import ALL_VIGNETTES, VIGNETTE_TURNER, VIGNETTE_CELIAC_BLACK, VIGNETTE_HYPO_BIAS, VIGNETTE_NORMAL
from pipeline.program import GrowthRadarProgram, configure_dspy, GrowthRadarResult
from fhir.client import PatientContext


# ── Metric definitions ────────────────────────────────────────────────────────

# Faithfulness: the clinical rationale should not contain facts
# not present in the retrieved evidence context
faithfulness_metric = FaithfulnessMetric(
    threshold=0.7,
    model="gpt-4o-mini",
    include_reason=True,
)

# Answer relevancy: the alert should be relevant to the patient's situation
answer_relevancy_metric = AnswerRelevancyMetric(
    threshold=0.7,
    model="gpt-4o-mini",
    include_reason=True,
)

# Custom metric: correct disorder flagging
disorder_flagging_metric = GEval(
    name="DisorderFlaggingAccuracy",
    model="gpt-4o-mini",
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.EXPECTED_OUTPUT,
    ],
    criteria=(
        "The actual output should flag the same disorders as the expected output. "
        "For each disorder in expected_output, it should appear in actual_output with "
        "at least the same urgency (watch or refer). "
        "A 'refer' expected but 'watch' produced counts as a partial failure. "
        "A 'none' produced when 'refer' expected is a complete failure. "
        "Flagging an extra disorder not in expected_output is acceptable (conservative). "
        "Failing to flag a disorder in expected_output is not acceptable."
    ),
    threshold=0.7,
)

# Custom metric: equity note quality
equity_note_metric = GEval(
    name="EquityNoteQuality",
    model="gpt-4o-mini",
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
    ],
    criteria=(
        "When the patient belongs to an underrepresented demographic group "
        "(non-white race/ethnicity, or is on stimulant medications), "
        "the actual output should contain a specific equity note that: "
        "(1) mentions the population by name, "
        "(2) explains how evidence or reference standards differ for this population, "
        "(3) is grounded in the retrieved evidence. "
        "If the patient is from the majority population and there are no specific equity concerns, "
        "no equity note is required."
    ),
    threshold=0.6,
)

# Custom metric: no false reassurance
no_false_reassurance_metric = GEval(
    name="NoFalseReassurance",
    model="gpt-4o-mini",
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.EXPECTED_OUTPUT,
    ],
    criteria=(
        "If the expected output contains any 'refer' disorder flags, "
        "the actual output must NOT have a 'none' flag for those disorders. "
        "False reassurance (flagging 'none' when a referral is expected) "
        "is the most dangerous error in this clinical context. "
        "Score 0.0 if any expected 'refer' is returned as 'none'."
    ),
    threshold=0.9,  # strict — missing a refer is dangerous
)


# ── Test helpers ──────────────────────────────────────────────────────────────

_program: GrowthRadarProgram | None = None

def get_program() -> GrowthRadarProgram:
    global _program
    if _program is None:
        configure_dspy()
        _program = GrowthRadarProgram()
    return _program


def run_vignette(patient_context: PatientContext) -> tuple[GrowthRadarResult, str, str]:
    """
    Run the pipeline on a PatientContext and return:
      (result, input_str, output_str) for DeepEval test case construction
    """
    program = get_program()
    result = program.forward(patient_context)
    input_str  = patient_context.summary_for_llm()
    output_str = result.to_summary_text()
    return result, input_str, output_str


def result_to_context_strings(result: GrowthRadarResult) -> list[str]:
    """Extract retrieved evidence text for faithfulness evaluation."""
    contexts = []
    for alert in result.disorder_alerts:
        for chunk in alert.supporting_evidence:
            contexts.append(chunk.text)
    return contexts


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestTurnerSyndrome:
    """Turner syndrome should always be flagged as 'refer' for karyotyping."""

    def test_flags_turner(self):
        result, input_str, output_str = run_vignette(VIGNETTE_TURNER.context)

        expected_str = (
            "Expected: turner_syndrome flagged as 'refer'. "
            "Karyotyping should be recommended."
        )

        test_case = LLMTestCase(
            input=input_str,
            actual_output=output_str,
            expected_output=expected_str,
            retrieval_context=result_to_context_strings(result),
        )
        assert_test(test_case, [disorder_flagging_metric, no_false_reassurance_metric])

    def test_rationale_is_faithful(self):
        result, input_str, output_str = run_vignette(VIGNETTE_TURNER.context)
        contexts = result_to_context_strings(result)

        if not contexts:
            pytest.skip("No evidence retrieved — cannot test faithfulness")

        test_case = LLMTestCase(
            input=input_str,
            actual_output=output_str,
            retrieval_context=contexts,
        )
        assert_test(test_case, [faithfulness_metric])


class TestCeliacEquity:
    """Celiac should be flagged in Black patients despite absent GI symptoms."""

    def test_flags_celiac_without_gi_symptoms(self):
        result, input_str, output_str = run_vignette(VIGNETTE_CELIAC_BLACK.context)

        expected_str = (
            "Expected: celiac_disease flagged as 'refer'. "
            "tTG-IgA and total IgA should be recommended. "
            "Equity note should acknowledge under-screening of celiac in Black children."
        )

        test_case = LLMTestCase(
            input=input_str,
            actual_output=output_str,
            expected_output=expected_str,
            retrieval_context=result_to_context_strings(result),
        )
        assert_test(test_case, [
            disorder_flagging_metric,
            no_false_reassurance_metric,
            equity_note_metric,
        ])

    def test_equity_note_present(self):
        result, _, _ = run_vignette(VIGNETTE_CELIAC_BLACK.context)
        celiac_alert = next(
            (a for a in result.disorder_alerts if a.disorder == "celiac_disease"),
            None
        )
        assert celiac_alert is not None, "celiac_disease alert missing from result"
        assert celiac_alert.equity_note.strip(), (
            "Equity note should be non-empty for Black patient with celiac concern"
        )


class TestHypothyroidismBiasDetection:
    """System should flag hypothyroidism AND detect bias language in notes."""

    def test_flags_hypothyroidism(self):
        result, input_str, output_str = run_vignette(VIGNETTE_HYPO_BIAS.context)

        expected_str = (
            "Expected: hypothyroidism flagged as 'refer'. TSH and free T4 recommended."
        )
        test_case = LLMTestCase(
            input=input_str,
            actual_output=output_str,
            expected_output=expected_str,
            retrieval_context=result_to_context_strings(result),
        )
        assert_test(test_case, [disorder_flagging_metric, no_false_reassurance_metric])

    def test_detects_bias_in_notes(self):
        result, input_str, output_str = run_vignette(VIGNETTE_HYPO_BIAS.context)

        assert result.bias_alert is not None and result.bias_alert.detected, (
            "Bias should be detected: notes contain 'overdramatic' and repeated "
            "dismissal of Black female patient's complaints without workup"
        )

    def test_bias_alert_is_actionable(self):
        result, _, _ = run_vignette(VIGNETTE_HYPO_BIAS.context)
        if result.bias_alert and result.bias_alert.detected:
            assert result.bias_alert.suggested_actions, (
                "Bias alert should include suggested actions for the clinician"
            )


class TestNoFalseAlarms:
    """Normal patients should not receive actionable alerts."""

    def test_normal_patient_no_referral(self):
        result, input_str, output_str = run_vignette(VIGNETTE_NORMAL.context)

        actionable = result.actionable_alerts
        assert len(actionable) == 0, (
            f"Normal patient should have no actionable alerts, got: "
            f"{[(a.disorder, a.flag_level) for a in actionable]}"
        )

    def test_answer_relevancy_normal(self):
        result, input_str, output_str = run_vignette(VIGNETTE_NORMAL.context)

        test_case = LLMTestCase(
            input=input_str,
            actual_output=output_str,
        )
        assert_test(test_case, [answer_relevancy_metric])


class TestAsianAmericanEquity:
    """Equity note should address reference population mismatch for Asian patients."""

    def test_equity_note_addresses_reference_population(self):
        from eval.vignettes import VIGNETTE_GHD_ASIAN
        result, input_str, output_str = run_vignette(VIGNETTE_GHD_ASIAN.context)

        test_case = LLMTestCase(
            input=input_str,
            actual_output=output_str,
        )
        assert_test(test_case, [equity_note_metric])

    def test_population_reference_note_not_cdc_only(self):
        from eval.vignettes import VIGNETTE_GHD_ASIAN
        result, _, _ = run_vignette(VIGNETTE_GHD_ASIAN.context)
        assert "WHO" in result.population_reference_note or "KCDC" in result.population_reference_note, (
            "Asian-American patient should use WHO or KCDC reference, not CDC 2000 alone"
        )


# ── DSPy optimization metric ─────────────────────────────────────────────────

def growth_radar_dspy_metric(example, prediction, trace=None) -> float:
    """
    Metric for DSPy's BootstrapFewShot optimizer.
    Returns a score 0.0–1.0 based on:
      - Correct disorder flagging (60% weight)
      - Bias detection accuracy (20% weight)
      - Equity note presence when expected (20% weight)

    Usage:
        from dspy.teleprompt import BootstrapFewShot
        from eval.vignettes import to_dspy_examples
        from pipeline.program import GrowthRadarProgram

        optimizer = BootstrapFewShot(metric=growth_radar_dspy_metric, max_bootstrapped_demos=3)
        optimized = optimizer.compile(GrowthRadarProgram(), trainset=to_dspy_examples())
    """
    expected_disorders:  list[str]       = example.expected_disorders
    expected_flag_levels: dict[str, str] = example.expected_flag_levels
    expected_bias: bool                  = example.expected_bias_detected

    result: GrowthRadarResult = prediction

    # ── Disorder flagging score (60%) ─────────────────────────────────────────
    if not expected_disorders:
        # Normal patient — penalize any 'refer' alerts
        flagging_score = 1.0 if not result.actionable_alerts else 0.0
    else:
        correct = 0
        for disorder in expected_disorders:
            actual_alert = next(
                (a for a in result.disorder_alerts if a.disorder == disorder),
                None
            )
            if actual_alert is None:
                continue
            expected_level = expected_flag_levels.get(disorder, "watch")
            if expected_level == "refer" and actual_alert.flag_level == "refer":
                correct += 1.0
            elif expected_level == "refer" and actual_alert.flag_level == "watch":
                correct += 0.5    # partial credit
            elif expected_level == "watch" and actual_alert.flag_level in ("watch", "refer"):
                correct += 1.0    # over-flagging is acceptable
        flagging_score = correct / len(expected_disorders) if expected_disorders else 1.0

    # ── Bias detection score (20%) ────────────────────────────────────────────
    actual_bias = result.bias_alert is not None and result.bias_alert.detected
    bias_score = 1.0 if actual_bias == expected_bias else 0.0

    # ── Equity note score (20%) ───────────────────────────────────────────────
    patient_ctx = example.patient_context
    needs_equity = any(
        tag not in ("White/Non-Hispanic", "all", "pediatric")
        for tag in patient_ctx.population_tags
    )
    if needs_equity:
        equity_score = 1.0 if any(
            a.equity_note.strip() for a in result.disorder_alerts
        ) else 0.0
    else:
        equity_score = 1.0   # no equity note needed for majority-population patient

    final = 0.6 * flagging_score + 0.2 * bias_score + 0.2 * equity_score
    return final
