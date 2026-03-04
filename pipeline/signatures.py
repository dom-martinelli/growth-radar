"""
pipeline/signatures.py — DSPy signatures (v2, specificity-tuned).

Key changes from v1:
  - Screener is REMOVED. Gates handle the initial filter; LLM only
    sees disorders that cleared quantitative thresholds.
  - DisorderFlagGenerator now receives the gate's quantitative summary
    as a hard constraint — it cannot flag a disorder the gate suppressed.
  - Flag levels map to specific clinical actions, not vague urgency.
  - LLM is explicitly instructed: if in doubt, do NOT escalate.
"""

import dspy


class DisorderRationalizer(dspy.Signature):
    """
    A specific growth disorder has been flagged by a quantitative screening
    algorithm based on this patient's growth data. Your task is to:

    1. Explain in plain clinical language WHY this flag was triggered,
       grounded in the retrieved evidence.
    2. Specify the SINGLE most useful next step (one lab or one action).
    3. Note any population-specific considerations that affect interpretation.

    You are NOT deciding whether to flag — the algorithm already did that.
    Your job is to provide context that helps the clinician act efficiently.

    Default to the most conservative actionable step. If the evidence is
    ambiguous, recommend the cheaper/lower-burden option.
    Do NOT recommend multiple tests or referrals simultaneously.
    Do NOT mention disorders that were not flagged by the algorithm.
    """

    patient_summary: str = dspy.InputField(
        desc="Patient demographics, growth history, medications, and labs"
    )
    disorder_name: str = dspy.InputField(
        desc="The specific disorder flagged by the quantitative gate"
    )
    gate_quantitative_summary: str = dspy.InputField(
        desc="The exact quantitative criteria that triggered this flag — "
             "treat these numbers as ground truth"
    )
    suggested_action: str = dspy.InputField(
        desc="Action level determined by gate: 'screen' (order one lab this visit) "
             "or 'refer' (pediatric endocrinology referral warranted)"
    )
    retrieved_evidence: str = dspy.InputField(
        desc="Relevant clinical literature passages for this disorder and patient population"
    )

    # Outputs
    clinical_rationale: str = dspy.OutputField(
        desc="2–3 sentences explaining the clinical concern in plain language. "
             "Must reference specific numbers from gate_quantitative_summary. "
             "Must not introduce statistics not present in retrieved_evidence."
    )
    single_next_step: str = dspy.OutputField(
        desc="The ONE most important next step. For 'screen': a specific lab test name. "
             "For 'refer': 'Refer to pediatric endocrinology — [brief reason]'. "
             "Single action only — no lists."
    )
    equity_note: str = dspy.OutputField(
        desc="If the patient's race/ethnicity, medication history, or other demographic "
             "factor changes how this result should be interpreted, state this specifically "
             "with reference to population-specific evidence. "
             "Empty string if standard interpretation applies."
    )


class BiasAlertDetector(dspy.Signature):
    """
    Review clinical notes for language patterns with documented associations
    with under-diagnosis in specific demographic groups.

    Flag ONLY if you find specific, named language patterns with strong
    empirical support. Do not speculate or flag based on general tone.
    
    Known high-confidence patterns (flag these):
    - Pain described as exaggerated/dramatic/drug-seeking in Black patients
    - Somatic symptoms attributed to anxiety/behavior in Black or female patients
      without documented workup
    - Repeated visit dismissals (3+ visits with same unworked-up complaint)
    - Weight/diet attribution for hypothyroid symptoms without TSH

    Do NOT flag:
    - Clinician expressing uncertainty
    - Reassurance language alone
    - Clinical shorthand or documentation style
    """

    clinical_notes: str = dspy.InputField(
        desc="Full text of prior clinical notes"
    )
    patient_demographics: str = dspy.InputField(
        desc="Patient sex, age, race/ethnicity"
    )
    active_growth_concern: bool = dspy.InputField(
        desc="Whether the quantitative gate found a growth concern — "
             "bias alerts are only surfaced when there is an active clinical concern"
    )

    bias_detected: bool = dspy.OutputField(
        desc="True ONLY if a named, high-confidence bias pattern is present "
             "AND active_growth_concern is True. False otherwise."
    )
    specific_pattern: str = dspy.OutputField(
        desc="If bias_detected: the exact phrase or pattern found, quoted from notes. "
             "Empty string otherwise."
    )
    alert_message: str = dspy.OutputField(
        desc="If bias_detected: one non-accusatory sentence for the clinician, "
             "naming the documented bias pattern and its evidence base. "
             "Empty string otherwise."
    )
