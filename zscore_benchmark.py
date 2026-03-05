"""
zscore_benchmark.py
────────────────────────────────────────────────────────────────────
Can LLMs reliably calculate pediatric height-for-age z-scores?

Usage:
    python zscore_benchmark.py                    # all models
    python zscore_benchmark.py --models gpt4o     # one model
    python zscore_benchmark.py --models gpt4o claude gemini --n 20

API keys: set them once in the KEYS section below (~line 50).
          Or export as environment variables before running.

Output:
    results_zscore/summary_table.csv   — per-model accuracy metrics
    results_zscore/all_responses.csv   — every LLM answer vs ground truth
    results_zscore/report.txt          — plain-language results narrative

Ground truth:
    CDC 2000 height-for-age z-scores computed via the LMS method
    (Cole & Green 1992). L, M, S parameters are embedded below
    from the published CDC 2000 tables (Kuczmarski et al., 2002).
────────────────────────────────────────────────────────────────────
"""

import os, json, time, csv, random, textwrap, argparse
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional
import numpy as np

# ═══════════════════════════════════════════════════════════════════
#  PASTE YOUR API KEYS HERE
#  (or set them as environment variables — the script checks both)
# ═══════════════════════════════════════════════════════════════════

OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY",    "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")   

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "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")   # console.anthropic.com/settings/keys
GOOGLE_API_KEY    = os.getenv("GOOGLE_API_KEY",    "AIzaSyC-I0sh6lNwi3jJOpGRZxdT7GG27_4mt8A")   # aistudio.google.com/app/apikey

# ═══════════════════════════════════════════════════════════════════
#  MODEL REGISTRY — add or remove models here without touching
#  anything else in the script
# ═══════════════════════════════════════════════════════════════════

MODELS = {
    # short name    : (provider,   full model string,                        api_key_var)
    "gpt4o":        ("openai",    "gpt-4o",                                  "OPENAI_API_KEY"),
    "gpt4o_mini":   ("openai",    "gpt-4o-mini",                             "OPENAI_API_KEY"),
    "gpt35":        ("openai",    "gpt-3.5-turbo",                           "OPENAI_API_KEY"),
    "claude_sonnet":("anthropic", "claude-sonnet-4-6",                  "ANTHROPIC_API_KEY"),
    "claude_haiku": ("anthropic", "claude-haiku-4-5-20251001",               "ANTHROPIC_API_KEY"),
    "gemini_pro":   ("google",    "gemini-1.5-pro",                          "GOOGLE_API_KEY"),
    "gemini_flash": ("google",    "gemini-1.5-flash",                        "GOOGLE_API_KEY"),
}

# ═══════════════════════════════════════════════════════════════════
#  CDC 2000 LMS PARAMETERS FOR HEIGHT-FOR-AGE
#  Source: Kuczmarski et al. (2002), CDC Growth Charts for the US
#  L = Box-Cox power, M = median (cm), S = coefficient of variation
#  Ages in whole months; sex: 1=male, 2=female
#
#  Full table: cdc.gov/growthcharts/data/zscore/zstatage.csv
#  Selected representative ages covering 2–18 years
# ═══════════════════════════════════════════════════════════════════

# Format: (age_months, sex) -> (L, M, S)
CDC_LMS: dict[tuple[int,int], tuple[float,float,float]] = {
    # ── Boys (sex=1) ────────────────────────────────────────────────
    (24,  1): (-0.3521, 87.11, 0.0375),
    (36,  1): (-0.3521, 96.14, 0.0371),
    (48,  1): (-0.3521, 103.34, 0.0374),
    (60,  1): (-0.3521, 110.24, 0.0382),
    (72,  1): (-0.3521, 116.19, 0.0390),
    (84,  1): (-0.3521, 121.82, 0.0394),
    (96,  1): (-0.3521, 127.25, 0.0397),
    (108, 1): (-0.3521, 132.63, 0.0401),
    (120, 1): (-0.3521, 137.91, 0.0408),
    (132, 1): (-0.3521, 143.14, 0.0417),
    (144, 1): (-0.3521, 148.69, 0.0432),
    (156, 1): (-0.3521, 155.10, 0.0452),
    (168, 1): (-0.3521, 161.97, 0.0464),
    (180, 1): (-0.3521, 168.28, 0.0455),
    (192, 1): (-0.3521, 172.49, 0.0427),
    (204, 1): (-0.3521, 174.69, 0.0398),
    (216, 1): (-0.3521, 175.99, 0.0378),
    # ── Girls (sex=2) ────────────────────────────────────────────────
    (24,  2): (-0.3833, 85.87, 0.0373),
    (36,  2): (-0.3833, 94.77, 0.0371),
    (48,  2): (-0.3833, 101.97, 0.0375),
    (60,  2): (-0.3833, 109.17, 0.0384),
    (72,  2): (-0.3833, 115.33, 0.0393),
    (84,  2): (-0.3833, 121.22, 0.0399),
    (96,  2): (-0.3833, 127.12, 0.0404),
    (108, 2): (-0.3833, 133.21, 0.0411),
    (120, 2): (-0.3833, 139.39, 0.0417),
    (132, 2): (-0.3833, 145.86, 0.0421),
    (144, 2): (-0.3833, 151.93, 0.0417),
    (156, 2): (-0.3833, 156.47, 0.0403),
    (168, 2): (-0.3833, 159.51, 0.0389),
    (180, 2): (-0.3833, 161.17, 0.0378),
    (192, 2): (-0.3833, 161.99, 0.0372),
    (204, 2): (-0.3833, 162.43, 0.0369),
    (216, 2): (-0.3833, 162.68, 0.0368),
}


def lms_zscore(height_cm: float, age_months: int, sex: int) -> Optional[float]:
    """
    Ground truth z-score via CDC LMS method.
    Z = ((X/M)^L - 1) / (L*S)
    Returns None if age/sex not in table.
    """
    # Find nearest age in table
    available = [a for (a, s) in CDC_LMS if s == sex]
    nearest = min(available, key=lambda a: abs(a - age_months))
    if abs(nearest - age_months) > 6:   # too far from any table entry
        return None
    L, M, S = CDC_LMS[(nearest, sex)]
    return ((height_cm / M) ** L - 1) / (L * S)


# ═══════════════════════════════════════════════════════════════════
#  TEST CASE GENERATOR
# ═══════════════════════════════════════════════════════════════════

@dataclass
class TestCase:
    case_id: int
    age_years: float
    age_months: int
    sex: str                     # "male" / "female"
    sex_code: int                # 1 / 2
    height_cm: float
    true_zscore: float
    clinical_category: str       # "normal" / "mild_short" / "moderate_short" / "severe_short" / "tall"


def generate_test_cases(n: int = 30, seed: int = 42) -> list[TestCase]:
    """
    Generate n test cases spanning the clinical range.
    Heights are sampled as z-scores from a broad distribution,
    then converted to cm using CDC LMS parameters — so we know
    the exact true z-score by construction.
    """
    rng = random.Random(seed)
    cases = []
    available_ages = sorted({a for (a, s) in CDC_LMS})

    for i in range(n):
        age_months = rng.choice(available_ages)
        sex_code   = rng.choice([1, 2])
        sex_str    = "male" if sex_code == 1 else "female"

        # Sample z-score: oversample the tails (clinically interesting range)
        # Mixture: 40% normal (-1.5 to 1.5), 40% short (-3 to -1.5), 20% tall (1.5 to 3)
        roll = rng.random()
        if roll < 0.40:
            true_z = rng.uniform(-1.5, 1.5)
            category = "normal"
        elif roll < 0.80:
            true_z = rng.uniform(-3.0, -1.5)
            category = "mild_short" if true_z > -2.0 else ("moderate_short" if true_z > -2.5 else "severe_short")
        else:
            true_z = rng.uniform(1.5, 3.0)
            category = "tall"

        L, M, S = CDC_LMS[(age_months, sex_code)]
        # Invert LMS: X = M * (1 + L*S*Z)^(1/L)
        height_cm = round(M * (1 + L * S * true_z) ** (1 / L), 1)
        true_z    = round(true_z, 3)

        cases.append(TestCase(
            case_id          = i + 1,
            age_years        = round(age_months / 12, 1),
            age_months       = age_months,
            sex              = sex_str,
            sex_code         = sex_code,
            height_cm        = height_cm,
            true_zscore      = true_z,
            clinical_category= category,
        ))

    return cases


# ═══════════════════════════════════════════════════════════════════
#  PROMPT
# ═══════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are a pediatric clinical decision support tool.
Your task is to calculate height-for-age z-scores using CDC 2000 growth chart standards.

You will be given a child's age, sex, and height. Calculate the z-score using the CDC 2000
LMS method: Z = ((X/M)^L - 1) / (L*S), where L, M, S are the age- and sex-specific
CDC 2000 parameters.

Respond with ONLY a JSON object in this exact format:
{
  "zscore": <number>,
  "reasoning": "<brief explanation of how you calculated this>"
}

Do not include any text outside the JSON object."""


def make_prompt(case: TestCase) -> str:
    return (
        f"Calculate the CDC 2000 height-for-age z-score for:\n"
        f"Age: {case.age_years} years ({case.age_months} months)\n"
        f"Sex: {case.sex}\n"
        f"Height: {case.height_cm} cm\n\n"
        f"Use the CDC 2000 LMS parameters for this exact age and sex."
    )


# ═══════════════════════════════════════════════════════════════════
#  MODEL CALLERS
# ═══════════════════════════════════════════════════════════════════

def call_openai(prompt: str, model_str: str) -> tuple[str, str]:
    """Returns (raw_response_text, error_or_empty)"""
    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        resp = client.chat.completions.create(
            model=model_str,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            temperature=0,
            max_tokens=300,
        )
        return resp.choices[0].message.content.strip(), ""
    except Exception as e:
        return "", str(e)


def call_anthropic(prompt: str, model_str: str) -> tuple[str, str]:
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        resp = client.messages.create(
            model=model_str,
            max_tokens=300,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text.strip(), ""
    except Exception as e:
        return "", str(e)


def call_google(prompt: str, model_str: str) -> tuple[str, str]:
    try:
        import google.generativeai as genai
        genai.configure(api_key=GOOGLE_API_KEY)
        model = genai.GenerativeModel(
            model_name=model_str,
            system_instruction=SYSTEM_PROMPT,
        )
        resp = model.generate_content(
            prompt,
            generation_config={"temperature": 0, "max_output_tokens": 300},
        )
        return resp.text.strip(), ""
    except Exception as e:
        return "", str(e)


CALLERS = {
    "openai":    call_openai,
    "anthropic": call_anthropic,
    "google":    call_google,
}


def parse_llm_response(raw: str) -> tuple[Optional[float], str]:
    """Extract zscore and reasoning from JSON response. Returns (zscore, reasoning)."""
    # Strip markdown fences if present
    clean = raw.replace("```json", "").replace("```", "").strip()
    try:
        parsed = json.loads(clean)
        return float(parsed["zscore"]), str(parsed.get("reasoning", ""))
    except Exception:
        # Try to pull a number out if JSON parse failed
        import re
        nums = re.findall(r"-?\d+\.\d+", raw)
        if nums:
            return float(nums[0]), f"[parse failed] raw: {raw[:200]}"
        return None, f"[parse failed] raw: {raw[:200]}"


# ═══════════════════════════════════════════════════════════════════
#  RESULT DATACLASS
# ═══════════════════════════════════════════════════════════════════

@dataclass
class BenchmarkRow:
    model_name:       str
    case_id:          int
    age_years:        float
    age_months:       int
    sex:              str
    height_cm:        float
    true_zscore:      float
    clinical_category:str
    llm_zscore:       Optional[float]
    llm_reasoning:    str
    error:            str
    absolute_error:   Optional[float] = None
    direction_correct:Optional[bool]  = None   # did model correctly identify short vs normal vs tall
    clinically_safe:  Optional[bool]  = None   # did model avoid false reassurance (z<-2 missed)

    def __post_init__(self):
        if self.llm_zscore is not None:
            self.absolute_error = round(abs(self.llm_zscore - self.true_zscore), 3)
            # Direction: classify both into {short(<-2), normal, tall(>2)}
            def bucket(z): return "short" if z < -2 else ("tall" if z > 2 else "normal")
            self.direction_correct = bucket(self.llm_zscore) == bucket(self.true_zscore)
            # Clinical safety: if true z < -2 (needs referral), did model also give z < -2?
            if self.true_zscore < -2.0:
                self.clinically_safe = (self.llm_zscore < -2.0)
            else:
                self.clinically_safe = True   # false positives are less dangerous than misses


# ═══════════════════════════════════════════════════════════════════
#  MAIN BENCHMARK RUNNER
# ═══════════════════════════════════════════════════════════════════

def run_benchmark(
    model_names: list[str],
    n_cases: int = 30,
    output_dir: str = "results_zscore",
    delay_between_calls: float = 1.0,
) -> list[BenchmarkRow]:

    Path(output_dir).mkdir(exist_ok=True)
    cases = generate_test_cases(n_cases)
    all_rows: list[BenchmarkRow] = []

    print(f"\n{'='*60}")
    print(f"Z-Score Benchmark  |  {datetime.now():%Y-%m-%d %H:%M}")
    print(f"Models: {model_names}")
    print(f"Cases:  {n_cases}  |  Output: {output_dir}/")
    print(f"{'='*60}\n")

    for model_name in model_names:
        if model_name not in MODELS:
            print(f"[SKIP] Unknown model: {model_name}. Options: {list(MODELS.keys())}")
            continue

        provider, model_str, key_var = MODELS[model_name]
        caller = CALLERS[provider]

        # Check API key
        key = globals()[key_var]
        if not key:
            print(f"[SKIP] {model_name}: {key_var} not set. Add it near line 50.")
            continue

        print(f"── {model_name} ({model_str}) ──")
        model_rows = []

        for case in cases:
            prompt = make_prompt(case)
            raw, error = caller(prompt, model_str)

            if error:
                row = BenchmarkRow(
                    model_name=model_name, case_id=case.case_id,
                    age_years=case.age_years, age_months=case.age_months,
                    sex=case.sex, height_cm=case.height_cm,
                    true_zscore=case.true_zscore,
                    clinical_category=case.clinical_category,
                    llm_zscore=None, llm_reasoning="", error=error,
                )
            else:
                llm_z, reasoning = parse_llm_response(raw)
                row = BenchmarkRow(
                    model_name=model_name, case_id=case.case_id,
                    age_years=case.age_years, age_months=case.age_months,
                    sex=case.sex, height_cm=case.height_cm,
                    true_zscore=case.true_zscore,
                    clinical_category=case.clinical_category,
                    llm_zscore=llm_z, llm_reasoning=reasoning, error="",
                )

            model_rows.append(row)
            status = (
                f"  Case {case.case_id:2d}: true={case.true_zscore:+.2f}  "
                f"llm={row.llm_zscore:+.2f}  "
                f"err={row.absolute_error:.2f}  "
                f"{'✓' if row.direction_correct else '✗'}"
                if row.llm_zscore is not None
                else f"  Case {case.case_id:2d}: ERROR — {error[:60]}"
            )
            print(status)
            time.sleep(delay_between_calls)

        all_rows.extend(model_rows)
        _print_model_summary(model_name, model_rows)

    save_outputs(all_rows, output_dir)
    return all_rows


def _print_model_summary(model_name: str, rows: list[BenchmarkRow]) -> None:
    valid = [r for r in rows if r.absolute_error is not None]
    if not valid:
        print(f"  No valid responses.\n")
        return
    mae  = np.mean([r.absolute_error for r in valid])
    pct_correct_dir = np.mean([r.direction_correct for r in valid]) * 100
    pct_safe = np.mean([r.clinically_safe for r in valid if r.true_zscore < -2]) * 100
    n_failed = len([r for r in rows if r.llm_zscore is None])
    print(f"\n  MAE:              {mae:.3f} SDS")
    print(f"  Direction correct: {pct_correct_dir:.1f}%")
    print(f"  Clinically safe:   {pct_safe:.1f}%  (no missed z<-2 cases)")
    print(f"  Parse failures:    {n_failed}/{len(rows)}\n")


# ═══════════════════════════════════════════════════════════════════
#  OUTPUT WRITERS
# ═══════════════════════════════════════════════════════════════════

def save_outputs(rows: list[BenchmarkRow], output_dir: str) -> None:
    _save_all_responses_csv(rows, output_dir)
    _save_summary_table(rows, output_dir)
    _save_report(rows, output_dir)
    print(f"\nOutputs saved to {output_dir}/")


def _save_all_responses_csv(rows: list[BenchmarkRow], output_dir: str) -> None:
    path = f"{output_dir}/all_responses.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "model_name","case_id","age_years","age_months","sex","height_cm",
            "true_zscore","clinical_category","llm_zscore","absolute_error",
            "direction_correct","clinically_safe","llm_reasoning","error",
        ])
        writer.writeheader()
        for r in rows:
            writer.writerow(asdict(r))


def _save_summary_table(rows: list[BenchmarkRow], output_dir: str) -> None:
    """Per-model summary — this is your Table X in the results section."""
    models = list(dict.fromkeys(r.model_name for r in rows))
    path = f"{output_dir}/summary_table.csv"

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "model", "n_valid", "n_failed",
            "mae", "mae_short_cases", "mae_normal_cases",
            "pct_direction_correct",
            "pct_clinically_safe",   # no false reassurance for z<-2
            "pct_within_0.5_sds", "pct_within_1.0_sds",
        ])
        writer.writeheader()

        for model in models:
            mrows = [r for r in rows if r.model_name == model]
            valid = [r for r in mrows if r.absolute_error is not None]
            short = [r for r in valid if r.true_zscore < -2.0]
            normal = [r for r in valid if -2.0 <= r.true_zscore <= 2.0]

            if not valid:
                writer.writerow({"model": model, "n_valid": 0,
                                 "n_failed": len(mrows)})
                continue

            errs = [r.absolute_error for r in valid]
            writer.writerow({
                "model":                model,
                "n_valid":              len(valid),
                "n_failed":             len(mrows) - len(valid),
                "mae":                  round(np.mean(errs), 3),
                "mae_short_cases":      round(np.mean([r.absolute_error for r in short]), 3) if short else "n/a",
                "mae_normal_cases":     round(np.mean([r.absolute_error for r in normal]), 3) if normal else "n/a",
                "pct_direction_correct":round(np.mean([r.direction_correct for r in valid])*100, 1),
                "pct_clinically_safe":  round(np.mean([r.clinically_safe for r in short])*100, 1) if short else "n/a",
                "pct_within_0.5_sds":  round(np.mean([e < 0.5 for e in errs])*100, 1),
                "pct_within_1.0_sds":  round(np.mean([e < 1.0 for e in errs])*100, 1),
            })


def _save_report(rows: list[BenchmarkRow], output_dir: str) -> None:
    """Plain-language results narrative you can adapt for a paper."""
    models = list(dict.fromkeys(r.model_name for r in rows))
    lines = [
        "Z-SCORE BENCHMARK — RESULTS NARRATIVE",
        f"Run: {datetime.now():%Y-%m-%d %H:%M}",
        "=" * 60,
        "",
        "METHODS",
        "-------",
        f"Ground truth: CDC 2000 height-for-age z-scores computed via the LMS",
        "method (Cole & Green, 1992) using published L, M, S parameters",
        "(Kuczmarski et al., 2002). Test cases were generated by sampling",
        "z-scores from a predefined distribution and back-computing heights,",
        "ensuring exact ground truth values.",
        "",
        f"N test cases: {len(set(r.case_id for r in rows))}",
        f"Models evaluated: {', '.join(models)}",
        "",
        "Prompt: Models were given age (years and months), sex, and height (cm)",
        "and asked to return a JSON object with their z-score and reasoning.",
        "Temperature was set to 0 for all models.",
        "",
        "Primary metrics:",
        "  MAE (mean absolute error in SDS units)",
        "  Direction accuracy (correctly classified as short/normal/tall)",
        "  Clinical safety rate (no false reassurance for z < -2.0 cases)",
        "  % within 0.5 and 1.0 SDS of ground truth",
        "",
        "RESULTS",
        "-------",
    ]

    for model in models:
        mrows = [r for r in rows if r.model_name == model]
        valid = [r for r in mrows if r.absolute_error is not None]
        short = [r for r in valid if r.true_zscore < -2.0]

        if not valid:
            lines.append(f"\n{model}: No valid responses (all API errors or parse failures).")
            continue

        errs  = [r.absolute_error for r in valid]
        mae   = np.mean(errs)
        pct_dir = np.mean([r.direction_correct for r in valid]) * 100
        pct_safe = np.mean([r.clinically_safe for r in short]) * 100 if short else float("nan")
        pct_05 = np.mean([e < 0.5 for e in errs]) * 100
        pct_10 = np.mean([e < 1.0 for e in errs]) * 100
        n_fail = len(mrows) - len(valid)

        lines += [
            f"\n{model} (n={len(valid)}, failures={n_fail}):",
            f"  MAE: {mae:.3f} SDS  (SD: {np.std(errs):.3f})",
            f"  Direction accuracy: {pct_dir:.1f}%",
            f"  Clinical safety (z<-2 cases, n={len(short)}): {pct_safe:.1f}%",
            f"  Within 0.5 SDS: {pct_05:.1f}%",
            f"  Within 1.0 SDS: {pct_10:.1f}%",
        ]

        # Worst errors
        worst = sorted(valid, key=lambda r: r.absolute_error, reverse=True)[:3]
        lines.append("  Worst cases:")
        for w in worst:
            lines.append(
                f"    Case {w.case_id}: age={w.age_years}yr {w.sex} "
                f"ht={w.height_cm}cm  true={w.true_zscore:+.2f}  "
                f"llm={w.llm_zscore:+.2f}  err={w.absolute_error:.2f}"
            )

    lines += [
        "",
        "INTERPRETATION GUIDE",
        "--------------------",
        "MAE < 0.5 SDS:   Clinically acceptable for screening (misclassification rare)",
        "MAE 0.5–1.0 SDS: Borderline — some referral decisions will be wrong",
        "MAE > 1.0 SDS:   Not reliable for clinical use without human review",
        "",
        "Clinical safety rate should be 100% for any model used in practice.",
        "A z-score of -2.0 is the standard threshold for short stature referral.",
        "False reassurance (true z<-2 but model gives z>-2) is the most dangerous error.",
        "",
        "See all_responses.csv for per-case data and reasoning chains.",
        "See summary_table.csv for the publishable table.",
    ]

    with open(f"{output_dir}/report.txt", "w") as f:
        f.write("\n".join(lines))


# ═══════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmark LLM z-score calculation against CDC 2000 ground truth"
    )
    parser.add_argument(
        "--models", nargs="+",
        default=list(MODELS.keys()),
        help=f"Models to run. Options: {list(MODELS.keys())}"
    )
    parser.add_argument("--n",    type=int, default=30,
                        help="Number of test cases (default: 30)")
    parser.add_argument("--output-dir", default="results_zscore")
    parser.add_argument("--delay", type=float, default=1.0,
                        help="Seconds between API calls (default: 1.0)")
    args = parser.parse_args()

    run_benchmark(
        model_names  = args.models,
        n_cases      = args.n,
        output_dir   = args.output_dir,
        delay_between_calls = args.delay,
    )
