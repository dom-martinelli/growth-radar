"""
main.py — Run GrowthRadar on a patient.

Three usage modes:
  1. Synthetic vignette (default, no API keys needed for FHIR):
        python main.py --vignette turner

  2. FHIR patient (requires FHIR_BASE_URL in .env):
        python main.py --fhir-patient <patient-id>

  3. DSPy optimization (requires labeled vignettes + API key):
        python main.py --optimize

DSPy optimization explained:
  After running the pipeline on your vignettes and seeing which cases it
  gets wrong, run --optimize. DSPy will:
    1. Run each vignette through the pipeline
    2. Identify which few-shot examples, when included in the prompt,
       would have led to better outputs
    3. Bake those examples into the signatures automatically
    4. Save an optimized version you can load with program.load(...)
  This is the core DSPy value proposition — you describe the task,
  give it labeled examples, and it optimizes the prompting strategy.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich import print as rprint

sys.path.insert(0, str(Path(__file__).parent))

console = Console()


def run_on_vignette(vignette_name: str) -> None:
    """Run the pipeline on one of the built-in synthetic vignettes."""
    from eval.vignettes import ALL_VIGNETTES
    from pipeline.program import GrowthRadarProgram, configure_dspy

    vignette_map = {v.name.split("—")[0].strip().lower().replace(" ", "_"): v for v in ALL_VIGNETTES}
    # Also allow short names
    short_map = {
        "turner": ALL_VIGNETTES[0],
        "celiac": ALL_VIGNETTES[1],
        "hypo":   ALL_VIGNETTES[2],
        "ghd":    ALL_VIGNETTES[3],
        "normal": ALL_VIGNETTES[4],
    }

    vignette = short_map.get(vignette_name.lower())
    if vignette is None:
        console.print(f"[red]Unknown vignette '{vignette_name}'. "
                      f"Options: {list(short_map.keys())}[/red]")
        sys.exit(1)

    console.rule(f"[bold blue]GrowthRadar — {vignette.name}")
    console.print(f"[dim]Teaching point: {vignette.teaching_point}[/dim]\n")

    configure_dspy()
    program = GrowthRadarProgram()

    with console.status("[bold green]Running pipeline..."):
        result = program.forward(vignette.context)

    _display_result(result, vignette.expected_disorders, vignette.expected_flag_levels)


def run_on_fhir_patient(patient_id: str) -> None:
    """Fetch patient from FHIR and run the pipeline."""
    from fhir.client import FHIRClient
    from pipeline.program import GrowthRadarProgram, configure_dspy
    from config import FHIR_BASE_URL

    console.print(f"[blue]Fetching patient {patient_id} from {FHIR_BASE_URL}...[/blue]")
    client = FHIRClient(base_url=FHIR_BASE_URL)

    with console.status("Fetching FHIR resources..."):
        patient_context = client.get_patient_context(patient_id)

    console.print(f"[green]Patient loaded: age {patient_context.age_years:.1f}, "
                  f"{patient_context.sex}, {patient_context.race_ethnicity}[/green]")

    configure_dspy()
    program = GrowthRadarProgram()

    with console.status("Running pipeline..."):
        result = program.forward(patient_context)

    _display_result(result)


def run_optimization() -> None:
    """
    Run DSPy BootstrapFewShot optimization over all vignettes.
    This improves the pipeline's prompts automatically based on labeled examples.
    """
    from pipeline.program import GrowthRadarProgram, configure_dspy
    from eval.vignettes import to_dspy_examples
    from eval.test_pipeline import growth_radar_dspy_metric
    import dspy
    from dspy.teleprompt import BootstrapFewShot

    configure_dspy()

    console.print("[bold]Running DSPy optimization...[/bold]")
    console.print("[dim]This will run the pipeline multiple times to find optimal few-shot examples.[/dim]\n")

    trainset = to_dspy_examples()
    console.print(f"Training examples: {len(trainset)}")

    optimizer = BootstrapFewShot(
        metric=growth_radar_dspy_metric,
        max_bootstrapped_demos=3,   # max few-shot examples per signature
        max_labeled_demos=2,
    )

    program = GrowthRadarProgram()

    with console.status("Optimizing... (this may take several minutes)"):
        optimized_program = optimizer.compile(program, trainset=trainset)

    save_path = "growth_radar_optimized.json"
    optimized_program.save(save_path)
    console.print(f"[green]Optimized program saved to {save_path}[/green]")
    console.print("[dim]Load with: program.load('growth_radar_optimized.json')[/dim]")


def _display_result(result, expected_disorders=None, expected_flag_levels=None) -> None:
    """Rich console display of GrowthRadarResult."""
    from pipeline.program import GrowthRadarResult

    # Header
    concern_str = "[bold red]⚠️  GROWTH CONCERN DETECTED[/bold red]" if result.has_growth_concern \
                  else "[bold green]✅  No Immediate Growth Concern[/bold green]"
    console.print(Panel(
        f"{concern_str}\n[dim]{result.concern_summary}[/dim]",
        title=f"Patient: {result.patient_id}",
        border_style="blue",
    ))

    # Population reference note
    console.print(f"\n[bold]Population Reference:[/bold]\n[dim]{result.population_reference_note}[/dim]\n")

    # Disorder alerts
    if result.disorder_alerts:
        console.print("[bold underline]Disorder Evaluations:[/bold underline]")
        for alert in result.disorder_alerts:
            color = {"none": "green", "watch": "yellow", "refer": "red"}.get(alert.flag_level, "white")
            emoji = alert.display_emoji()

            # Show expected vs actual if vignette
            expected_str = ""
            if expected_flag_levels and alert.disorder in expected_flag_levels:
                expected = expected_flag_levels[alert.disorder]
                match = "✓" if expected == alert.flag_level else f"✗ (expected: {expected})"
                expected_str = f" [{match}]"

            console.print(f"\n  {emoji} [bold {color}]{alert.disorder.upper()}: {alert.flag_level.upper()}[/bold {color}]{expected_str}")
            console.print(f"  [dim]{alert.clinical_rationale}[/dim]")

            if alert.recommended_workup:
                console.print(f"  [bold]→ Recommended workup:[/bold] {', '.join(alert.recommended_workup)}")

            if alert.equity_note:
                console.print(f"  [bold cyan]⚖️  Equity note:[/bold cyan] [cyan]{alert.equity_note}[/cyan]")
    else:
        console.print("[dim]No disorders flagged for evaluation.[/dim]")

    # Bias alert
    if result.bias_alert and result.bias_alert.detected:
        console.print(Panel(
            f"[bold]⚠️  Clinical Note Bias Alert[/bold]\n\n"
            f"{result.bias_alert.message}\n\n"
            f"[bold]Patterns detected:[/bold] {', '.join(result.bias_alert.patterns)}\n\n"
            f"[bold]Suggested actions:[/bold]\n" +
            "\n".join(f"  • {a}" for a in result.bias_alert.suggested_actions),
            border_style="yellow",
        ))

    console.print()


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Build the evidence index if it doesn't exist yet
    from rag.indexer import EvidenceIndexer
    import os
    from config import CHROMA_PERSIST_DIR
    if not os.path.exists(CHROMA_PERSIST_DIR):
        console.print("[yellow]Building evidence index (first run only)...[/yellow]")
        EvidenceIndexer().build()

    parser = argparse.ArgumentParser(description="GrowthRadar — Pediatric Growth Disorder Screener")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--vignette", default="turner",
                       help="Run on a synthetic vignette: turner|celiac|hypo|ghd|normal")
    group.add_argument("--fhir-patient", metavar="PATIENT_ID",
                       help="Fetch patient from FHIR server and run pipeline")
    group.add_argument("--optimize", action="store_true",
                       help="Run DSPy optimization over all vignettes")
    args = parser.parse_args()

    if args.optimize:
        run_optimization()
    elif args.fhir_patient:
        run_on_fhir_patient(args.fhir_patient)
    else:
        run_on_vignette(args.vignette)
