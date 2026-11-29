import json
import os
from pathlib import Path
from typing import Optional

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from rubricforge.compiler import compile_guideline_to_rubric
from rubricforge.exporter import export_audit_spreadsheet
from rubricforge.judge import evaluate_task
from rubricforge.schema import CompiledRubric, TaskAuditReport, TaskEvaluation
from rubricforge.summarizer import summarize_document

load_dotenv()

app = typer.Typer(
    name="rubricforge",
    help="Compile guidelines into atomic rubrics, generate instruction-guided summaries, and run hybrid RLHF QA audits.",
    add_completion=False,
)
console = Console()


def _to_audit_report(rubric: CompiledRubric, task: dict, ev: TaskEvaluation) -> TaskAuditReport:
    crit_map = {c.id: c for c in rubric.criteria}
    passed_list = []
    failed_list = []
    root_causes = []
    corrections = []

    for res in ev.results:
        crit = crit_map.get(res.criterion_id)
        label = f"[{res.criterion_id}] {crit.description if crit else res.criterion_id}"
        if res.passed:
            passed_list.append(label)
        else:
            failed_list.append(f"{label} — {res.reasoning}")
            if crit and crit.category not in root_causes:
                root_causes.append(crit.category)
            corrections.append(f"Fix {res.criterion_id}: {res.reasoning}")

    return TaskAuditReport(
        task_id=ev.task_id,
        modality="multimodal" if task.get("image_path") else "text",
        final_score=ev.weighted_score,
        status="PASS" if ev.overall_passed else "FAIL",
        critical_failure=ev.knockout_triggered,
        passed_criteria=passed_list,
        failed_criteria=failed_list,
        root_causes=root_causes,
        actionable_correction="\n".join(corrections) if corrections else "All criteria met.",
    )


@app.command("compile")
def compile_cmd(
    input_file: Path = typer.Option(..., "--input", "-i", exists=True, help="Path to SOP/guideline (.md, .txt, .pdf, .docx)"),
    output_file: Path = typer.Option(Path("rubric.json"), "--output", "-o", help="Output path for compiled JSON rubric"),
    project: str = typer.Option("RubricForge_Project", "--project", "-p", help="Project name metadata"),
    model: str = typer.Option("gemini/gemini-3.5-flash-lite", "--model", "-m", help="LiteLLM model identifier"),
):
    console.print(f"[bold cyan]Compiling guideline:[/bold cyan] {input_file}")
    rubric = compile_guideline_to_rubric(input_file, project_name=project, model=model)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(rubric.model_dump_json(indent=2), encoding="utf-8")
    console.print(f"[bold green]Saved {len(rubric.criteria)} atomic rules to:[/bold green] {output_file}")


@app.command("summarize")
def summarize_cmd(
    input_file: Path = typer.Option(..., "--input", "-i", exists=True, help="Document to summarize (.md, .txt, .pdf, .docx)"),
    instructions: str = typer.Option(
        "Provide a concise executive summary with 3 key bullet points.",
        "--instructions",
        "--inst",
        help="Custom summarization rules (length, tone, format, focus)",
    ),
    output_file: Optional[Path] = typer.Option(None, "--output", "-o", help="Optional path to save summary text/markdown"),
    verify_rubric: Optional[Path] = typer.Option(None, "--verify-rubric", exists=True, help="Optional rubric JSON to verify summary quality"),
    model: str = typer.Option("gemini/gemini-3.5-flash-lite", "--model", "-m", help="LiteLLM model identifier"),
):
    console.print(f"[bold cyan]Summarizing document:[/bold cyan] {input_file}")
    summary = summarize_document(input_file, instructions=instructions, model=model, output_path=output_file)
    console.print(Panel(summary, title=f"RubricForge Summary ({input_file.name})", border_style="green"))
    if output_file:
        console.print(f"[bold green]Summary saved to:[/bold green] {output_file}")

    if verify_rubric:
        rubric = CompiledRubric.model_validate_json(verify_rubric.read_text(encoding="utf-8"))
        eval_res = evaluate_task(
            rubric,
            {"task_id": f"summary_{input_file.stem}", "prompt": instructions, "response": summary},
            model=model,
        )
        status = "[bold green]PASS[/bold green]" if eval_res.overall_passed else "[bold red]FAIL[/bold red]"
        console.print(f"Summary QA Verification: {status} (Score: {eval_res.weighted_score}%)")


@app.command("eval")
def eval_cmd(
    rubric_file: Path = typer.Option(..., "--rubric", "-r", exists=True, help="Path to compiled rubric JSON"),
    tasks_file: Path = typer.Option(..., "--tasks", "-t", exists=True, help="Path to JSONL tasks file"),
    out_file: Path = typer.Option(Path("reports/qa_audit.xlsx"), "--out", "-o", help="Output Excel/CSV report (.xlsx or .csv)"),
    model: str = typer.Option("gemini/gemini-3.5-flash-lite", "--model", "-m", help="LiteLLM model identifier for LLM judge rules"),
):
    rubric = CompiledRubric.model_validate_json(rubric_file.read_text(encoding="utf-8"))
    lines = [line.strip() for line in tasks_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    tasks = [json.loads(line) for line in lines]

    console.print(f"[bold cyan]Evaluating {len(tasks)} task(s) against {len(rubric.criteria)} criteria...[/bold cyan]")
    evaluations = [evaluate_task(rubric, task, model=model) for task in tasks]

    table = Table(title="RubricForge QA Summary")
    table.add_column("Task ID", style="cyan")
    table.add_column("Status", style="bold")
    table.add_column("Score", justify="right")
    table.add_column("Knockout", justify="center")

    for ev in evaluations:
        status_str = "[green]PASS[/green]" if ev.overall_passed else "[red]FAIL[/red]"
        ko_str = "[red]YES[/red]" if ev.knockout_triggered else "No"
        table.add_row(ev.task_id, status_str, f"{ev.weighted_score}%", ko_str)

    console.print(table)
    audit_reports = [_to_audit_report(rubric, task, ev) for task, ev in zip(tasks, evaluations)]
    export_audit_spreadsheet(audit_reports, out_file)
    console.print(f"[bold green]QA audit report saved to:[/bold green] {out_file}")


if __name__ == "__main__":
    app()