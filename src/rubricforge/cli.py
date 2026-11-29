import json
from pathlib import Path
from typing import Optional
import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rubricforge import __author__, __github__, __version__
from rubricforge.compiler import compile_guideline_to_rubric
from rubricforge.exporter import export_audit_spreadsheet
from rubricforge.judge import evaluate_task
from rubricforge.schema import CompiledRubric
from rubricforge.summarizer import summarize_document

load_dotenv()
app = typer.Typer(name="rubricforge", help=f"RubricForge v{__version__} - QA Rubric Compiler, Summarizer & Hybrid Evaluator by {__author__} ({__github__})")
console = Console()

@app.command("compile")
def compile_cmd(
    input_file: Path = typer.Option(..., "--input", "-i", help="Guideline file (.md, .txt, .pdf, .docx)"),
    output_file: Path = typer.Option(..., "--output", "-o", help="Destination JSON rubric path"),
    project: str = typer.Option("Project_QA", "--project", "-p", help="Project name metadata"),
    model: str = typer.Option("gpt-4o", "--model", "-m", help="LiteLLM model identifier"),
):
    console.print(f"[bold cyan]Compiling guideline:[/bold cyan] {input_file}")
    rubric = compile_guideline_to_rubric(input_file, project_name=project, model=model)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(rubric.model_dump_json(indent=2), encoding="utf-8")
    console.print(f"[bold green]Saved {len(rubric.criteria)} atomic rules to:[/bold green] {output_file}")

@app.command("summarize")
def summarize_cmd(
    input_file: Path = typer.Option(..., "--input", "-i", help="Document to summarize (.pdf, .docx, .md, .txt)"),
    instructions: str = typer.Option("Provide an executive summary with 3 bullet points under 120 words.", "--instructions", "--prefs", help="Custom summary format, tone, or length preferences"),
    output_file: Optional[Path] = typer.Option(None, "--output", "-o", help="Optional path to save summary (.md or .txt)"),
    rubric_file: Optional[Path] = typer.Option(None, "--verify-rubric", "-r", help="Optional compiled JSON rubric to QA-verify the summary"),
    model: str = typer.Option("gpt-4o", "--model", "-m", help="LiteLLM model identifier"),
):
    console.print(f"[bold cyan]Summarizing document:[/bold cyan] {input_file}")
    summary = summarize_document(input_file, instructions=instructions, model=model, output_path=output_file)
    console.print(Panel(summary, title=f"RubricForge Summary ({input_file.name})", border_style="green"))
    if output_file:
        console.print(f"[bold green]Summary saved to:[/bold green] {output_file}")
    if rubric_file:
        rubric = CompiledRubric.model_validate_json(rubric_file.read_text(encoding="utf-8"))
        report = evaluate_task({"task_id": input_file.stem, "modality": "text", "prompt": instructions, "output": summary}, rubric, model=model)
        status_color = "green" if report.status == "PASS" else "red"
        console.print(f"[bold {status_color}]QA Verification: {report.status} ({report.final_score}%)[/bold {status_color}]")

@app.command("eval")
def eval_cmd(
    rubric_file: Path = typer.Option(..., "--rubric", "-r", help="Compiled JSON rubric path"),
    tasks_file: Path = typer.Option(..., "--tasks", "-t", help="JSONL dataset of tasks to evaluate"),
    out_file: Path = typer.Option(Path("reports/qa_audit.xlsx"), "--out", "-o", help="Output .xlsx or .csv report"),
    model: str = typer.Option("gpt-4o", "--model", "-m", help="LiteLLM multimodal judge model"),
):
    rubric = CompiledRubric.model_validate_json(rubric_file.read_text(encoding="utf-8"))
    tasks = [json.loads(line) for line in tasks_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    reports = [evaluate_task(task, rubric, model=model) for task in tasks]
    export_audit_spreadsheet(reports, out_file)
    summary = Table(title=f"RubricForge QA Audit Summary (Built by {__author__})")
    summary.add_column("Task ID", style="cyan")
    summary.add_column("Score", justify="right")
    summary.add_column("Status")
    summary.add_column("Root Causes", style="yellow")
    for r in reports:
        status_fmt = "[bold green]PASS[/bold green]" if r.status == "PASS" else "[bold red]FAIL[/bold red]"
        summary.add_row(r.task_id, f"{r.final_score}%", status_fmt, ", ".join(r.root_causes) or "-")
    console.print(summary)
    console.print(f"[bold green]Audit spreadsheet exported to:[/bold green] {out_file}")

@app.command("run")
def run_cmd(
    guideline: Path = typer.Option(..., "--guideline", "-g", help="Raw SOP/guideline file"),
    tasks: Path = typer.Option(..., "--tasks", "-t", help="JSONL file of candidate tasks"),
    out: Path = typer.Option(Path("reports/qa_audit.xlsx"), "--out", "-o", help="Output spreadsheet path"),
    project: str = typer.Option("Project_QA", "--project", "-p", help="Project name"),
    model: str = typer.Option("gpt-4o", "--model", "-m", help="LiteLLM model"),
):
    rubric_path = Path(".rubricforge_cache") / f"{project.lower()}_rubric.json"
    compile_cmd(input_file=guideline, output_file=rubric_path, project=project, model=model)
    eval_cmd(rubric_file=rubric_path, tasks_file=tasks, out_file=out, model=model)

if __name__ == "__main__":
    app()
