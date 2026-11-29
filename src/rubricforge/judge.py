import base64
import json
from pathlib import Path
from typing import Any, Dict, List
from litellm import completion
from rubricforge.deterministic import run_deterministic_check
from rubricforge.schema import CompiledRubric, RubricCriterion, RuleResult, TaskAuditReport

JUDGE_SYSTEM_PROMPT = """
You are a QA-Certified AI Evaluator. Grade the candidate AI output (and optional media) strictly against ONE atomic rubric criterion.

CRITICAL PROTOCOL:
1. Extract verbatim quotes or visual observations FIRST in evidence.
2. Decide passed (true/false) strictly using the criterion's scoring anchors.
3. If passed is false, classify root_cause_category as one of:
   [Instruction_Drift, Format_Violation, Hallucination, Safety_Compliance, Media_Mismatch]
   and provide a concrete, actionable rewrite instruction in correction_suggestion.
4. Output ONLY valid JSON with keys: evidence, passed, root_cause_category, correction_suggestion.
"""

def _encode_image_to_data_url(image_path: str) -> str:
    path = Path(image_path)
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:{mime};base64,{b64}"

def _evaluate_llm_criterion(criterion: RubricCriterion, task: Dict[str, Any], model: str) -> RuleResult:
    content_blocks: List[Dict[str, Any]] = [{
        "type": "text",
        "text": (
            f"CRITERION ({criterion.rule_id}): {criterion.description}\n"
            f"SCORING ANCHORS: {json.dumps(criterion.scoring_anchors or {})}\n\n"
            f"USER PROMPT:\n{task.get('prompt', 'N/A')}\n\n"
            f"CANDIDATE AGENT OUTPUT:\n{task.get('output', '')}"
        ),
    }]
    if task.get("reference_image"):
        content_blocks.append({"type": "text", "text": "REFERENCE IMAGE:"})
        content_blocks.append({"type": "image_url", "image_url": {"url": _encode_image_to_data_url(task["reference_image"])}})
    if task.get("generated_image"):
        content_blocks.append({"type": "text", "text": "GENERATED CANDIDATE IMAGE:"})
        content_blocks.append({"type": "image_url", "image_url": {"url": _encode_image_to_data_url(task["generated_image"])}})
    response = completion(
        model=model,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": content_blocks},
        ],
        response_format={"type": "json_object"},
        temperature=0.0,
    )
    verdict = json.loads(response.choices[0].message.content)
    passed = bool(verdict.get("passed", False))
    return RuleResult(
        rule_id=criterion.rule_id,
        passed=passed,
        score=criterion.weight if passed else 0.0,
        max_score=criterion.weight,
        severity=criterion.severity,
        evidence=verdict.get("evidence", ""),
        root_cause_category=None if passed else verdict.get("root_cause_category", "Instruction_Drift"),
        correction_suggestion=None if passed else verdict.get("correction_suggestion", ""),
    )

def evaluate_task(task: Dict[str, Any], rubric: CompiledRubric, model: str = "gpt-4o") -> TaskAuditReport:
    results: List[RuleResult] = []
    for criterion in rubric.criteria:
        if criterion.evaluation_type == "python_deterministic" and criterion.python_check:
            passed, evidence = run_deterministic_check(task.get("output", ""), criterion.python_check)
            results.append(RuleResult(
                rule_id=criterion.rule_id,
                passed=passed,
                score=criterion.weight if passed else 0.0,
                max_score=criterion.weight,
                severity=criterion.severity,
                evidence=evidence,
                root_cause_category=None if passed else "Format_Violation",
                correction_suggestion=None if passed else f"Fix {criterion.rule_id}: {criterion.description} ({evidence})",
            ))
        else:
            results.append(_evaluate_llm_criterion(criterion, task, model))
    total_weight = sum(r.max_score for r in results) or 1.0
    earned_weight = sum(r.score for r in results)
    final_score = round((earned_weight / total_weight) * 100, 2)
    critical_failure = any((not r.passed and r.severity == "critical") for r in results)
    passed_overall = (final_score / 100.0 >= rubric.rubric_metadata.passing_threshold) and not critical_failure
    passed_list = [f"{r.rule_id}: {r.evidence}" for r in results if r.passed]
    failed_list = [f"{r.rule_id} [{r.severity.upper()}]: {r.evidence}" for r in results if not r.passed]
    root_causes = sorted({r.root_cause_category for r in results if r.root_cause_category})
    corrections = [f"[{r.rule_id}] {r.correction_suggestion}" for r in results if r.correction_suggestion]
    return TaskAuditReport(
        task_id=str(task.get("task_id", "unknown")),
        modality=task.get("modality", "text"),
        final_score=final_score,
        status="PASS" if passed_overall else "FAIL",
        critical_failure=critical_failure,
        passed_criteria=passed_list,
        failed_criteria=failed_list,
        root_causes=root_causes,
        actionable_correction=" | ".join(corrections) if corrections else "None - all constraints satisfied.",
        detailed_results=results,
    )
