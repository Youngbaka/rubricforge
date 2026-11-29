import base64
import json
import mimetypes
from pathlib import Path
from typing import Any, Dict, List, Optional
import litellm
from litellm import completion
from rubricforge.deterministic import run_deterministic_rule
from rubricforge.schema import CompiledRubric, Criterion, CriterionResult, TaskEvaluation

litellm.drop_params = True

JUDGE_SYSTEM_PROMPT = """
You are an expert RLHF Quality Assurance Auditor.
Evaluate the candidate response strictly against the provided atomic rubric criterion.
Respond ONLY with valid JSON in this exact format:
{
  "passed": true,
  "score": 1.0,
  "reasoning": "Concise step-by-step justification citing specific evidence from the response."
}
"""

def _encode_image_to_data_url(image_path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(str(image_path))
    mime_type = mime_type or "image/png"
    encoded = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"

def _grade_with_llm(
    criterion: Criterion,
    prompt: str,
    response_text: str,
    model: str,
    image_path: Optional[Path] = None,
) -> CriterionResult:
    eval_text = (
        f"TASK PROMPT:\n{prompt}\n\n"
        f"CANDIDATE RESPONSE:\n{response_text}\n\n"
        f"CRITERION ({criterion.id} - {criterion.category}): {criterion.description}\n"
        f"GRADING INSTRUCTIONS: {criterion.judge_prompt or criterion.description}"
    )
    user_content: Any = eval_text
    if image_path and image_path.exists():
        user_content = [
            {"type": "text", "text": eval_text},
            {"type": "image_url", "image_url": {"url": _encode_image_to_data_url(image_path)}},
        ]

    res = completion(
        model=model,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        response_format={"type": "json_object"},
        timeout=45,
        num_retries=3,
    )
    raw = res.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.strip("`").removeprefix("json").strip()
    parsed = json.loads(raw)

    passed = bool(parsed.get("passed", False))
    score = float(parsed.get("score", 1.0 if passed else 0.0))
    reasoning = str(parsed.get("reasoning", "No reasoning provided."))
    return CriterionResult(
        criterion_id=criterion.id,
        passed=passed,
        score=score,
        reasoning=reasoning,
        mode_used="llm_judge",
    )

def evaluate_task(
    rubric: CompiledRubric,
    task_record: Dict[str, Any],
    model: str = "gemini/gemini-3.5-flash-lite",
) -> TaskEvaluation:
    task_id = str(task_record.get("task_id", "unknown_task"))
    prompt = str(task_record.get("prompt", ""))
    response_text = str(task_record.get("response", ""))
    image_raw = task_record.get("image_path")
    image_path = Path(image_raw) if image_raw else None

    results: List[CriterionResult] = []
    earned_weight = 0.0
    total_weight = sum(c.weight for c in rubric.criteria) or 1.0
    knockout_triggered = False

    for criterion in rubric.criteria:
        if criterion.evaluation_mode == "deterministic" and criterion.deterministic_rule:
            res = run_deterministic_rule(criterion, response_text)
        else:
            res = _grade_with_llm(criterion, prompt, response_text, model=model, image_path=image_path)

        results.append(res)
        if res.passed:
            earned_weight += criterion.weight * res.score
        elif criterion.is_knockout:
            knockout_triggered = True

    weighted_score = 0.0 if knockout_triggered else round((earned_weight / total_weight) * 100, 2)
    overall_passed = (not knockout_triggered) and (weighted_score >= 80.0)

    return TaskEvaluation(
        task_id=task_id,
        overall_passed=overall_passed,
        weighted_score=weighted_score,
        knockout_triggered=knockout_triggered,
        results=results,
    )