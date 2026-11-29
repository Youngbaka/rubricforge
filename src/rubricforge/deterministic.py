import json
import re
from rubricforge.schema import Criterion, CriterionResult


def run_deterministic_rule(criterion: Criterion, response_text: str) -> CriterionResult:
    rule = criterion.deterministic_rule
    if rule is None:
        return CriterionResult(
            criterion_id=criterion.id,
            passed=True,
            score=1.0,
            reasoning="No deterministic rule configured; defaulted to pass.",
            mode_used="deterministic",
        )

    rule_type = rule.rule_type

    if rule_type == "word_count":
        words = len(response_text.split())
        min_ok = rule.min_words is None or words >= rule.min_words
        max_ok = rule.max_words is None or words <= rule.max_words
        passed = min_ok and max_ok
        return CriterionResult(
            criterion_id=criterion.id,
            passed=passed,
            score=1.0 if passed else 0.0,
            reasoning=f"Word count is {words} (allowed: min={rule.min_words}, max={rule.max_words}).",
            mode_used="deterministic",
        )

    if rule_type == "regex":
        pattern = rule.pattern or ""
        matched = bool(re.search(pattern, response_text, flags=re.IGNORECASE | re.MULTILINE))
        must_match = True if rule.must_match is None else rule.must_match
        passed = matched if must_match else (not matched)
        return CriterionResult(
            criterion_id=criterion.id,
            passed=passed,
            score=1.0 if passed else 0.0,
            reasoning=f"Regex pattern '{pattern}' matched={matched} (expected must_match={must_match}).",
            mode_used="deterministic",
        )

    if rule_type == "exact_match":
        target = (rule.pattern or "").strip()
        matched = response_text.strip() == target
        must_match = True if rule.must_match is None else rule.must_match
        passed = matched if must_match else (not matched)
        return CriterionResult(
            criterion_id=criterion.id,
            passed=passed,
            score=1.0 if passed else 0.0,
            reasoning=f"Exact match={matched} against '{target}'.",
            mode_used="deterministic",
        )

    if rule_type == "json_schema":
        try:
            json.loads(response_text)
            passed = True
            reason = "Response is valid JSON."
        except Exception as exc:
            passed = False
            reason = f"Invalid JSON response: {exc}"
        return CriterionResult(
            criterion_id=criterion.id,
            passed=passed,
            score=1.0 if passed else 0.0,
            reasoning=reason,
            mode_used="deterministic",
        )

    return CriterionResult(
        criterion_id=criterion.id,
        passed=False,
        score=0.0,
        reasoning=f"Unsupported deterministic rule_type: {rule_type}",
        mode_used="deterministic",
    )