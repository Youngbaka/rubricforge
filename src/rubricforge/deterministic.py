import json
import re
from typing import Tuple
from rubricforge.schema import PythonCheckSpec

def run_deterministic_check(output_text: str, check: PythonCheckSpec) -> Tuple[bool, str]:
    fn = check.function
    params = check.params

    if fn == "check_word_count_range":
        words = re.findall(r"\b\w+\b", output_text)
        count = len(words)
        min_w = params.get("min_words", 0)
        max_w = params.get("max_words", float("inf"))
        passed = min_w <= count <= max_w
        return passed, f"Word count={count} (allowed: {min_w}..{max_w})"

    if fn == "check_min_bullets":
        bullets = re.findall(r"^\s*(?:[-*•]|\d+\.)\s+", output_text, flags=re.MULTILINE)
        count = len(bullets)
        min_b = params.get("min_bullets", 1)
        passed = count >= min_b
        return passed, f"Found {count} bullet/list items (minimum required: {min_b})"

    if fn == "check_regex_absent":
        pattern = params["pattern"]
        matches = re.findall(pattern, output_text)
        passed = len(matches) == 0
        evidence = "No forbidden matches found." if passed else f"Matched forbidden terms: {matches}"
        return passed, evidence

    if fn == "check_regex_present":
        pattern = params["pattern"]
        match = re.search(pattern, output_text)
        passed = match is not None
        evidence = f"Matched required pattern: '{match.group(0)}'" if passed else f"Missing required pattern: {pattern}"
        return passed, evidence

    if fn == "check_forbidden_prefixes":
        stripped = output_text.strip()
        prefixes = params.get("prefixes", [])
        for pref in prefixes:
            if stripped.lower().startswith(pref.lower()):
                return False, f"Output started with forbidden prefix: '{pref}'"
        return True, "Output starts directly without forbidden filler prefixes."

    if fn == "check_markdown_table_present":
        has_table = bool(re.search(r"\|.+\|\s*\n\|\s*[-:]+", output_text))
        return has_table, "Valid Markdown table structure detected." if has_table else "No Markdown table found."

    if fn == "check_trailing_json_keys":
        required_keys = params.get("required_keys", [])
        json_blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", output_text, flags=re.DOTALL)
        candidate = json_blocks[-1] if json_blocks else output_text.strip()
        try:
            parsed = json.loads(candidate)
            missing = [k for k in required_keys if k not in parsed]
            if missing:
                return False, f"JSON parsed, but missing required keys: {missing}"
            return True, f"Valid JSON containing all required keys: {required_keys}"
        except Exception as exc:
            return False, f"Invalid trailing JSON block: {exc}"

    return False, f"Unsupported deterministic function: {fn}"
