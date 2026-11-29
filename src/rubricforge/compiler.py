import json
from pathlib import Path
import litellm
from litellm import completion
from rubricforge.schema import CompiledRubric

litellm.drop_params = True

COMPILER_SYSTEM_PROMPT = """
You are an RLHF Rubric Engineer. Convert the guideline into an atomic JSON rubric with this EXACT structure:
{
  "rubric_metadata": {
    "project_name": "string",
    "version": "1.0",
    "author": "Marclioun Zalabaka",
    "builder_github": "https://github.com/Youngbaka"
  },
  "criteria": [
    {
      "id": "CRIT-01",
      "category": "formatting",
      "description": "Clear atomic requirement",
      "weight": 1.0,
      "is_knockout": false,
      "evaluation_mode": "deterministic",
      "deterministic_rule": {
        "rule_type": "word_count",
        "min_words": 50,
        "max_words": 120,
        "pattern": null,
        "must_match": true
      },
      "judge_prompt": "How to grade this criterion"
    }
  ]
}
Rules:
- Top-level key MUST be "criteria" (a non-empty list of objects).
- For deterministic rules, rule_type must be one of: "word_count", "regex", "exact_match", "json_schema".
- Set "deterministic_rule" to null when "evaluation_mode" is "llm_judge".
- Output ONLY valid JSON.
"""

def extract_document_text(input_path: Path) -> str:
    suffix = input_path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(input_path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix == ".docx":
        import docx
        doc = docx.Document(str(input_path))
        return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
    return input_path.read_text(encoding="utf-8")

def compile_guideline_to_rubric(
    input_path: Path,
    project_name: str = "RubricForge_Project",
    model: str = "gemini/gemini-3.5-flash-lite",
) -> CompiledRubric:
    raw_text = extract_document_text(input_path)
    response = completion(
        model=model,
        messages=[
            {"role": "system", "content": COMPILER_SYSTEM_PROMPT},
            {"role": "user", "content": f"Project: {project_name}\n\nGuideline:\n{raw_text}"},
        ],
        response_format={"type": "json_object"},
        timeout=45,
        num_retries=3,
    )
    content = response.choices[0].message.content.strip()
    if content.startswith("```"):
        content = content.strip("`").removeprefix("json").strip()
    payload = json.loads(content)

    if isinstance(payload, list):
        payload = {"criteria": payload}
    elif "criteria" not in payload:
        for alt_key in ("rules", "rubric", "checks", "items"):
            if isinstance(payload.get(alt_key), list):
                payload["criteria"] = payload.pop(alt_key)
                break

    payload.setdefault("rubric_metadata", {})
    payload["rubric_metadata"]["project_name"] = project_name
    payload["rubric_metadata"]["author"] = "Marclioun Zalabaka"
    payload["rubric_metadata"]["builder_github"] = "[https://github.com/Youngbaka](https://github.com/Youngbaka)"
    return CompiledRubric.model_validate(payload)