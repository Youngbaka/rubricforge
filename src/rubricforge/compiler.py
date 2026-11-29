import json
from pathlib import Path
import docx
from litellm import completion
from pypdf import PdfReader
from rubricforge.schema import CompiledRubric

COMPILER_SYSTEM_PROMPT = """
You are a Principal AI QA Architect. Convert unstructured project guidelines into an atomic, MECE (Mutually Exclusive, Collectively Exhaustive) JSON rubric.

RULES:
1. Split compound sentences into separate single-constraint rules (R001, R002...).
2. Assign evaluation_type:
   - Use python_deterministic whenever possible using ONLY these supported functions:
     * check_word_count_range (params: min_words, max_words)
     * check_min_bullets (params: min_bullets)
     * check_regex_absent (params: pattern)
     * check_regex_present (params: pattern)
     * check_forbidden_prefixes (params: prefixes)
     * check_markdown_table_present (params: {})
     * check_trailing_json_keys (params: required_keys)
   - Use llm_judge for semantic reasoning, tone nuance, prompt adherence, or image/media comparison. Provide explicit scoring_anchors for '1' and '0'.
3. Set severity to critical for hard compliance/schema/safety gates, major for core task requirements, and minor for stylistic preferences.
4. Never invent rules not present in the source document.
5. Output ONLY valid JSON matching the CompiledRubric schema.
"""

def extract_document_text(file_path: Path) -> str:
    suffix = file_path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return file_path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix == ".docx":
        doc = docx.Document(str(file_path))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    raise ValueError(f"Unsupported guideline format: {suffix}. Use .md, .txt, .pdf, or .docx.")

def compile_guideline_to_rubric(input_path: Path, project_name: str, model: str = "gpt-4o") -> CompiledRubric:
    raw_text = extract_document_text(input_path)
    user_prompt = f"Project Name: {project_name}\n\nSOURCE GUIDELINE DOCUMENT:\n{raw_text}"
    response = completion(
        model=model,
        messages=[
            {"role": "system", "content": COMPILER_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.0,
    )
    payload = json.loads(response.choices[0].message.content)
    payload.setdefault("rubric_metadata", {})
    payload["rubric_metadata"]["project_name"] = project_name
    payload["rubric_metadata"]["author"] = "Youngbaka"
    payload["rubric_metadata"]["builder_github"] = "https://github.com/Youngbaka"
    return CompiledRubric.model_validate(payload)
