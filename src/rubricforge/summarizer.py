from pathlib import Path
from typing import Optional
import litellm
from litellm import completion
from rubricforge.compiler import extract_document_text

litellm.drop_params = True

SUMMARIZER_SYSTEM_PROMPT = """
You are a Principal Technical Analyst and AI Summarization Engine.
Summarize the provided document strictly following the user's formatting, length, tone, and focus instructions.
Do not invent facts outside the source document. Output ONLY the requested summary.
"""

def summarize_document(
    input_path: Path,
    instructions: str = "Provide a concise executive summary with 3 key bullet points.",
    model: str = "gemini/gemini-3.5-flash-lite",
    output_path: Optional[Path] = None,
) -> str:
    raw_text = extract_document_text(input_path)
    user_prompt = (
        f"USER INSTRUCTIONS & PREFERENCES:\n{instructions}\n\n"
        f"SOURCE DOCUMENT ({input_path.name}):\n{raw_text}"
    )
    response = completion(
        model=model,
        messages=[
            {"role": "system", "content": SUMMARIZER_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        timeout=45,
        num_retries=3,
    )
    summary = response.choices[0].message.content.strip()
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(summary + "\n", encoding="utf-8")
    return summary