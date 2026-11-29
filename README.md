# RubricForge

> **QA-Certified Document-to-Rubric Compiler, Instruction-Guided Summarizer & Hybrid AI Evaluation Engine.**

Built by **[Marclioun Zalabaka](https://github.com/Youngbaka)** | [X (@its_youngbaka)](https://x.com/its_youngbaka) | [LinkedIn](https://linkedin.com/in/marclioun)

## Core Capabilities
1. **Document-to-Rubric Compiler (`rubricforge compile`):** Converts `.pdf`, `.docx`, `.md`, and `.txt` SOPs into atomic MECE JSON rubrics.
2. **Instruction-Guided & QA-Verified Summarizer (`rubricforge summarize`):** Summarizes PDFs, Word docs, and text files strictly according to custom length, tone, and format preferences—with optional rubric self-verification.
3. **Hybrid Deterministic + Multimodal Judge (`rubricforge eval` / `run`):** Grades outputs with 0ms Python checks + Chain-of-Thought multimodal LLM grading and exports color-coded `.xlsx`/`.csv` audit reports.

## Quickstart
1. `pip install -e .`
2. `rubricforge summarize --input examples/sample_sop.md --instructions "Summarize in 3 short bullets under 60 words"`
3. `rubricforge compile --input examples/sample_sop.md --output examples/compiled_rubric.json`
4. `rubricforge eval --rubric examples/compiled_rubric.json --tasks examples/sample_tasks.jsonl --out reports/qa_audit.xlsx`

## License
MIT License (c) 2026 Marclioun Zalabaka
