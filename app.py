import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from rubricforge.cli import _to_audit_report
from rubricforge.compiler import compile_guideline_to_rubric
from rubricforge.exporter import export_audit_spreadsheet
from rubricforge.judge import evaluate_task
from rubricforge.schema import CompiledRubric, Criterion, DeterministicRule
from rubricforge.summarizer import summarize_document

load_dotenv()

st.set_page_config(
    page_title="RubricForge QA Studio",
    page_icon="⚒️",
    layout="wide",
)


def _load_rubric_from_bytes(raw_bytes: bytes) -> CompiledRubric:
    """Parse uploaded rubric JSON and normalize legacy field names (rule_id, severity)."""
    payload = json.loads(raw_bytes.decode("utf-8"))
    if isinstance(payload, list):
        payload = {"criteria": payload}
    for idx, item in enumerate(payload.get("criteria", [])):
        if "id" not in item and "rule_id" in item:
            item["id"] = item.pop("rule_id")
        item.setdefault("id", f"CRIT-{idx + 1:02d}")
        if "is_knockout" not in item and "severity" in item:
            item["is_knockout"] = str(item.pop("severity")).lower() in ("critical", "knockout")
        item.setdefault("evaluation_mode", "deterministic" if item.get("deterministic_rule") else "llm_judge")
    return CompiledRubric.model_validate(payload)


st.title("⚒️ RubricForge QA Studio")
st.caption("Compile guidelines into atomic rubrics, generate instruction-guided summaries, and run hybrid RLHF QA audits.")

with st.sidebar:
    st.header("⚙️ Engine Settings")
    model_name = st.text_input(
        "LiteLLM Model",
        value="gemini/gemini-3.5-flash-lite",
        help="Any LiteLLM model identifier (e.g., gemini/gemini-3.5-flash-lite, gpt-4o)",
    )
    api_status = (
        "✅ API Key Detected"
        if (os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY"))
        else "⚠️ No API Key in .env"
    )
    st.info(api_status)

tab_compile, tab_summarize, tab_eval = st.tabs([
    "1️⃣ Rubric Compiler",
    "2️⃣ Guided Summarizer",
    "3️⃣ Hybrid QA Evaluator",
])

# ---------------------------------------------------------------------------
# TAB 1: RUBRIC COMPILER (WITH LIVE DATA EDITOR)
# ---------------------------------------------------------------------------
with tab_compile:
    st.subheader("Compile SOP / Guideline into Atomic JSON Rubric")
    col1, col2 = st.columns([2, 1])
    with col1:
        sop_file = st.file_uploader(
            "Upload Guideline Document (.md, .txt, .pdf, .docx)",
            type=["md", "txt", "pdf", "docx"],
            key="compile_upload",
        )
    with col2:
        project_name = st.text_input("Project Name", value="RubricForge_QA_Project")

    if st.button("Compile Guideline to Rubric", type="primary", disabled=sop_file is None):
        with st.spinner("Compiling atomic criteria..."):
            suffix = Path(sop_file.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(sop_file.getvalue())
                tmp_path = Path(tmp.name)
            try:
                rubric = compile_guideline_to_rubric(tmp_path, project_name=project_name, model=model_name)
                st.session_state["compiled_rubric"] = rubric
                st.success(f"Compiled {len(rubric.criteria)} atomic rules from {sop_file.name}!")
            finally:
                tmp_path.unlink(missing_ok=True)

    if "compiled_rubric" in st.session_state:
        rubric: CompiledRubric = st.session_state["compiled_rubric"]
        st.markdown("#### Edit Rubric Criteria (Weights, Knockout Flags & Regex Patterns)")
        st.caption("Double-click any cell to modify values, or use the bottom row / row checkboxes to add or delete criteria.")

        criteria_rows = []
        for c in rubric.criteria:
            dr = c.deterministic_rule
            criteria_rows.append({
                "id": c.id,
                "category": c.category,
                "description": c.description,
                "weight": float(c.weight),
                "is_knockout": bool(c.is_knockout),
                "evaluation_mode": c.evaluation_mode,
                "rule_type": dr.rule_type if dr else "none",
                "min_words": dr.min_words if dr and dr.min_words is not None else None,
                "max_words": dr.max_words if dr and dr.max_words is not None else None,
                "pattern": dr.pattern if dr and dr.pattern is not None else "",
                "must_match": bool(dr.must_match) if dr else True,
                "judge_prompt": c.judge_prompt or c.description,
            })

        edited_df = st.data_editor(
            pd.DataFrame(criteria_rows),
            num_rows="dynamic",
            width="stretch",
            hide_index=True,
            column_config={
                "id": st.column_config.TextColumn("ID", required=True, width="small"),
                "category": st.column_config.TextColumn("Category", width="small"),
                "description": st.column_config.TextColumn("Description", required=True, width="large"),
                "weight": st.column_config.NumberColumn("Weight", min_value=0.0, max_value=10.0, step=0.5, width="small"),
                "is_knockout": st.column_config.CheckboxColumn("Knockout", width="small"),
                "evaluation_mode": st.column_config.SelectboxColumn(
                    "Mode",
                    options=["deterministic", "llm_judge"],
                    required=True,
                    width="small",
                ),
                "rule_type": st.column_config.SelectboxColumn(
                    "Rule Type",
                    options=["none", "word_count", "regex", "exact_match", "json_schema"],
                    width="small",
                ),
                "min_words": st.column_config.NumberColumn("Min Words", min_value=0, step=1, width="small"),
                "max_words": st.column_config.NumberColumn("Max Words", min_value=0, step=1, width="small"),
                "pattern": st.column_config.TextColumn("Regex / Pattern", width="medium"),
                "must_match": st.column_config.CheckboxColumn("Must Match", width="small"),
                "judge_prompt": st.column_config.TextColumn("Judge Prompt", width="medium"),
            },
            key="rubric_data_editor",
        )

        btn_col1, btn_col2 = st.columns([1, 2])
        with btn_col1:
            if st.button("✅ Apply Rubric Edits", type="secondary"):
                try:
                    updated_criteria = []
                    for idx, row in edited_df.iterrows():
                        if pd.isna(row["description"]) or not str(row["description"]).strip():
                            continue
                        mode = str(row["evaluation_mode"]).strip()
                        r_type = str(row["rule_type"]).strip() if pd.notna(row["rule_type"]) else "none"

                        det_rule = None
                        if mode == "deterministic" and r_type != "none":
                            min_w = int(row["min_words"]) if pd.notna(row["min_words"]) else None
                            max_w = int(row["max_words"]) if pd.notna(row["max_words"]) else None
                            pat = str(row["pattern"]).strip() if pd.notna(row["pattern"]) and str(row["pattern"]).strip() else None
                            det_rule = DeterministicRule(
                                rule_type=r_type,
                                min_words=min_w,
                                max_words=max_w,
                                pattern=pat,
                                must_match=bool(row["must_match"]) if pd.notna(row["must_match"]) else True,
                            )

                        crit_id = str(row["id"]).strip() if pd.notna(row["id"]) and str(row["id"]).strip() else f"CRIT-{idx + 1:02d}"
                        updated_criteria.append(
                            Criterion(
                                id=crit_id,
                                category=str(row["category"]).strip() if pd.notna(row["category"]) and str(row["category"]).strip() else "general",
                                description=str(row["description"]).strip(),
                                weight=float(row["weight"]) if pd.notna(row["weight"]) else 1.0,
                                is_knockout=bool(row["is_knockout"]) if pd.notna(row["is_knockout"]) else False,
                                evaluation_mode=mode,
                                deterministic_rule=det_rule,
                                judge_prompt=str(row["judge_prompt"]).strip() if pd.notna(row["judge_prompt"]) and str(row["judge_prompt"]).strip() else None,
                            )
                        )

                    if not updated_criteria:
                        st.error("At least one valid criterion is required.")
                    else:
                        rubric.criteria = updated_criteria
                        st.session_state["compiled_rubric"] = rubric
                        st.success(f"Saved {len(updated_criteria)} updated criteria to active session!")
                        st.rerun()
                except Exception as exc:
                    st.error(f"Validation error in edited table: {exc}")

        with btn_col2:
            rubric_json_str = st.session_state["compiled_rubric"].model_dump_json(indent=2)
            st.download_button(
                label="⬇️ Download Compiled Rubric (.json)",
                data=rubric_json_str,
                file_name=f"{project_name.lower().replace(' ', '_')}_rubric.json",
                mime="application/json",
            )

# ---------------------------------------------------------------------------
# TAB 2: GUIDED SUMMARIZER
# ---------------------------------------------------------------------------
with tab_summarize:
    st.subheader("Instruction-Guided Document Summarizer + Optional QA Gate")
    doc_file = st.file_uploader(
        "Upload Document to Summarize (.md, .txt, .pdf, .docx)",
        type=["md", "txt", "pdf", "docx"],
        key="sum_upload",
    )
    instructions = st.text_area(
        "User Preferences & Formatting Instructions",
        value="Provide a concise executive summary in 3 bullet points under 80 words. Focus on actionable requirements.",
        height=100,
    )
    verify_with_rubric = st.checkbox(
        "Verify generated summary against the active compiled rubric (from Tab 1 or uploaded below)",
        value=False,
    )
    verify_rubric_file = None
    if verify_with_rubric and "compiled_rubric" not in st.session_state:
        verify_rubric_file = st.file_uploader("Upload Verification Rubric (.json)", type=["json"], key="sum_rubric")

    if st.button("Generate Summary", type="primary", disabled=doc_file is None):
        with st.spinner("Summarizing document..."):
            suffix = Path(doc_file.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(doc_file.getvalue())
                tmp_path = Path(tmp.name)
            try:
                summary_text = summarize_document(tmp_path, instructions=instructions, model=model_name)
                st.session_state["last_summary"] = summary_text
                st.session_state["last_summary_name"] = Path(doc_file.name).stem
            finally:
                tmp_path.unlink(missing_ok=True)

        if verify_with_rubric:
            active_rubric = st.session_state.get("compiled_rubric")
            if active_rubric is None and verify_rubric_file is not None:
                active_rubric = _load_rubric_from_bytes(verify_rubric_file.getvalue())
            if active_rubric is not None:
                with st.spinner("Running QA verification on summary..."):
                    ev = evaluate_task(
                        active_rubric,
                        {"task_id": f"summary_{st.session_state['last_summary_name']}", "prompt": instructions, "response": summary_text},
                        model=model_name,
                    )
                    st.session_state["last_summary_eval"] = ev

    if "last_summary" in st.session_state:
        st.markdown("### Generated Summary")
        st.info(st.session_state["last_summary"])

        if "last_summary_eval" in st.session_state:
            ev = st.session_state["last_summary_eval"]
            badge = "✅ PASS" if ev.overall_passed else "❌ FAIL"
            st.metric("Summary QA Verification Score", f"{ev.weighted_score}%", delta=badge)

        st.download_button(
            label="⬇️ Download Summary (.md)",
            data=st.session_state["last_summary"],
            file_name=f"{st.session_state.get('last_summary_name', 'summary')}_summary.md",
            mime="text/markdown",
        )

# ---------------------------------------------------------------------------
# TAB 3: HYBRID QA EVALUATOR (SINGLE/MULTIMODAL + BATCH JSONL)
# ---------------------------------------------------------------------------
with tab_eval:
    st.subheader("Run Hybrid Deterministic + Multimodal LLM-as-a-Judge QA Audit")

    use_session_rubric = False
    if "compiled_rubric" in st.session_state:
        use_session_rubric = st.checkbox("Use rubric compiled in Tab 1", value=True)

    eval_rubric_file = None
    if not use_session_rubric:
        eval_rubric_file = st.file_uploader("Upload Compiled Rubric (.json)", type=["json"], key="eval_rubric")

    ready_rubric = use_session_rubric or (eval_rubric_file is not None)

    eval_mode = st.radio(
        "Evaluation Input Mode",
        options=["Single Task / Multimodal Playground", "Batch JSONL File Upload"],
        horizontal=True,
    )

    if eval_mode == "Single Task / Multimodal Playground":
        col_id, col_img = st.columns([1, 2])
        with col_id:
            single_task_id = st.text_input("Task ID", value="TASK-LIVE-01")
        with col_img:
            uploaded_image = st.file_uploader(
                "Optional Multimodal Image Attachment (.png, .jpg, .jpeg, .webp)",
                type=["png", "jpg", "jpeg", "webp"],
                key="eval_single_image",
            )

        if uploaded_image is not None:
            st.image(uploaded_image, caption=f"Attached Image: {uploaded_image.name}", width=320)

        single_prompt = st.text_area(
            "User Prompt",
            placeholder="Paste the prompt given to the AI model...",
            height=90,
        )
        single_response = st.text_area(
            "Candidate Model Response",
            placeholder="Paste the AI model response to audit...",
            height=150,
        )

        can_run_single = ready_rubric and bool(single_response.strip())
        if st.button("Run Single Task QA Audit", type="primary", disabled=not can_run_single):
            rubric_obj = (
                st.session_state["compiled_rubric"]
                if use_session_rubric
                else _load_rubric_from_bytes(eval_rubric_file.getvalue())
            )

            tmp_img_path = None
            try:
                if uploaded_image is not None:
                    img_suffix = Path(uploaded_image.name).suffix or ".png"
                    with tempfile.NamedTemporaryFile(delete=False, suffix=img_suffix) as tmp_img:
                        tmp_img.write(uploaded_image.getvalue())
                        tmp_img_path = Path(tmp_img.name)

                task_payload = {
                    "task_id": single_task_id.strip() or "TASK-LIVE-01",
                    "prompt": single_prompt.strip(),
                    "response": single_response.strip(),
                }
                if tmp_img_path is not None:
                    task_payload["image_path"] = str(tmp_img_path)

                with st.spinner(f"Auditing {task_payload['task_id']} against {len(rubric_obj.criteria)} criteria..."):
                    ev = evaluate_task(rubric_obj, task_payload, model=model_name)
                    audit_reports = [_to_audit_report(rubric_obj, task_payload, ev)]

                    with tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx") as tmp_xlsx:
                        xlsx_path = Path(tmp_xlsx.name)
                    try:
                        export_audit_spreadsheet(audit_reports, xlsx_path)
                        xlsx_bytes = xlsx_path.read_bytes()
                    finally:
                        xlsx_path.unlink(missing_ok=True)

                    st.session_state["audit_reports"] = audit_reports
                    st.session_state["audit_xlsx"] = xlsx_bytes
                    st.session_state["last_single_eval"] = ev
            finally:
                if tmp_img_path is not None:
                    tmp_img_path.unlink(missing_ok=True)

    else:
        tasks_file = st.file_uploader("Upload Tasks File (.jsonl)", type=["jsonl"], key="eval_tasks")
        if st.button("Run Batch QA Evaluation", type="primary", disabled=not (ready_rubric and tasks_file is not None)):
            rubric_obj = (
                st.session_state["compiled_rubric"]
                if use_session_rubric
                else _load_rubric_from_bytes(eval_rubric_file.getvalue())
            )

            raw_lines = [line.strip() for line in tasks_file.getvalue().decode("utf-8").splitlines() if line.strip()]
            tasks = [json.loads(line) for line in raw_lines]

            with st.spinner(f"Evaluating {len(tasks)} task(s) against {len(rubric_obj.criteria)} criteria..."):
                evaluations = [evaluate_task(rubric_obj, t, model=model_name) for t in tasks]
                audit_reports = [_to_audit_report(rubric_obj, t, ev) for t, ev in zip(tasks, evaluations)]

                with tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx") as tmp_xlsx:
                    xlsx_path = Path(tmp_xlsx.name)
                try:
                    export_audit_spreadsheet(audit_reports, xlsx_path)
                    xlsx_bytes = xlsx_path.read_bytes()
                finally:
                    xlsx_path.unlink(missing_ok=True)

                st.session_state["audit_reports"] = audit_reports
                st.session_state["audit_xlsx"] = xlsx_bytes
                st.session_state.pop("last_single_eval", None)

    if "last_single_eval" in st.session_state:
        single_ev = st.session_state["last_single_eval"]
        st.markdown("#### Criterion-by-Criterion Breakdown")
        breakdown_df = pd.DataFrame([
            {
                "Criterion ID": r.criterion_id,
                "Mode": r.mode_used,
                "Passed": "✅ PASS" if r.passed else "❌ FAIL",
                "Score": r.score,
                "Reasoning": r.reasoning,
            }
            for r in single_ev.results
        ])
        st.dataframe(breakdown_df, width="stretch", hide_index=True)

    if "audit_reports" in st.session_state:
        st.markdown("#### QA Audit Summary & Excel Export")
        reports = st.session_state["audit_reports"]
        summary_df = pd.DataFrame([
            {
                "Task ID": r.task_id,
                "Modality": r.modality,
                "Status": r.status,
                "Score (%)": r.final_score,
                "Knockout": "YES" if r.critical_failure else "No",
                "Root Causes": ", ".join(r.root_causes) or "None",
                "Actionable Correction": r.actionable_correction,
            }
            for r in reports
        ])
        st.dataframe(summary_df, width="stretch", hide_index=True)

        st.download_button(
            label="⬇️ Download Color-Coded QA Audit Report (.xlsx)",
            data=st.session_state["audit_xlsx"],
            file_name="rubricforge_qa_audit.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )