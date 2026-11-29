from pathlib import Path
from typing import List
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from rubricforge.schema import TaskAuditReport

def export_audit_spreadsheet(reports: List[TaskAuditReport], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in reports:
        rows.append({
            "Task_ID": r.task_id,
            "Modality": r.modality,
            "Final_Score (%)": r.final_score,
            "Status": r.status,
            "Critical_Gate_Tripped": "YES" if r.critical_failure else "NO",
            "What_Was_Done_Correctly": "\n".join(r.passed_criteria) or "None",
            "Where_Agent_Failed": "\n".join(r.failed_criteria) or "None",
            "Root_Cause_Category": ", ".join(r.root_causes) or "None",
            "Actionable_Correction": r.actionable_correction,
        })
    df = pd.DataFrame(rows)
    if output_path.suffix.lower() == ".csv":
        df.to_csv(output_path, index=False)
        return
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="QA_Audit_Report")
        ws = writer.sheets["QA_Audit_Report"]
        header_fill = PatternFill(start_color="1F2937", end_color="1F2937", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True)
        pass_fill = PatternFill(start_color="D1FAE5", end_color="D1FAE5", fill_type="solid")
        fail_fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
        for row_idx in range(2, len(df) + 2):
            status_cell = ws.cell(row=row_idx, column=4)
            status_cell.fill = pass_fill if status_cell.value == "PASS" else fail_fill
            status_cell.font = Font(bold=True)
            for col_idx in range(1, len(df.columns) + 1):
                ws.cell(row=row_idx, column=col_idx).alignment = Alignment(wrap_text=True, vertical="top")
        col_widths = {"A": 16, "B": 18, "C": 16, "D": 12, "E": 20, "F": 42, "G": 42, "H": 24, "I": 48}
        for col_letter, width in col_widths.items():
            ws.column_dimensions[col_letter].width = width
