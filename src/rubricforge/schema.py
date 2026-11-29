from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

class PythonCheckSpec(BaseModel):
    function: Literal[
        "check_word_count_range",
        "check_min_bullets",
        "check_regex_absent",
        "check_regex_present",
        "check_forbidden_prefixes",
        "check_markdown_table_present",
        "check_trailing_json_keys",
    ]
    params: Dict[str, Any] = Field(default_factory=dict)

class RubricCriterion(BaseModel):
    rule_id: str
    category: str
    description: str
    evaluation_type: Literal["python_deterministic", "llm_judge"]
    python_check: Optional[PythonCheckSpec] = None
    scoring_anchors: Optional[Dict[str, str]] = None
    severity: Literal["critical", "major", "minor"] = "major"
    weight: float = 1.0

class RubricMetadata(BaseModel):
    project_name: str
    version: str = "1.0.0"
    author: str = "Youngbaka"
    builder_github: str = "https://github.com/Youngbaka"
    modalities: List[str] = Field(default_factory=lambda: ["text"])
    passing_threshold: float = 0.85

class CompiledRubric(BaseModel):
    rubric_metadata: RubricMetadata
    criteria: List[RubricCriterion]

class RuleResult(BaseModel):
    rule_id: str
    passed: bool
    score: float
    max_score: float
    severity: str
    evidence: str
    root_cause_category: Optional[str] = None
    correction_suggestion: Optional[str] = None

class TaskAuditReport(BaseModel):
    task_id: str
    modality: str
    final_score: float
    status: Literal["PASS", "FAIL"]
    critical_failure: bool
    passed_criteria: List[str]
    failed_criteria: List[str]
    root_causes: List[str]
    actionable_correction: str
    detailed_results: List[RuleResult]
