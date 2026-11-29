from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class DeterministicRule(BaseModel):
    rule_type: Literal["word_count", "regex", "exact_match", "json_schema"]
    min_words: Optional[int] = None
    max_words: Optional[int] = None
    pattern: Optional[str] = None
    must_match: Optional[bool] = True


class Criterion(BaseModel):
    id: str
    category: str = "general"
    description: str
    weight: float = 1.0
    is_knockout: bool = False
    evaluation_mode: Literal["deterministic", "llm_judge"] = "llm_judge"
    deterministic_rule: Optional[DeterministicRule] = None
    judge_prompt: Optional[str] = None


class CompiledRubric(BaseModel):
    rubric_metadata: Dict[str, Any] = Field(default_factory=dict)
    criteria: List[Criterion]


class CriterionResult(BaseModel):
    criterion_id: str
    passed: bool
    score: float = 1.0
    reasoning: str = ""
    mode_used: Literal["deterministic", "llm_judge"] = "llm_judge"


class TaskEvaluation(BaseModel):
    task_id: str
    overall_passed: bool
    weighted_score: float
    knockout_triggered: bool = False
    results: List[CriterionResult]


class TaskAuditReport(BaseModel):
    task_id: str
    modality: str = "text"
    final_score: float
    status: Literal["PASS", "FAIL"]
    critical_failure: bool = False
    passed_criteria: List[str] = Field(default_factory=list)
    failed_criteria: List[str] = Field(default_factory=list)
    root_causes: List[str] = Field(default_factory=list)
    actionable_correction: str = "None"