from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class TraceStep(BaseModel):
    description: str
    data: Dict[str, Any] = Field(default_factory=dict)


class OrchestratorTrace(BaseModel):
    query: str
    plan: List[str]
    steps: Dict[str, TraceStep]
    final_answer: str
    winner: Optional[str] = None
    confidence: Optional[float] = None

