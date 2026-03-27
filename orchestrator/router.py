from typing import List

from pydantic import BaseModel


class RouteDecision(BaseModel):
    agents: List[str]
    reason: str
    needs_clarification: bool = False
    follow_up_question: str = ""


def route(query: str) -> RouteDecision:
    q = query.lower()
    if any(k in q for k in ["xiaomi", "redmi", "miui", "hyperos", "mi account", "xiaomi share"]):
        return RouteDecision(agents=["logic"], reason="Topic matches Xiaomi support domain -> logic agent.")
    if "cyces" in q:
        return RouteDecision(agents=["crawl"], reason="Topic mentions CYCES -> crawl agent.")
    if "critical thinking" in q:
        return RouteDecision(agents=["rag"], reason="Topic matches critical thinking PDF -> rag agent.")
    return RouteDecision(agents=["web"], reason="Default to web for other topics.")

