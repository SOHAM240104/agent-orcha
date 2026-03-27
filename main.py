import os

from dotenv import load_dotenv

from agents.web_agent import WebAgent
from orchestrator.executor import run_selected_agents
from utils.schemas import OrchestratorTrace, TraceStep
from orchestrator.router import route

load_dotenv()

PDF_PATH = os.getenv("PDF_PATH", "/Users/soham/Desktop/untitled folder/critical-thinking.pdf")


def _has_hit(output: dict) -> bool:
    if not output:
        return False
    if output.get("hit") is False:
        return False
    answer = (output.get("answer") or "").strip()
    if not answer:
        return False
    sources = output.get("sources") or []
    return bool(sources) or len(answer) > 60


def run_orchestrator(query: str, pdf_path: str = PDF_PATH):
    route_decision = route(query)
    if route_decision.needs_clarification:
        trace = OrchestratorTrace(
            query=query,
            plan=[],
            steps={
                "routing": TraceStep(
                    description="Router requested clarification.",
                    data={
                        "selected_agents": [],
                        "reason": route_decision.reason,
                        "needs_clarification": True,
                        "follow_up_question": route_decision.follow_up_question,
                    },
                ),
                "agent_outputs": TraceStep(description="No agents executed yet.", data={}),
                "selection": TraceStep(
                    description="Waiting for user clarification.",
                    data={"primary_agent": None, "supporting_sources": []},
                ),
            },
            final_answer=f"Clarification needed: {route_decision.follow_up_question}",
            winner=None,
            confidence=None,
        )
        return trace.final_answer, trace

    selected_agents = route_decision.agents or ["logic"]

    agent_outputs = run_selected_agents(selected_agents, query, pdf_path)
    # No judge: final answer is taken from the first selected agent.
    primary_agent = next((a for a in selected_agents if a in agent_outputs), list(agent_outputs.keys())[0])
    primary_output = agent_outputs.get(primary_agent, {})

    # Fallback to web if primary selected agent has no useful hit.
    if not _has_hit(primary_output) and "web" not in agent_outputs:
        web_output = WebAgent().run(query)
        agent_outputs["web"] = web_output
        if _has_hit(web_output):
            primary_agent = "web"
            primary_output = web_output

    final_answer = primary_output.get("answer", "")
    supporting_sources = primary_output.get("sources", [])

    trace = OrchestratorTrace(
        query=query,
        plan=selected_agents,
        steps={
            "routing": TraceStep(
                description="LLM router selected agents",
                data={"selected_agents": selected_agents, "reason": route_decision.reason},
            ),
            "agent_outputs": TraceStep(description="Executed selected agents.", data=agent_outputs),
            "selection": TraceStep(
                description="Final answer taken from first selected agent (no judge).",
                data={"primary_agent": primary_agent, "supporting_sources": supporting_sources},
            ),
        },
        final_answer=final_answer,
        winner=primary_agent,
        confidence=None,
    )
    return trace.final_answer, trace


if __name__ == "__main__":
    q = input("Query: ")
    ans, tr = run_orchestrator(q)
    print("\nFinal Answer:\n", ans)
    print("\nTrace:\n", tr.model_dump_json(indent=2))

