from typing import Dict, List

from agents.crawl_agent import CrawlAgent
from agents.logic_agent import LogicAgent
from agents.rag_agent import RAGAgent
from agents.web_agent import WebAgent


def run_selected_agents(selected_agents: List[str], query: str, pdf_path: str) -> Dict:
    """
    Execute only the selected agents to reduce cost.
    """
    outputs: Dict = {}

    rag_out = None
    web_out = None

    if "rag" in selected_agents:
        rag_out = RAGAgent(pdf_path).run(query)
        outputs["rag"] = rag_out
    if "web" in selected_agents:
        web_out = WebAgent().run(query)
        outputs["web"] = web_out
    if "crawl" in selected_agents:
        outputs["crawl"] = CrawlAgent().run(query)
    if "logic" in selected_agents:
        outputs["logic"] = LogicAgent().run(
            query,
            rag_answer=(rag_out or {}).get("answer", ""),
            web_answer=(web_out or {}).get("answer", ""),
            web_sources=(web_out or {}).get("sources", []),
        )

    return outputs

