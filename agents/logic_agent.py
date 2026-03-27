import os
from typing import Dict

from openai import OpenAI

from utils.json_utils import parse_json_or_fallback
from utils.vector_store import LocalVectorStore


LOGIC_PDF_PATH = os.getenv(
    "LOGIC_PDF_PATH",
    "/Users/soham/Desktop/untitled folder/019befa714025cc196c8fde20fa8baf7-1-75.pdf",
)


class LogicAgent:
    def __init__(self, pdf_path: str = LOGIC_PDF_PATH):
        self.client = OpenAI()
        self.store = LocalVectorStore(pdf_path=pdf_path)

    def run(self, query: str, *_args, **_kwargs) -> Dict:
        chunks = self.store.search(query, k=12)
        context_lines = [
            f"[{c['source_id']} | {c['type']} | {c['source_path']}]\n{c['content']}" for c in chunks
        ]

        prompt = (
            "You are a Xiaomi-support RAG agent.\n"
            "Use ONLY the context to answer. If the context does not contain the answer, say so plainly.\n"
            "You must cite evidence using source_id values.\n"
            "Return strict JSON with keys: answer (string), key_points (list of strings), "
            "sources (list of {source_id,type,source_path}).\n\n"
            f"Query: {query}\n\nContext:\n" + "\n\n---\n\n".join(context_lines)
        )

        resp = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )

        text = resp.choices[0].message.content or "{}"
        data = parse_json_or_fallback(text, {"answer": text, "key_points": [], "sources": []})

        if not data.get("sources"):
            data["sources"] = [
                {"source_id": c["source_id"], "type": c["type"], "source_path": c["source_path"]}
                for c in chunks
            ]

        data["source_summary"] = {
            "text": sum(1 for c in chunks if c["type"] == "text"),
            "table": sum(1 for c in chunks if c["type"] == "table"),
            "image": sum(1 for c in chunks if c["type"] == "image"),
        }
        data["retrieved_chunks"] = chunks
        return data