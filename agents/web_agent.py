import json
from typing import Dict

from openai import OpenAI

from utils.duckduckgo import search_duckduckgo
from utils.json_utils import parse_json_or_fallback


class WebAgent:
    def __init__(self):
        self.client = OpenAI()

    def run(self, query: str) -> Dict:
        q = query.lower()
        results = search_duckduckgo(query, max_results=10 if ("latest" in q or "version" in q) else 6)
        if not results:
            # Simple fallback query expansion when direct query has sparse results.
            results = search_duckduckgo(f"{query} official release notes", max_results=8)

        # Light ranking for version/latest requests.
        if "latest" in q or "version" in q:
            def _score(row: Dict) -> int:
                u = (row.get("href") or "").lower()
                t = (row.get("title") or "").lower()
                b = (row.get("body") or "").lower()
                s = 0
                if "release" in u or "release" in t or "release" in b:
                    s += 2
                if "pypi.org" in u:
                    s += 3
                if "github.com" in u and "releases" in u:
                    s += 3
                return s
            results = sorted(results, key=_score, reverse=True)[:6]
        prompt = (
            "Based only on the provided web snippets, answer the query.\n"
            "Do not mention model training cutoff. If snippets include dates/examples, use them explicitly.\n"
            "Return strict JSON with keys: answer (string), examples (list of short strings), sources (list of URLs).\n\n"
            f"Query: {query}\n\nSnippets:\n{json.dumps(results, ensure_ascii=False)}"
        )
        resp = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        text = resp.choices[0].message.content or "{}"
        data = parse_json_or_fallback(
            text,
            {"answer": text, "examples": [], "sources": [r.get("href", "") for r in results if r.get("href")]},
        )
        if not data.get("sources"):
            data["sources"] = [r.get("href", "") for r in results if r.get("href")]
        data["raw_results"] = results
        return data

