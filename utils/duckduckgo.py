from typing import List, Dict

try:
    from ddgs import DDGS
except Exception:
    from duckduckgo_search import DDGS


def search_duckduckgo(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
    except Exception:
        results = []
    cleaned = []
    for r in results:
        cleaned.append(
            {
                "title": r.get("title", ""),
                "href": r.get("href", ""),
                "body": r.get("body", ""),
            }
        )
    return cleaned

