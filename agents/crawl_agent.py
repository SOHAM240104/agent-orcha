import asyncio
import json
import xml.etree.ElementTree as ET
from typing import Dict, List

import requests
from openai import OpenAI

from utils.json_utils import parse_json_or_fallback


class CrawlAgent:
    def __init__(self, sitemap_url: str = "https://cyces.co/sitemap.xml"):
        self.client = OpenAI()
        self.sitemap_url = sitemap_url

    def _load_sitemap_urls(self) -> List[str]:
        resp = requests.get(self.sitemap_url, timeout=20)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
        return [loc.text.strip() for loc in root.findall("s:url/s:loc", ns) if loc.text]

    def _pick_urls(self, query: str, urls: List[str], top_k: int = 4) -> List[str]:
        q = query.lower()
        q_tokens = [t for t in q.split() if len(t) > 2]

        if "service" in q or "services" in q:
            service_urls = [u for u in urls if "/services/" in u]
            if service_urls:
                return service_urls[:top_k]

        scored = []
        for u in urls:
            s = sum(1 for t in q_tokens if t in u.lower())
            if "cyces.co/blog" in u:
                s += 0.5
            scored.append((s, u))
        scored.sort(reverse=True, key=lambda x: x[0])
        picked = [u for s, u in scored[:top_k] if s > 0]
        return picked or urls[:2]

    async def _crawl_async(self, urls: List[str]) -> List[Dict[str, str]]:
        from crawl4ai import AsyncWebCrawler

        rows = []
        async with AsyncWebCrawler(verbose=False) as crawler:
            for u in urls:
                result = await crawler.arun(url=u)
                content = (getattr(result, "markdown", "") or getattr(result, "cleaned_html", "") or "")[:5000]
                rows.append({"url": u, "content": content})
        return rows

    def run(self, query: str) -> Dict:
        try:
            urls = self._load_sitemap_urls()
            target_urls = self._pick_urls(query, urls, top_k=4)
            crawled = asyncio.run(self._crawl_async(target_urls))
        except Exception:
            return {"answer": "No CYCES crawl hit found for this query.", "sources": [], "raw_results": [], "hit": False}

        snippets = [{"url": r["url"], "snippet": (r["content"] or "")[:1200]} for r in crawled if r.get("content")]
        if not snippets:
            return {"answer": "No CYCES crawl hit found for this query.", "sources": [], "raw_results": crawled, "hit": False}

        prompt = (
            "Answer the query using only crawled CYCES content.\n"
            "Return strict JSON with keys: answer (string), sources (list of URLs).\n\n"
            f"Query: {query}\n\nCrawled snippets:\n{json.dumps(snippets, ensure_ascii=False)}"
        )
        resp = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        text = resp.choices[0].message.content or "{}"
        data = parse_json_or_fallback(text, {"answer": text, "sources": [s["url"] for s in snippets]})
        if not data.get("sources"):
            data["sources"] = [s["url"] for s in snippets]
        data["raw_results"] = crawled
        data["hit"] = True
        return data

