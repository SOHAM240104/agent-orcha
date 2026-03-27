import json
import os
import hashlib
from typing import Dict, List

import faiss
import numpy as np
from openai import OpenAI
from PyPDF2 import PdfReader


class LocalVectorStore:
    def __init__(self, pdf_path: str, cache_dir: str = ".cache"):
        self.client = OpenAI()
        self.pdf_path = pdf_path
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        stat = os.stat(pdf_path)
        cache_key = hashlib.md5(f"{os.path.abspath(pdf_path)}:{stat.st_mtime_ns}:{stat.st_size}".encode("utf-8")).hexdigest()[:10]
        self.index_path = os.path.join(cache_dir, f"chunks_{cache_key}.faiss")
        self.meta_path = os.path.join(cache_dir, f"chunks_{cache_key}.json")
        self.index = None
        self.chunks: List[Dict[str, str]] = []
        self._load_or_build()

    def _embed(self, texts: List[str]) -> np.ndarray:
        resp = self.client.embeddings.create(model="text-embedding-3-small", input=texts)
        arr = np.array([d.embedding for d in resp.data], dtype="float32")
        return arr

    def _embed_many(self, texts: List[str], batch_size: int = 40) -> np.ndarray:
        all_rows = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            all_rows.append(self._embed(batch))
        return np.vstack(all_rows)

    def _split_long_content(self, items: List[Dict[str, str]], max_words: int = 600, max_chars: int = 3500) -> List[Dict[str, str]]:
        safe_items: List[Dict[str, str]] = []
        for item in items:
            text = item.get("content", "").strip()
            if not text:
                continue
            if len(text) <= max_chars and len(text.split()) <= max_words:
                safe_items.append(item)
                continue

            words = text.split()
            if len(words) > max_words:
                for j in range(0, len(words), max_words):
                    part = " ".join(words[j : j + max_words]).strip()
                    if part:
                        safe_items.append({**item, "source_id": f"{item['source_id']}-p{(j // max_words) + 1}", "content": part})
                continue

            for j in range(0, len(text), max_chars):
                part = text[j : j + max_chars].strip()
                if part:
                    safe_items.append({**item, "source_id": f"{item['source_id']}-p{(j // max_chars) + 1}", "content": part})
        return safe_items

    def _extract_docling_items(self, doc: Dict) -> List[Dict[str, str]]:
        items: List[Dict[str, str]] = []
        texts = doc.get("texts", [])
        tables = doc.get("tables", [])
        pictures = doc.get("pictures", [])

        for i, t in enumerate(texts):
            content = (t.get("text") if isinstance(t, dict) else str(t)).strip()
            if content:
                items.append(
                    {"type": "text", "source_id": f"text-{i+1}", "source_path": "docling:texts", "content": content}
                )

        for i, t in enumerate(tables):
            if isinstance(t, dict):
                raw = t.get("text") or t.get("markdown") or json.dumps(t, ensure_ascii=False)
                source_path = t.get("image_path") or t.get("path") or "docling:tables"
            else:
                raw = str(t)
                source_path = "docling:tables"
            content = raw.strip()
            if content:
                items.append(
                    {"type": "table", "source_id": f"table-{i+1}", "source_path": source_path, "content": content}
                )

        for i, p in enumerate(pictures):
            if isinstance(p, dict):
                caption = p.get("caption") or p.get("text") or ""
                path = p.get("image_path") or p.get("path") or "docling:images"
                raw = (f"caption: {caption}\npath: {path}").strip()
            else:
                raw = str(p).strip()
                path = "docling:images"
            if raw:
                items.append({"type": "image", "source_id": f"image-{i+1}", "source_path": path, "content": raw})
        return items

    def _read_docling_chunks(self) -> List[Dict[str, str]]:
        path = os.path.splitext(self.pdf_path)[0] + ".docling.json"
        if not os.path.exists(path):
            return []
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, list):
            payload = {"texts": payload}
        return self._extract_docling_items(payload)

    def _read_pdf_chunks(self, chunk_size: int = 700) -> List[Dict[str, str]]:
        reader = PdfReader(self.pdf_path)
        text = "\n".join((page.extract_text() or "") for page in reader.pages)
        words = text.split()
        chunks: List[Dict[str, str]] = []
        for i in range(0, len(words), chunk_size):
            chunk = " ".join(words[i : i + chunk_size]).strip()
            if chunk:
                chunks.append(
                    {
                        "type": "text",
                        "source_id": f"pdf-{(i // chunk_size) + 1}",
                        "source_path": self.pdf_path,
                        "content": chunk,
                    }
                )
        return chunks or [
            {
                "type": "text",
                "source_id": "pdf-1",
                "source_path": self.pdf_path,
                "content": "No readable text found in PDF.",
            }
        ]

    def _load_or_build(self) -> None:
        docling_path = os.path.splitext(self.pdf_path)[0] + ".docling.json"
        if os.path.exists(self.index_path) and os.path.exists(self.meta_path):
            self.index = faiss.read_index(self.index_path)
            with open(self.meta_path, "r", encoding="utf-8") as f:
                self.chunks = json.load(f)
            if self.chunks:
                # If Docling exists but the cache only has text, rebuild to pick up tables/images.
                has_non_text = any(c.get("type") in {"table", "image"} for c in self.chunks if isinstance(c, dict))
                if os.path.exists(docling_path) and not has_non_text:
                    pass
                else:
                    return

        self.chunks = self._read_docling_chunks() or self._read_pdf_chunks()
        self.chunks = self._split_long_content(self.chunks)
        # Final safety: hard truncate content passed to embeddings.
        for c in self.chunks:
            if isinstance(c, dict) and "content" in c and isinstance(c["content"], str):
                c["content"] = c["content"][:3500]
        embs = self._embed_many([c["content"] for c in self.chunks])
        self.index = faiss.IndexFlatL2(embs.shape[1])
        self.index.add(embs)
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False)

    def search(self, query: str, k: int = 4) -> List[Dict[str, str]]:
        q = self._embed([query])
        _, idx = self.index.search(q, min(k, len(self.chunks)))
        return [self.chunks[i] for i in idx[0]]

