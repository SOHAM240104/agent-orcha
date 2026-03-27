import json
import os
from typing import Any, Dict, List


def to_docling_json(pdf_path: str) -> str:
    try:
        from docling.document_converter import DocumentConverter
    except Exception as e:
        raise RuntimeError("Docling is not installed. Run: pip install docling") from e

    converter = DocumentConverter()
    result = converter.convert(pdf_path)
    doc = result.document

    texts: List[Dict[str, Any]] = []
    for i, t in enumerate(doc.texts):
        texts.append({"id": f"text-{i+1}", "text": getattr(t, "text", str(t))})

    tables: List[Dict[str, Any]] = []
    for i, t in enumerate(doc.tables):
        md = t.to_markdown() if hasattr(t, "to_markdown") else str(t)
        tables.append({"id": f"table-{i+1}", "markdown": md})

    pictures: List[Dict[str, Any]] = []
    for i, p in enumerate(getattr(doc, "pictures", [])):
        caption = getattr(p, "caption_text", "") or getattr(p, "caption", "")
        path = getattr(p, "image_path", "") or ""
        pictures.append({"id": f"image-{i+1}", "caption": str(caption), "image_path": str(path)})

    payload = {"texts": texts, "tables": tables, "pictures": pictures}
    out_path = os.path.splitext(pdf_path)[0] + ".docling.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out_path


if __name__ == "__main__":
    pdf = input("PDF path: ").strip()
    output = to_docling_json(pdf)
    print(f"Wrote: {output}")

