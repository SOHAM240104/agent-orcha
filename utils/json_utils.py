import json
from typing import Any, Dict


def _strip_code_fences(text: str) -> str:
    raw = text.strip()
    if raw.startswith("```") and raw.endswith("```"):
        lines = raw.splitlines()
        if len(lines) >= 3:
            return "\n".join(lines[1:-1]).strip()
    return raw


def parse_json_or_fallback(text: str, fallback: Dict[str, Any]) -> Dict[str, Any]:
    clean = _strip_code_fences(text)
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        merged = dict(fallback)
        if "answer" in merged and isinstance(merged["answer"], str) and not merged["answer"]:
            merged["answer"] = clean
        return merged

