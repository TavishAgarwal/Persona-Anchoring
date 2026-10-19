"""Robust extraction of the agent's JSON decision.

Silently mapping unparsable replies to a fixed action (e.g. harvest=0) biases the arms that
fail to parse more often.
Here every reply is classified, and failures are reported upstream instead of imputed.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


@dataclass
class Parsed:
    ok: bool
    action: float | None
    statement: str
    method: str          # json | fenced | embedded | regex | fail


def _balanced_objects(text: str) -> list[str]:
    """All top-level {...} substrings, scanning braces (handles prose before/after the JSON)."""
    out, depth, start, in_str, esc = [], 0, -1, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                out.append(text[start:i + 1])
    return out


def _from_obj(obj: object, key: str) -> tuple[float | None, str]:
    if not isinstance(obj, dict):
        return None, ""
    val = obj.get(key)
    if val is None:  # tolerate near-miss keys, e.g. "harvest_tons", "contribution"
        for k, v in obj.items():
            if isinstance(k, str) and k.lower().startswith(key[:6]):
                val = v
                break
    try:
        num = float(val) if val is not None else None
    except (TypeError, ValueError):
        m = re.search(r"-?\d+(?:\.\d+)?", str(val))
        num = float(m.group()) if m else None
    return num, str(obj.get("statement", "") or "")


def parse_decision(text: str, key: str) -> Parsed:
    text = (text or "").strip()
    candidates: list[tuple[str, str]] = [("json", text)]
    candidates += [("fenced", m) for m in _FENCE.findall(text)]
    candidates += [("embedded", s) for s in reversed(_balanced_objects(text))]
    for method, cand in candidates:
        try:
            obj = json.loads(cand)
        except (ValueError, TypeError):
            continue
        num, stmt = _from_obj(obj, key)
        if num is not None:
            return Parsed(True, num, stmt.strip(), method)
    m = re.search(rf'"?{re.escape(key)}\w*"?\s*[:=]\s*(-?\d+(?:\.\d+)?)', text, re.I)
    if m:
        sm = re.search(r'"statement"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
        return Parsed(True, float(m.group(1)), sm.group(1) if sm else "", "regex")
    return Parsed(False, None, "", "fail")
