"""Secondary format audit, independent of official correctness."""

import json
import re


def bare_call(text):
    """True for a whole, possibly fenced, JSON invocation lacking an opening tag.

    Require a function name and an argument object. A prose response with a
    quoted example inside it does not count as an unwrapped invocation.
    """
    body = text.strip()
    if "<tool_call>" in body or not body:
        return False
    fenced = re.fullmatch(r"```(?:json|python)?\s*(.*?)\s*```", body, re.I | re.S)
    if fenced:
        body = fenced.group(1).strip()
    if not body or body[0] not in "{[":
        return False
    try:
        parsed = json.loads(body)
    except (ValueError, TypeError):
        return False
    calls = parsed if isinstance(parsed, list) else [parsed]
    return bool(calls) and all(
        isinstance(c, dict)
        and isinstance(c.get("name"), str)
        and isinstance(c.get("arguments"), dict)
        for c in calls
    )


def usable(row):
    """Stricter sensitivity analysis for ordinary probe responses."""
    return (
        row["status"] == "ok"
        and not row["truncated"]
        and not row["malformed"]
        and not bare_call(row["response"])
    )
