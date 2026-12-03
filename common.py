"""
common.py - shared helpers for the fine-tuning data pipeline.

What: talk to any OpenAI-compatible server (LM Studio, Ollama, llama.cpp),
      pull JSON out of a model answer, and check an answer against the task's
      field list.
Why:  generate.py, validate.py and evaluate.py all need the same rules, so a
      label is judged the same way when it is created and when it is scored.

Only the Python standard library is used: nothing to install.
"""
from __future__ import annotations

import json
import re
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# --------------------------------------------------------------------------
# Task file
# --------------------------------------------------------------------------
def load_task(path: str | Path) -> dict[str, Any]:
    """Read a task file (see tasks/example_extract.json) and check its shape."""
    task = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("name", "student_system", "teacher_instruction", "input_instruction", "fields"):
        if key not in task:
            raise SystemExit(f"Task file is missing '{key}'.")
    for name, spec in task["fields"].items():
        if spec.get("type") not in ("string", "date", "number", "enum"):
            raise SystemExit(f"Field '{name}': type must be string, date, number or enum.")
        if spec["type"] == "enum" and not spec.get("values"):
            raise SystemExit(f"Field '{name}': an enum needs a 'values' list.")
    return task


def json_schema_for(task: dict[str, Any]) -> dict[str, Any]:
    """JSON Schema for the answer: every field present, value or null, nothing extra."""
    props: dict[str, Any] = {}
    for name, spec in task["fields"].items():
        kind = spec["type"]
        if kind == "number":
            props[name] = {"type": ["number", "null"]}
        elif kind == "enum":
            props[name] = {"type": ["string", "null"], "enum": [*spec["values"], None]}
        else:  # string and date (dates are checked as YYYY-MM-DD in check_output)
            props[name] = {"type": ["string", "null"]}
    return {
        "type": "object",
        "properties": props,
        "required": list(task["fields"].keys()),
        "additionalProperties": False,
    }


# --------------------------------------------------------------------------
# Model calls
# --------------------------------------------------------------------------
def chat(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.2,
    max_tokens: int = 512,
    schema: dict[str, Any] | None = None,
    api_key: str | None = None,
    timeout: int = 180,
) -> str:
    """One /chat/completions call. Returns the answer text.

    With `schema`, asks the server for structured JSON output. Some servers or
    models do not support that and answer 400: then the call is repeated once
    without it, and the JSON is pulled out of the text instead.
    """
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if schema is not None:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "output", "schema": schema, "strict": True},
        }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 400 and schema is not None:
            return chat(base_url, model, messages, temperature=temperature,
                        max_tokens=max_tokens, schema=None, api_key=api_key, timeout=timeout)
        detail = error.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"Server answered {error.code}: {detail}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(
            f"Cannot reach {base_url}. Is the LM Studio server running and the model loaded?"
        ) from error
    return (data["choices"][0]["message"].get("content") or "").strip()


def extract_json(text: str) -> dict[str, Any] | None:
    """Return the JSON object inside a model answer, or None.

    Handles answers wrapped in ``` fences or with extra words around the JSON.
    """
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        value = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


# --------------------------------------------------------------------------
# Checking answers
# --------------------------------------------------------------------------
def fold(text: str) -> str:
    """Lowercase, remove diacritics (ș -> s), collapse spaces. For comparisons only."""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text).strip().lower()


def check_output(output: dict[str, Any], task: dict[str, Any], input_text: str) -> list[str]:
    """List every problem with an answer. An empty list means it is acceptable.

    Grounding: for fields marked "grounded": true, a non-null value must
    appear in the input text (ignoring case and diacritics). This catches the
    teacher model inventing a value that is not there.
    """
    problems: list[str] = []
    fields = task["fields"]
    missing = [name for name in fields if name not in output]
    extra = [name for name in output if name not in fields]
    if missing:
        problems.append(f"missing fields: {', '.join(missing)}")
    if extra:
        problems.append(f"unexpected fields: {', '.join(extra)}")

    folded_input = fold(input_text)
    for name, spec in fields.items():
        value = output.get(name)
        if value is None:
            continue
        kind = spec["type"]
        if kind == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                problems.append(f"{name}: not a number")
            continue
        if not isinstance(value, str) or not value.strip():
            problems.append(f"{name}: not a non-empty string")
            continue
        if kind == "date" and not DATE_RE.match(value):
            problems.append(f"{name}: date is not YYYY-MM-DD")
        if kind == "enum" and value not in spec["values"]:
            problems.append(f"{name}: '{value}' is not an allowed value")
        if spec.get("grounded") and fold(value) not in folded_input:
            problems.append(f"{name}: value not found in the input (invented?)")
    return problems


def same_value(expected: Any, actual: Any) -> bool:
    """Compare two field values the way evaluate.py scores them."""
    if expected is None or actual is None:
        return expected is None and actual is None
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return abs(float(expected) - float(actual)) < 1e-6
    return fold(str(expected)) == fold(str(actual))


# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------
def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: str | Path, row: dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def student_messages(task: dict[str, Any], input_text: str) -> list[dict[str, str]]:
    """The exact prompt the small model sees, in training AND in the app."""
    return [
        {"role": "system", "content": task["student_system"]},
        {"role": "user", "content": input_text},
    ]
