"""Optional LLM rephrasing of structured findings, with strict output validation.

The LLM only writes two narrative paragraphs from a de-identified findings payload; tables,
warnings and limitations always come from the template. Any validation failure means the caller
falls back to the deterministic narrative.

Configuration (environment; both of the first two are required to enable the LLM)::

    BRAINSIGHT_LLM_BASE_URL   OpenAI-compatible endpoint, e.g. http://127.0.0.1:11434/v1 (Ollama)
    BRAINSIGHT_LLM_MODEL      model name at that endpoint, e.g. qwen3:8b
    BRAINSIGHT_LLM_API_KEY    optional bearer token (hosted providers)
    BRAINSIGHT_LLM_TIMEOUT    seconds, default 120
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlparse

NARRATIVE_KEYS = ("abnormality_detected", "findings_text", "impression")
MAX_CHARS = 1200

SYSTEM_PROMPT = """You rewrite structured output of a research image-segmentation model into short,
professional, medical-style prose. Use ONLY facts and numbers present in the JSON you receive.
Rules:
- Call the segmented region "FLAIR abnormality" or "region"; do not name any disease.
- Give sizes only in px or px² and positions only as image x/y coordinates, as in the input.
- Do not mention tumors, grades, diagnoses, anatomy, sides, millimetres, volumes, treatment,
  follow-up, prognosis, or any imaging finding other than the segmented region.
- Say probabilities are raw model outputs when you mention them; do not call them confidence or
  certainty, and do not say a finding is confirmed.
- Write every count and measurement in digits, as in the input.
- If agreement.state is "disagreement", say the slice classifier disagrees with the segmentation.
Reply with a single JSON object and nothing else:
{"abnormality_detected": <bool, equal to prediction.abnormality_present>,
 "findings_text": "<2-5 sentences>", "impression": "<1 sentence>"}"""

# (label, pattern): claims the findings can never support
FORBIDDEN = [
    (
        "diagnosis",
        r"tumou?rs?|cancer\w*|malignan\w*|benign|gliom\w*|glioblastom\w*|astrocytom\w*|"
        r"oligodendrogliom\w*|metasta\w*|neoplas\w*|lymphom\w*|diagnos\w*|patholog\w*",
    ),
    ("grade", r"grades?|graded|WHO"),
    (
        "physical unit",
        r"mm|cm|mm2|cm2|mm3|cm3|ml|cc|millimet\w*|centimet\w*|millilit\w*|volumes?|volumetric",
    ),
    (
        "anatomy",
        r"left|right|hemispher\w*|frontal|temporal|parietal|occipital|insul\w*|cerebell\w*|"
        r"brain ?stem|thalam\w*|ventric\w*|lobes?|cortex|cortical|white matter|gr[ae]y matter|"
        r"basal ganglia|corpus callosum|midline",
    ),
    (
        "treatment",
        r"treat\w*|therap\w*|surg\w*|resect\w*|biops\w*|chemo\w*|radiat\w*|recommend\w*|"
        r"follow[- ]?up|referr\w*|consult\w*",
    ),
    ("prognosis", r"prognos\w*|survival|life expectancy"),
    ("certainty", r"confirm\w*|confiden\w*|certain\w*|definitive\w*|conclusive\w*"),
    (
        "additional finding",
        r"o?edema\w*|ha?emorrhag\w*|bleed\w*|necros\w*|necrotic|enhanc\w*|mass effect|"
        r"shift|calcif\w*|hydroceph\w*|infarct\w*|cysts?|cystic|herniat\w*|atroph\w*",
    ),
]
_FORBIDDEN = [(label, re.compile(rf"\b(?:{p})\b", re.IGNORECASE)) for label, p in FORBIDDEN]
_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")
_NARRATIVE_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?")
# counts written as words are checked like digits ("one" is left out: too often not a count)
_WORDS = [
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
]
_NUMBER_WORD = re.compile(rf"\b(?:{'|'.join(_WORDS)})\b", re.IGNORECASE)
# field attribution: an area must be an area field, a region count the component count
_AREA = re.compile(
    r"(?<![\w.,])(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:px²|px2|px\^2|square pixels?)", re.IGNORECASE
)
_REGION_COUNT = re.compile(
    rf"(?<![\w.,])(\d+|{'|'.join(_WORDS)})\s+(?:[a-z-]+\s+)?(?:regions?|components?)\b",
    re.IGNORECASE,
)


def _field_values(obj, key: str) -> list[float]:
    if isinstance(obj, dict):
        return [v for k, x in obj.items() for v in ([x] if k == key else _field_values(x, key))]
    if isinstance(obj, list):
        return [v for x in obj for v in _field_values(x, key)]
    return []


def _grounded(token: str, allowed: list[float]) -> bool:
    """``token`` equals an allowed number to its own number of decimals."""
    tol = 0.5 * 10 ** -len(token.partition(".")[2]) + 1e-9
    return any(abs(float(token) - a) <= tol for a in allowed)


class LLMProvider(Protocol):
    def complete(self, system: str, user: str) -> str: ...

    def describe(self) -> str: ...


@dataclass(frozen=True)
class OpenAICompatibleProvider:
    """``POST {base_url}/chat/completions`` (Ollama, LM Studio, llama.cpp, vLLM, hosted APIs)."""

    base_url: str
    model: str
    api_key: str | None = None
    timeout: float = 120.0

    @classmethod
    def from_env(cls) -> OpenAICompatibleProvider | None:
        base, model = (
            os.environ.get("BRAINSIGHT_LLM_BASE_URL"),
            os.environ.get("BRAINSIGHT_LLM_MODEL"),
        )
        if not (base and model):
            return None
        timeout = float(os.environ.get("BRAINSIGHT_LLM_TIMEOUT", "120"))
        return cls(base, model, os.environ.get("BRAINSIGHT_LLM_API_KEY") or None, timeout)

    def describe(self) -> str:
        return f"{self.model} at {urlparse(self.base_url).netloc}"  # never the key

    def complete(self, system: str, user: str) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        # Keep local Qwen3 rewrites within the report timeout on CPU hosts.
        if self.model.split(":")[0] == "qwen3" and urlparse(self.base_url).hostname in {
            "localhost",
            "127.0.0.1",
            "::1",
        }:
            body["reasoning_effort"] = "none"
            body["messages"][0]["content"] += (
                "\nIn both paragraphs describe a model prediction on this slice. "
                "Omit probabilities entirely. Pixel scores do not measure slice-level presence. "
                "For a nonempty mask report n_components, total foreground area_px and "
                "percent_of_image. Omit coordinates and shape details. Use the phrase "
                "'the model predicts' in the impression."
            )
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.load(response)["choices"][0]["message"]["content"]


def llm_payload(findings: dict) -> dict:
    """What the LLM may see: measurements and model type only (no file names, IDs, paths)."""
    m = findings["measurements"]
    return {
        "model": {k: findings["model"][k] for k in ("arch", "arch_name", "development_checkpoint")},
        "image": {k: findings["image"][k] for k in ("height", "width", "channels")},
        "prediction": findings["prediction"],
        "measurements": {**m, "components": m["components"][:10]},
        "location": findings["location"],
        "agreement": findings["agreement"],
        "warnings": findings["warnings"],
    }


def _allowed_numbers(obj) -> list[float]:
    if isinstance(obj, bool) or obj is None:
        return []
    if isinstance(obj, int | float):
        return [float(obj), float(obj) * 100] if 0 <= obj <= 1 else [float(obj)]
    if isinstance(obj, str):  # digits and count words ("all three channels ...") in warnings
        words = [float(_WORDS.index(w.lower()) + 2) for w in _NUMBER_WORD.findall(obj)]
        return [float(x) for x in _NUMBER.findall(obj)] + words
    values = obj.values() if isinstance(obj, dict) else obj
    return [n for v in values for n in _allowed_numbers(v)]


def _parse(raw: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in the LLM output")
    data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("LLM output is not a JSON object")
    return data


def validate_narrative(raw: str, findings: dict) -> tuple[dict | None, list[str]]:
    """``(narrative, [])`` when the output is grounded in ``findings``, else ``(None, errors)``."""
    try:
        data = _parse(raw)
    except ValueError as exc:  # json.JSONDecodeError is a ValueError
        return None, [f"unparseable output: {exc}"]
    errors = []
    if set(data) != set(NARRATIVE_KEYS):
        errors.append(f"keys {sorted(data)} != {sorted(NARRATIVE_KEYS)}")
    if data.get("abnormality_detected") is not findings["prediction"]["abnormality_present"]:
        errors.append("abnormality_detected contradicts the segmentation")
    payload = llm_payload(findings)
    allowed = _allowed_numbers(payload)
    warning_numbers = _allowed_numbers(payload["warnings"])  # e.g. "smaller than 20 px²"
    areas = [float(a) for a in _field_values(payload["measurements"], "area_px")]
    counts = [float(payload["measurements"]["n_components"])]
    for key in ("findings_text", "impression"):
        text = data.get(key)
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_CHARS:
            errors.append(f"{key} must be a non-empty string of at most {MAX_CHARS} characters")
            continue
        for label, pattern in _FORBIDDEN:
            errors += [f"{key}: unsupported {label} term {m!r}" for m in pattern.findall(text)]
        for word in _NUMBER_WORD.findall(text):
            if not _grounded(str(_WORDS.index(word.lower()) + 2), allowed):
                errors.append(f"{key}: number {word!r} is not in the structured findings")
        for token in _NARRATIVE_NUMBER.findall(text):
            # "7,287" may be a thousands separator or "(171,121)" a coordinate pair: accept either
            readings = ([token.replace(",", "")], token.split(","))
            if not any(all(_grounded(n, allowed) for n in r) for r in readings):
                errors.append(f"{key}: number {token} is not in the structured findings")
        for token in _AREA.findall(text):
            if not _grounded(token.replace(",", ""), areas + warning_numbers):
                errors.append(f"{key}: {token} px² is not an area in the structured findings")
        for token in _REGION_COUNT.findall(text):
            n = str(_WORDS.index(token.lower()) + 2) if token.isalpha() else token
            if not _grounded(n, counts + warning_numbers):
                errors.append(f"{key}: {token} regions does not match the region count")
    if findings["agreement"]["state"] == "disagreement" and not re.search(
        r"disagree", str(data.get("findings_text")), re.IGNORECASE
    ):
        errors.append("findings_text omits the classifier/segmentation disagreement")
    return (None, errors) if errors else ({k: data[k] for k in NARRATIVE_KEYS}, [])
