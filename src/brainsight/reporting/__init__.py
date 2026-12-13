"""Structured findings and medical-style reports (M7). Typical use::

from brainsight.reporting import build_findings, generate_report, save_report
findings = build_findings(pred, measurements, source_name="slice.tif")
report = generate_report(findings)      # LLM if BRAINSIGHT_LLM_* is set and output validates
report.mode, report.text                # "template" | "llm", Markdown
"""

from brainsight.reporting.findings import (
    LIMITATIONS,
    SCHEMA_VERSION,
    build_findings,
    findings_json,
)
from brainsight.reporting.llm import (
    FORBIDDEN,
    SYSTEM_PROMPT,
    LLMProvider,
    OpenAICompatibleProvider,
    llm_payload,
    validate_narrative,
)
from brainsight.reporting.report import (
    Report,
    generate_report,
    render_report,
    save_report,
    template_narrative,
)

__all__ = [
    "FORBIDDEN",
    "LIMITATIONS",
    "SCHEMA_VERSION",
    "SYSTEM_PROMPT",
    "LLMProvider",
    "OpenAICompatibleProvider",
    "Report",
    "build_findings",
    "findings_json",
    "generate_report",
    "llm_payload",
    "render_report",
    "save_report",
    "template_narrative",
    "validate_narrative",
]
