"""M7 findings, deterministic report, LLM integration with mocked providers, and validation."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from brainsight.inference import Prediction
from brainsight.reporting import (
    OpenAICompatibleProvider,
    build_findings,
    findings_json,
    generate_report,
    llm_payload,
    save_report,
    template_narrative,
    validate_narrative,
)

PROVENANCE = {
    "checkpoint_file": "best.pt",
    "checkpoint_sha256": "a" * 64,
    "experiment": "a5-multitask_hybrid_unet__main__s42",
    "arch": "A5",
    "arch_name": "BrainSight Multi-task Hybrid",
    "seed": 42,
    "variant": "main",
    "epoch": 30,
    "checkpoint_kind": "best",
    "git_commit": "b" * 40,
    "git_dirty": False,
    "split_id": "lgg_patient_split_v1",
    "validation_patient_dice": 0.8,
    "development_checkpoint": False,
    "has_classifier": True,
    "has_attention": True,
}


def make_prediction(present: bool = True, cls: float | None = 0.93) -> Prediction:
    prob = np.full((256, 256), 0.02, np.float32)
    if present:
        prob[100:120, 60:90] = 0.9  # 600 px²
        prob[200:203, 200:203] = 0.7  # 9 px² second region
    return Prediction(
        image=np.zeros((256, 256, 3), np.uint8),
        probability=prob,
        mask=prob > 0.5,
        threshold=0.5,
        cls_probability=cls,
        attention=None,
        provenance=dict(PROVENANCE),
    )


class MockProvider:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def describe(self):
        return "mock-model at mock"

    def complete(self, system, user):
        self.calls.append((system, user))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def good_reply(findings) -> str:
    fg = findings["measurements"]["foreground"]
    return json.dumps(
        {
            "abnormality_detected": True,
            "findings_text": f"A FLAIR abnormality was segmented in 2 regions, {fg['area_px']} px² "
            f"in total ({fg['percent_of_image']:.2f}% of the image). The classifier's raw "
            "probability was 0.93 (93%).",
            "impression": "FLAIR abnormality predicted on this slice.",
        }
    )


@pytest.fixture
def findings():
    return build_findings(make_prediction(), source_name="TCGA_XX_0000_19990101_12.tif")


def test_findings_schema_and_serialization(findings):
    restored = json.loads(findings_json(findings))
    assert restored == json.loads(json.dumps(findings))
    assert set(findings) == {
        "schema_version",
        "generated_at",
        "model",
        "image",
        "prediction",
        "measurements",
        "location",
        "agreement",
        "warnings",
        "limitations",
    }
    assert findings["prediction"]["abnormality_present"] is True
    assert findings["measurements"]["foreground"]["area_px"] == 609
    assert findings["measurements"]["n_components"] == 2
    assert findings["agreement"]["state"] == "positive_agreement"
    assert findings["measurements"]["units"]["area"] == "px²"
    assert any("smaller than" in w for w in findings["warnings"])


def test_findings_empty_and_disagreement():
    f = build_findings(make_prediction(present=False, cls=0.8))
    assert f["prediction"]["abnormality_present"] is False
    assert f["prediction"]["mean_probability_in_mask"] is None and f["location"]["centroid"] is None
    assert f["agreement"]["state"] == "disagreement"
    assert any("disagree" in w for w in f["warnings"])
    json.loads(findings_json(f))


@pytest.mark.parametrize(("present", "cls"), [(True, 0.93), (False, None), (True, 0.1)])
def test_template_report(present, cls):
    f = build_findings(make_prediction(present, cls))
    report = generate_report(f, use_llm=False)
    assert report.mode == "template" and "Template (deterministic, offline)" in report.text
    assert "Not a diagnosis" in report.text and "## Limitations" in report.text
    assert report.narrative["findings_text"] in report.text
    # the deterministic narrative obeys the same rules as an LLM narrative
    assert validate_narrative(json.dumps(template_narrative(f)), f) == (template_narrative(f), [])


def test_development_checkpoint_in_report():
    pred = make_prediction()
    pred.provenance["development_checkpoint"] = True
    assert "DEVELOPMENT checkpoint" in generate_report(build_findings(pred), use_llm=False).text


def test_llm_payload_is_deidentified(findings):
    text = json.dumps(llm_payload(findings))
    for secret in ("TCGA", "best.pt", "a" * 64, "b" * 40, "source_name"):
        assert secret not in text


def test_llm_report_when_valid(findings):
    provider = MockProvider(good_reply(findings))
    report = generate_report(findings, provider)
    assert report.mode == "llm" and report.llm == "mock-model at mock"
    assert "LLM-generated (mock-model at mock)" in report.text
    assert report.narrative["findings_text"] in report.text
    assert "TCGA" not in provider.calls[0][1]  # only the de-identified payload is sent


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        ("not json at all", "unparseable"),
        ('{"abnormality_detected": false, "findings_text": "x", "impression": "y"}', "contradicts"),
        ('{"abnormality_detected": true, "findings_text": "x"}', "keys"),
        (
            '{"abnormality_detected": true, "findings_text": "A 12 mm region.", "impression": "y"}',
            "physical unit",
        ),
        (
            '{"abnormality_detected": true, "findings_text": "A low-grade glioma.", '
            '"impression": "y"}',
            "diagnosis",
        ),
        (
            '{"abnormality_detected": true, "findings_text": "Region in the left frontal lobe.", '
            '"impression": "y"}',
            "anatomy",
        ),
        (
            '{"abnormality_detected": true, "findings_text": "Area 777 px².", "impression": "y"}',
            "number 777",
        ),
        (
            '{"abnormality_detected": true, "findings_text": "Region seen.", '
            '"impression": "Surgical resection is recommended."}',
            "treatment",
        ),
        (
            '{"abnormality_detected": true, "findings_text": "Surrounding edema.", '
            '"impression": "y"}',
            "additional finding",
        ),
        (
            '{"abnormality_detected": true, "findings_text": "Poor prognosis.", "impression": "y"}',
            "prognosis",
        ),
    ],
)
def test_llm_output_rejected_falls_back(findings, reply, error):
    report = generate_report(findings, MockProvider(reply))
    assert report.mode == "template" and report.fallback_reason == "LLM output failed validation"
    assert any(error in e for e in report.validation_errors), report.validation_errors
    assert "Template (deterministic, offline)" in report.text


def test_number_tolerance_and_thinking_tags(findings):
    raw = "<think>reasoning 123</think>" + good_reply(findings).replace("609", "609.0")
    narrative, errors = validate_narrative(raw, findings)
    assert errors == [] and narrative["abnormality_detected"] is True
    off = good_reply(findings).replace("0.93", "0.95")
    assert validate_narrative(off, findings)[0] is None


def test_coordinate_pairs_are_not_thousands(findings):
    box = findings["measurements"]["foreground"]["bounding_box"]
    data = json.loads(good_reply(findings))
    data["findings_text"] += f" Its box starts at ({box['x_min']},{box['y_min']})."
    assert validate_narrative(json.dumps(data), findings)[1] == []
    data["findings_text"] += f" Another at ({box['x_min']},999)."
    assert validate_narrative(json.dumps(data), findings)[0] is None


def test_llm_unavailable_falls_back(findings, monkeypatch):
    report = generate_report(findings, MockProvider(TimeoutError("timed out")))
    assert report.mode == "template" and "LLM unavailable" in report.fallback_reason
    monkeypatch.delenv("BRAINSIGHT_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("BRAINSIGHT_LLM_MODEL", raising=False)
    report = generate_report(findings)
    assert report.mode == "template" and report.fallback_reason == "no LLM configured"


@pytest.mark.parametrize("model", ["test-model", "qwen3:8b"])
def test_openai_compatible_provider_http(findings, monkeypatch, model):
    """Real HTTP client code against a local stand-in server (no model inference)."""
    seen = {}
    reply = good_reply(findings)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["auth"] = self.headers.get("Authorization")
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            out = json.dumps({"choices": [{"message": {"content": reply}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("BRAINSIGHT_LLM_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
        monkeypatch.setenv("BRAINSIGHT_LLM_MODEL", model)
        monkeypatch.setenv("BRAINSIGHT_LLM_API_KEY", "k")
        provider = OpenAICompatibleProvider.from_env()
        assert "k" not in provider.describe()
        report = generate_report(findings)
    finally:
        server.shutdown()
    assert report.mode == "llm" and report.llm.startswith(f"{model} at 127.0.0.1")
    assert seen["path"] == "/v1/chat/completions" and seen["auth"] == "Bearer k"
    assert seen["body"]["model"] == model and seen["body"]["temperature"] == 0
    effort = seen["body"].get("reasoning_effort")
    assert effort == ("none" if model == "qwen3:8b" else None)
    assert "TCGA" not in json.dumps(seen["body"])


def test_save_report(findings, tmp_path):
    report = generate_report(findings, use_llm=False)
    paths = save_report(report, findings, tmp_path / "out")
    assert paths["report"].read_text(encoding="utf-8") == report.text
    assert json.loads(paths["findings"].read_text(encoding="utf-8"))["schema_version"] == "1.0"


def test_validator_rejects_count_words_certainty_and_omitted_disagreement(findings):
    data = json.loads(good_reply(findings))  # findings: 2 regions, one smaller than 20 px²
    data["findings_text"] += " Two regions were found."
    assert validate_narrative(json.dumps(data), findings)[1] == []
    data["findings_text"] += " Eleven are small."  # 11 is in no field of these findings
    assert validate_narrative(json.dumps(data), findings)[0] is None
    data = json.loads(good_reply(findings))
    data["impression"] = "FLAIR abnormality confirmed with high confidence."
    errors = validate_narrative(json.dumps(data), findings)[1]
    assert any("certainty" in e for e in errors)
    f = build_findings(make_prediction(present=True, cls=0.1))
    narrative = template_narrative(f)
    assert validate_narrative(json.dumps(narrative), f)[1] == []
    narrative["findings_text"] = narrative["findings_text"].split(" The slice classifier")[0]
    assert "omits" in validate_narrative(json.dumps(narrative), f)[1][-1]


def test_validator_checks_area_and_region_count_attribution(findings):
    # every number below exists somewhere in the findings, but in the wrong field
    fg = findings["measurements"]["foreground"]
    assert findings["measurements"]["n_components"] == 2 and fg["area_px"] == 609
    for wrong in (
        f"The region measures {fg['bounding_box']['width']} px².",  # a width, not an area
        "The mask has 9 regions.",  # 9 is a component area, not the count
        "Three separate regions were segmented.",  # the count is 2
    ):
        data = json.loads(good_reply(findings))
        data["findings_text"] += " " + wrong
        assert validate_narrative(json.dumps(data), findings)[0] is None, wrong
    data = json.loads(good_reply(findings))
    data["findings_text"] += " The larger is 600 px², the smaller 9 px²; 1 region is below 20 px²."
    assert validate_narrative(json.dumps(data), findings)[1] == []


def test_count_words_quoted_from_warnings_are_grounded():
    pred = make_prediction()
    pred.warnings.append("all three channels are identical")
    f = build_findings(pred)
    data = json.loads(good_reply(f))
    data["findings_text"] += " All three channels of the input are identical."
    assert validate_narrative(json.dumps(data), f)[1] == []
