"""M2/M3 model tests: A1–A5 contract, parameters, components, gradients, devices, checkpoints."""

from __future__ import annotations

import json

import pytest
import torch
import torch.nn.functional as F

from brainsight.data.dataset import cache_path
from brainsight.models import ARCHITECTURES, ModelConfig, build_model, count_parameters
from brainsight.models.blocks import AttentionGate, TransformerBottleneck

ARCHS = list(ARCHITECTURES)
PARAMS = {"A1": 7_763_041, "A2": 8_024_645, "A3": 9_146_210, "A4": 9_407_814, "A5": 9_473_607}
# module attribute -> (ArchSpec flag that enables it, exact parameter count)
COMPONENTS = {
    "gates": ("attention_gates", 261_604),
    "transformer": ("transformer", 1_383_169),
    "classifier": ("classification", 65_793),
}
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU")


def images(n=2, seed=0, device="cpu"):
    return torch.randn(n, 3, 256, 256, generator=torch.Generator().manual_seed(seed)).to(device)


def model(arch, seed=0, **overrides):
    torch.manual_seed(seed)
    return build_model(arch, **overrides)


def loss_of(out, cls_weight=1.0):
    loss = out.seg_logits.float().square().mean()
    if out.cls_logits is not None:
        loss = loss + cls_weight * out.cls_logits.float().square().mean()
    return loss


def grad_abs_sum(module):
    return sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None)


# ---------- contract ----------


@pytest.mark.parametrize("arch", ARCHS)
def test_parameter_counts_and_components(arch):
    m = model(arch)
    assert count_parameters(m) == PARAMS[arch]
    for attr, (flag, n) in COMPONENTS.items():
        part = getattr(m, attr)
        assert (part is not None) == getattr(m.config.spec, flag)
        if part is not None:
            assert count_parameters(part) == n


def test_differences_limited_to_intended_components():
    """Every A2–A5 state dict = A1's (same keys and shapes) + only its enabled components."""
    base = {k: v.shape for k, v in model("A1").state_dict().items()}
    for arch in ARCHS[1:]:
        sd = model(arch).state_dict()
        assert all(sd[k].shape == s for k, s in base.items())
        extra = {k.split(".")[0] for k in sd if k not in base}
        spec = ARCHITECTURES[arch]
        assert extra == {a for a, (flag, _) in COMPONENTS.items() if getattr(spec, flag)}


@pytest.mark.parametrize("arch", ARCHS)
def test_shapes_finite_and_backward(arch):
    m = model(arch).train()
    out = m(images())
    assert out.seg_logits.shape == (2, 1, 256, 256)
    assert out.seg_logits.dtype == torch.float32
    assert torch.isfinite(out.seg_logits).all()
    assert (out.cls_logits is not None) == (arch == "A5")
    if out.cls_logits is not None:
        assert out.cls_logits.shape == (2, 1) and torch.isfinite(out.cls_logits).all()
    assert out.attention is None  # only on request
    loss_of(out).backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    for part in (m.enc1, m.bottleneck, m.dec1, m.output, m.gates):
        if part is not None:
            assert grad_abs_sum(part) > 0
    if m.transformer is not None:
        assert m.transformer.gamma.grad.abs() > 0  # γ learns from the first step


def test_input_validation():
    m = model("A1").eval()
    for bad in (torch.zeros(3, 256, 256), torch.zeros(1, 1, 256, 256), torch.zeros(1, 3, 128, 128)):
        with pytest.raises(ValueError):
            m(bad)
    with pytest.raises(ValueError):
        m(torch.zeros(1, 3, 256, 256, dtype=torch.uint8))


def test_config_serialization_and_aliases():
    for arch, spec in ARCHITECTURES.items():
        assert ModelConfig(spec.code_name).arch == arch
        assert ModelConfig(arch.lower()).arch == arch
    cfg = ModelConfig("hybrid_unet", gamma_init=0.01)
    restored = ModelConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
    assert restored == cfg
    assert build_model(cfg.to_dict()).config == cfg
    with pytest.raises(ValueError):
        ModelConfig("transunet")
    with pytest.raises(ValueError):  # derived field disagrees with the ID
        ModelConfig.from_dict({**cfg.to_dict(), "transformer": False})
    with pytest.raises(ValueError):
        ModelConfig.from_dict({**cfg.to_dict(), "depth": 4})


@pytest.mark.parametrize("arch", ARCHS)
def test_checkpoint_round_trip(arch, tmp_path):
    m = model(arch, seed=1).eval()
    path = tmp_path / "ckpt.pt"
    torch.save({"config": m.config.to_dict(), "state_dict": m.state_dict()}, path)
    ckpt = torch.load(path, weights_only=True)
    restored = build_model(ckpt["config"]).eval()
    restored.load_state_dict(ckpt["state_dict"])  # strict
    x = images()
    with torch.no_grad():
        a, b = m(x), restored(x)
    assert torch.equal(a.seg_logits, b.seg_logits)
    if a.cls_logits is not None:
        assert torch.equal(a.cls_logits, b.cls_logits)


@pytest.mark.parametrize("arch", ["A1", "A5"])
def test_eval_is_deterministic(arch):
    m = model(arch).eval()
    x = images()
    with torch.no_grad():
        first, second = m(x), m(x)
    assert torch.equal(first.seg_logits, second.seg_logits)


# ---------- attention gates ----------


def test_attention_maps_range_shape_and_gating():
    m = model("A4").eval()
    x = images()
    with torch.no_grad():
        out = m(x, return_attention=True)
        plain = m(x)
    assert torch.equal(out.seg_logits, plain.seg_logits)  # requesting maps changes nothing
    assert [a.shape[-1] for a in out.attention] == [256, 128, 64, 32]
    for a in out.attention:
        assert a.shape[:2] == (2, 1) and a.min() >= 0 and a.max() <= 1
    assert model("A3")(x, return_attention=True).attention is None


def test_attention_gate_spatial_alignment():
    """A coarse gating spike and the matching fine skip block both peak on the same 2×2 block."""
    gate = AttentionGate(c_x=4, c_g=8, c_int=2)
    with torch.no_grad():
        for p in gate.parameters():
            p.zero_()
        gate.psi.weight[0, 0] = 1.0
        gate.psi.bias.fill_(-5.0)
        for path in ("g", "x"):
            gate.phi_g.weight[0, 0] = 1.0 if path == "g" else 0.0
            gate.theta_x.weight[0, 0] = 0.25 if path == "x" else 0.0  # mean of the 2×2 block
            x, g = torch.ones(1, 4, 32, 32), torch.zeros(1, 8, 16, 16)
            if path == "g":
                g[0, 0, 5, 9] = 10.0
            else:
                x = torch.zeros(1, 4, 32, 32)
                x[0, 0, 10:12, 18:20] = 10.0
            gated, alpha = gate(x, g)
            assert alpha.shape == (1, 1, 32, 32)
            peak = alpha[0, 0, 10:12, 18:20]
            assert torch.allclose(peak, peak.max().expand(2, 2))
            assert alpha.max() == peak.max() and peak.max() > 0.5 > alpha[0, 0, 0, 0]
            assert torch.equal(gated, x * alpha)


# ---------- Transformer bottleneck ----------


@pytest.mark.parametrize("train", [False, True])
def test_transformer_attends_over_tokens_not_batch(train):
    torch.manual_seed(0)
    block = TransformerBottleneck(dropout=0.0, gamma_init=1.0).train(train)
    c = torch.randn(3, 512, 16, 16)
    c2 = c.clone()
    c2[1] += torch.randn(512, 16, 16)  # change sample 1 only
    c3 = c.clone()
    c3[0, :, 0, 0] += 5.0  # change one spatial token of sample 0
    with torch.no_grad():
        z, z2, z3 = block(c), block(c2), block(c3)
    assert torch.allclose(z[[0, 2]], z2[[0, 2]], atol=1e-5)  # other samples unaffected
    assert not torch.allclose(z[1], z2[1])
    far = (slice(None), slice(8, 16), slice(8, 16))
    assert not torch.allclose(z[0][far], z3[0][far])  # one token changes distant tokens (global)
    assert torch.allclose(z[1:], z3[1:], atol=1e-5)


def test_full_model_batch_independent_in_eval():
    m = model("A5", gamma_init=1.0).eval()
    x = images(3)
    x2 = x.clone()
    x2[2] = torch.randn(3, 256, 256)
    with torch.no_grad():
        a, b = m(x), m(x2)
    assert torch.allclose(a.seg_logits[:2], b.seg_logits[:2], atol=1e-5)
    assert torch.allclose(a.cls_logits[:2], b.cls_logits[:2], atol=1e-5)


@pytest.mark.parametrize(("with_gates", "cnn"), [(False, "A1"), (True, "A2")])
def test_gamma_zero_starts_as_cnn_counterpart(with_gates, cnn):
    """With γ = 0, A3/A4 compute exactly what A1/A2 compute with the same backbone weights."""
    cnn_model = model(cnn, seed=3).eval()
    hybrid = model("A4" if with_gates else "A3", seed=4).eval()
    missing, unexpected = hybrid.load_state_dict(cnn_model.state_dict(), strict=False)
    assert not unexpected and all(k.startswith("transformer.") for k in missing)
    x = images()
    with torch.no_grad():
        assert torch.equal(hybrid(x).seg_logits, cnn_model(x).seg_logits)


def test_gamma_zero_gradients_then_transformer_learns():
    """Step 1: only γ (not the branch) gets gradient, as expected. Step 2: the branch learns."""
    m = model("A3").train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    branch = [p for n, p in m.transformer.named_parameters() if n != "gamma"]
    x = images()
    loss_of(m(x)).backward()
    assert float(m.transformer.gamma.grad.abs()) > 0
    assert all(float(p.grad.abs().max()) == 0 for p in branch)
    opt.step()
    opt.zero_grad()
    assert float(m.transformer.gamma.detach().abs()) > 0
    loss_of(m(x)).backward()
    assert all(float(p.grad.abs().max()) > 0 for p in branch)


# ---------- A5 classification head ----------


def test_classification_head_reads_bottleneck_and_never_gates_segmentation():
    m = model("A5", gamma_init=0.5).eval()
    x = images()
    with torch.no_grad():
        before = m(x).seg_logits
        for p in m.classifier.parameters():
            p.add_(torch.randn_like(p))
        assert torch.equal(m(x).seg_logits, before)
    m.zero_grad()
    m(x).cls_logits.sum().backward()  # classification loss alone
    assert grad_abs_sum(m.enc1) > 0 and grad_abs_sum(m.transformer) > 0
    assert grad_abs_sum(m.dec1) == 0 and grad_abs_sum(m.output) == 0


# ---------- devices ----------


@pytest.mark.gpu
@cuda
@pytest.mark.parametrize("arch", ARCHS)
def test_cuda_bf16_autocast_forward_backward(arch):
    m = model(arch, gamma_init=0.1).cuda().train()
    x = images(4, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = m(x, return_attention=True)
        loss = loss_of(out)
    assert out.seg_logits.dtype == torch.bfloat16  # cast to float32 for the loss (M4)
    assert torch.isfinite(out.seg_logits.float()).all() and torch.isfinite(loss)
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    if out.attention is not None:
        assert all(
            float(a.detach().min()) >= 0 and float(a.detach().max()) <= 1 for a in out.attention
        )
    m.eval()
    with torch.no_grad():
        assert torch.allclose(m(x).seg_logits, m(x).seg_logits)


@pytest.mark.gpu
@cuda
def test_cuda_matches_cpu():
    m = model("A5", gamma_init=0.5).eval()
    x = images()
    with torch.no_grad():
        cpu = m(x)
        gpu = m.cuda()(x.cuda())
    assert torch.allclose(cpu.seg_logits, gpu.seg_logits.cpu(), atol=1e-3, rtol=1e-3)
    assert torch.allclose(cpu.cls_logits, gpu.cls_logits.cpu(), atol=1e-3, rtol=1e-3)


# ---------- real data (needs the local M1 cache) ----------


@pytest.mark.skipif(not cache_path().exists(), reason="dataset cache not built")
def test_real_training_batch_forward_backward_step():
    from brainsight.data import PreprocessConfig, build_datasets, build_loaders

    datasets = build_datasets(PreprocessConfig())
    batch = next(iter(build_loaders({"train": datasets["train"]}, batch_size=4)["train"]))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = model("A5").to(device).train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=0.01)
    x = batch["image"].to(device)
    out = m(x)
    mask, label = batch["mask"].to(device), batch["label"].to(device)
    loss = F.binary_cross_entropy_with_logits(out.seg_logits.float(), mask)
    loss = loss + F.binary_cross_entropy_with_logits(out.cls_logits.float(), label)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())
    opt.step()
    assert all(torch.isfinite(p).all() for p in m.parameters())
