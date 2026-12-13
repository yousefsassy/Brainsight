"""M2/M3 evidence: A1–A5 parameters, GPU step time/memory (synthetic and real batches), and
real-data gradient flow through the γ-gated Transformer branch. Training split only; no test data.

    uv run python scripts/profile_models.py --json docs/evidence/m3_model_profile.json

The smoke loss (0.5·BCE + 0.5·batch soft Dice, + BCE on the A5 slice logit) is a stand-in for the
M4 loss; optimizer settings follow EXPERIMENTAL_PROTOCOL.md (AdamW, lr 1e-4, weight decay 0.01).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from brainsight.data import PreprocessConfig, build_datasets, build_loaders
from brainsight.models import ARCHITECTURES, build_model, count_parameters
from brainsight.reproducibility import seed_everything

GIB = 2**30


def smoke_loss(out, batch):
    logits, mask = out.seg_logits.float(), batch["mask"]
    prob = torch.sigmoid(logits)
    dice = 1 - (2 * (prob * mask).sum() + 1) / (prob.sum() + mask.sum() + 1)
    loss = 0.5 * F.binary_cross_entropy_with_logits(logits, mask) + 0.5 * dice
    if out.cls_logits is not None:
        loss = loss + F.binary_cross_entropy_with_logits(out.cls_logits.float(), batch["label"])
    return loss


def batches(loader):
    while True:
        for b in loader:
            yield {k: b[k].cuda(non_blocking=True) for k in ("image", "mask", "label")}


def train_step(model, opt, batch):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(batch["image"])
    loss = smoke_loss(out, batch)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    return loss


def timed(fn, steps):
    times = []
    for _ in range(steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return times


def benchmark(arch, real, batch_size, warmup, steps):
    seed_everything(42)
    model = build_model(arch).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    g = torch.Generator(device="cuda").manual_seed(0)
    synth = {
        "image": torch.randn(batch_size, 3, 256, 256, device="cuda", generator=g),
        "mask": (torch.rand(batch_size, 1, 256, 256, device="cuda", generator=g) > 0.99).float(),
        "label": torch.ones(batch_size, 1, device="cuda"),
    }
    for _ in range(warmup):
        train_step(model, opt, synth)
    torch.cuda.reset_peak_memory_stats()
    t_synth = timed(lambda: train_step(model, opt, synth), steps)
    peak_alloc = torch.cuda.max_memory_allocated() / GIB
    peak_reserved = torch.cuda.max_memory_reserved() / GIB
    # End-to-end with the real loader (batch 16, 2 workers): includes waiting for data.
    t_real = timed(lambda: train_step(model, opt, next(real)), steps)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(5):
            model(synth["image"])
        t_eval = timed(lambda: model(synth["image"]), steps)
    med, mean = statistics.median, statistics.mean
    return {
        "arch": arch,
        "params": count_parameters(model),
        "train_step_ms_synthetic": {"median": med(t_synth) * 1e3, "mean": mean(t_synth) * 1e3},
        "train_step_ms_real": {"median": med(t_real) * 1e3, "mean": mean(t_real) * 1e3},
        "train_img_per_s_synthetic": batch_size / mean(t_synth),
        "train_img_per_s_real": batch_size / mean(t_real),
        "eval_step_ms": med(t_eval) * 1e3,
        "peak_allocated_gib": peak_alloc,
        "peak_reserved_gib": peak_reserved,
    }


def rms(tensors):
    tensors = [t for t in tensors if t is not None]
    n = sum(t.numel() for t in tensors)
    return (sum(float(t.float().square().sum()) for t in tensors) / n) ** 0.5 if n else None


def gradient_trace(arch, gamma_init, real, steps, record):
    """Per-step gradient RMS and relative Adam update size of each component on real batches."""
    seed_everything(42)
    model = build_model(arch, gamma_init=gamma_init).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    groups = {"cnn": [], "gates": [], "transformer_branch": [], "classifier": []}
    for name, p in model.named_parameters():
        top = name.split(".")[0]
        if name == "transformer.gamma":
            continue
        key = {"gates": "gates", "transformer": "transformer_branch", "classifier": "classifier"}
        groups[key.get(top, "cnn")].append(p)
    groups = {k: v for k, v in groups.items() if v}
    rows = []
    for step in range(1, steps + 1):
        batch = next(real)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch["image"])
        loss = smoke_loss(out, batch)
        loss.backward()
        if step in record:
            before = {k: [p.detach().clone() for p in v] for k, v in groups.items()}
            row = {
                "step": step,
                "loss": float(loss.detach()),
                "gamma": float(model.transformer.gamma.detach()),
                "gamma_grad": float(model.transformer.gamma.grad),
                "grad_rms": {k: rms([p.grad for p in v]) for k, v in groups.items()},
            }
        opt.step()
        if step in record:
            row["relative_update"] = {
                k: rms([p.detach() - b for p, b in zip(v, before[k], strict=True)])
                / rms([p.detach() for p in v])
                for k, v in groups.items()
            }
            rows.append(row)
        opt.zero_grad(set_to_none=True)
    return {"arch": arch, "gamma_init": gamma_init, "steps": rows}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--json", default="docs/evidence/m3_model_profile.json")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--trace-steps", type=int, default=200)
    p.add_argument("--trace-gamma", type=float, nargs="*", default=[0.0])
    args = p.parse_args()
    assert torch.cuda.is_available(), "profiling needs the CUDA GPU"

    seed_everything(42)
    datasets = build_datasets(PreprocessConfig())
    loader = build_loaders({"train": datasets["train"]}, args.batch_size, num_workers=2)["train"]
    real = batches(loader)
    next(real)  # start the workers before timing

    report = {
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "precision": "bf16 autocast, fp32 weights, AdamW",
        "batch_size": args.batch_size,
        "measured_steps": args.steps,
        "train_slices": len(datasets["train"]),
        "validation_slices": len(datasets["validation"]),
        "benchmark": [],
        "gradient_flow": [],
    }
    for arch in ARCHITECTURES:
        r = benchmark(arch, real, args.batch_size, warmup=10, steps=args.steps)
        report["benchmark"].append(r)
        print(
            f"{arch} {r['params']:>10,} params"
            f" | train {r['train_step_ms_synthetic']['median']:6.1f} ms synth,"
            f" {r['train_step_ms_real']['median']:6.1f} ms real"
            f" ({r['train_img_per_s_real']:5.0f} img/s) | eval {r['eval_step_ms']:5.1f} ms"
            f" | peak {r['peak_allocated_gib']:.2f} GiB alloc"
        )
        torch.cuda.empty_cache()

    record = {1, 2, 3, 5, 10, 20, 50, 100, 150, args.trace_steps}
    for arch in ("A3", "A4", "A5"):
        for gamma in args.trace_gamma:
            t = gradient_trace(arch, gamma, real, args.trace_steps, record)
            report["gradient_flow"].append(t)
            first, last = t["steps"][0], t["steps"][-1]
            print(
                f"{arch} gamma0={gamma}: gamma {first['gamma']:.2e}->{last['gamma']:.2e};"
                f" branch grad rms {first['grad_rms']['transformer_branch']:.2e}"
                f"->{last['grad_rms']['transformer_branch']:.2e};"
                f" branch rel. update {first['relative_update']['transformer_branch']:.2e}"
                f"->{last['relative_update']['transformer_branch']:.2e}"
                f" (cnn {last['relative_update']['cnn']:.2e})"
            )
            torch.cuda.empty_cache()

    Path(args.json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("saved", args.json)


if __name__ == "__main__":
    main()
