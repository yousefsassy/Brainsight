## 6. Deep learning architecture design

All five networks are instances of one class, `BrainSightUNet` (`src/brainsight/models/network.py`), built by
`build_model("A1"…"A5")`. A configuration flag switches each added component on, so A2–A5 contain exactly A1's
weights plus their own components (`gates.*`, `transformer.*`, `classifier.*`; enforced by the test suite). Every
weight is randomly initialized (PyTorch defaults; position embedding $\mathcal{N}(0, 0.02^2)$ truncated). No
pretrained component exists in any segmentation model.

| | Attention gates | Transformer bottleneck | Classification head |
|---|:-:|:-:|:-:|
| **A1** Standard U-Net | – | – | – |
| **A2** Attention U-Net | ✓ | – | – |
| **A3** U-Net + Transformer bottleneck | – | ✓ | – |
| **A4** Hybrid Transformer Attention U-Net | ✓ | ✓ | – |
| **A5** Multi-task Hybrid U-Net | ✓ | ✓ | ✓ |

A3 is deliberately not called "TransUNet": TransUNet [8] uses a pretrained ViT encoder over CNN features, whereas
A3 adds two randomly initialized Transformer layers at the U-Net bottleneck only.

The cell below builds the five models on the CPU and traces one forward pass of a zero tensor with forward hooks.
Every tensor shape in the diagrams and tables of this section comes from this trace, not from hand-written values.

```python
import inspect

from brainsight.models import build_model, count_parameters
from brainsight.models.blocks import (
    AttentionGate,
    ClassificationHead,
    DoubleConv,
    TransformerBottleneck,
)

models = {a: build_model(a).eval() for a in nb.ARCHS}
STAGES = ("enc1", "enc2", "enc3", "enc4", "bottleneck", "dec4", "dec3", "dec2", "dec1", "output")


def trace(model):
    """Output shape (without batch) of every hooked module, in forward-call order."""
    calls, hooks = [], []
    named = dict(model.named_modules())
    watch = [*STAGES, "pool", "up4", "up3", "up2", "up1"]
    if model.gates is not None:
        watch += [f"gates.{i}" for i in range(4)]
    if model.transformer is not None:
        watch += [
            "transformer.proj_in",
            "transformer.encoder",
            "transformer.proj_out",
            "transformer",
        ]
    if model.classifier is not None:
        watch += ["classifier"]
    for name in watch:

        def hook(mod, inp, out, name=name):
            out = out[1] if isinstance(out, tuple) else out  # attention gate → α map
            calls.append((name, tuple(out.shape[1:])))

        hooks.append(named[name].register_forward_hook(hook))
    out = model(torch.zeros(1, 3, 256, 256), return_attention=model.gates is not None)
    for h in hooks:
        h.remove()
    return calls, out


traces = {a: trace(m) for a, m in models.items()}
shapes = {
    a: {"input": (3, 256, 256), **{n: s for n, s in calls if n in STAGES}}
    for a, (calls, _) in traces.items()
}
print(
    "Output logits:",
    tuple(traces["A1"][1].seg_logits.shape),
    "| A5 slice logit:",
    tuple(traces["A5"][1].cls_logits.shape),
)
```

<!-- cell -->

### 6.1 The common U-Net encoder–decoder

The U-Net [4] is an encoder–decoder with skip connections. The **encoder** repeatedly applies a `DoubleConv` block
and a 2 × 2 max-pool, halving the resolution and doubling the channels (32 → 64 → 128 → 256), so deeper features see
larger context but lose spatial precision. The **bottleneck** (512 channels at 16 × 16) has the largest receptive
field. The **decoder** restores resolution with 2 × 2 transposed convolutions (stride 2); at each level the
up-sampled decoder feature is **concatenated** with the encoder feature of the same resolution (*skip connection*),
which carries back fine boundary detail lost by pooling. A final 1 × 1 convolution maps 32 channels to one logit
per pixel.

**DoubleConv** = two repetitions of 3 × 3 convolution (padding 1, no bias) → batch normalization [16] → ReLU:

$$\mathrm{DoubleConv}(x) = \mathrm{ReLU}\big(\mathrm{BN}(W_2 * \mathrm{ReLU}(\mathrm{BN}(W_1 * x)))\big)$$

The bias is omitted because batch normalization subtracts the channel mean, which would cancel it. Two stacked
3 × 3 convolutions see a 5 × 5 neighbourhood with fewer parameters than one 5 × 5 convolution and add a second
non-linearity. Implementation (verbatim from our module):

```python
print(inspect.getsource(DoubleConv))
```

<!-- cell -->

**Output.** The network returns raw logits $z_{ij}$; no sigmoid is applied inside the model (the loss applies it in
a numerically stable form). At inference the probability map and the binary mask are

$$\hat{p}_{ij} = \sigma(z_{ij}) = \frac{1}{1 + e^{-z_{ij}}}, \qquad \hat{y}_{ij} = \mathbb{1}\left[\hat{p}_{ij} > 0.5\right].$$

The complete tensor flow of the largest model (A5), in forward-call order:

```python
DESCRIBE = {
    "enc1": "DoubleConv 3→32",
    "enc2": "DoubleConv 32→64",
    "enc3": "DoubleConv 64→128",
    "enc4": "DoubleConv 128→256",
    "pool": "MaxPool 2×2",
    "bottleneck": "DoubleConv 256→512",
    "transformer.proj_in": "Conv 1×1 512→256",
    "transformer.encoder": "flatten + P, 2 encoder layers, LayerNorm (tokens × dim)",
    "transformer.proj_out": "Conv 1×1 256→512 (before × γ)",
    "transformer": "fusion z = c + γ·proj_out(t)",
    "gates.3": "attention gate α (skip 256 ch, gating z)",
    "gates.2": "attention gate α (skip 128 ch, gating dec4)",
    "gates.1": "attention gate α (skip 64 ch, gating dec3)",
    "gates.0": "attention gate α (skip 32 ch, gating dec2)",
    "up4": "ConvTranspose 2×2 512→256",
    "dec4": "concat(up4, skip4) 512 → DoubleConv →256",
    "up3": "ConvTranspose 2×2 256→128",
    "dec3": "concat 256 → DoubleConv →128",
    "up2": "ConvTranspose 2×2 128→64",
    "dec2": "concat 128 → DoubleConv →64",
    "up1": "ConvTranspose 2×2 64→32",
    "dec1": "concat 64 → DoubleConv →32",
    "classifier": "GAP → FC 512→128 → ReLU → Dropout → FC 128→1",
    "output": "Conv 1×1 32→1 (logits)",
}
flow = [
    {
        "Step": i,
        "Module": "input",
        "Operation": "MRI slice (3 channels)",
        "Output shape": "3×256×256",
    }
]
for i, (name, shp) in enumerate(traces["A5"][0], start=1):
    flow.append(
        {
            "Step": i,
            "Module": name,
            "Operation": DESCRIBE[name],
            "Output shape": "×".join(map(str, shp)),
        }
    )
nb.show(pd.DataFrame(flow), "A5 forward pass traced with hooks (batch dimension omitted)")
```

<!-- cell -->

### 6.2 A1 — Standard U-Net

A1 is the backbone alone, identical in widths and module names to the Deliverable 2 U-Net (7,763,041 parameters,
test-enforced). It is the reference for every contrast.

```python
nb.unet_diagram("A1", shapes["A1"], gates=False, transformer=False, head=False)
```

<!-- cell -->

### 6.3 A2 — Attention U-Net

A2 inserts an **additive attention gate** [5] on each of the four skip connections. A plain skip connection passes
every encoder feature to the decoder, including features of background structures that resemble the target. A gate
computes a coefficient $\alpha_{ij} \in [0,1]$ per pixel from two inputs: the skip feature $x$ (fine, $C$ channels,
$H \times W$) and the gating signal $g$, the decoder feature one level **coarser** ($2C$ channels, $H/2 \times W/2$),
which carries more context about what is being segmented (D-013). With $F_{int} = C/2$:

$$q = \mathrm{ReLU}\big(\theta_x * x + \phi_g * g + b_g\big), \qquad
\alpha = \mathrm{Up}_{\text{bilinear}}\big(\sigma(\psi * q + b_\psi)\big), \qquad \hat{x} = x \odot \alpha .$$

$\theta_x$ is a 2 × 2 convolution with stride 2 and no bias (it brings $x$ to the gating resolution and sees every
skip pixel, as in the paper's implementation; D-018), $\phi_g$ and $\psi$ are 1 × 1 convolutions, and $\psi$ outputs
one channel. Bilinear up-sampling is a convex combination, so $\alpha$ stays in $[0,1]$. The gated feature
$\hat{x}$ replaces $x$ in the concatenation; nothing else changes. The gates add 261,604 parameters (+3.4 %).

```python
print(inspect.getsource(AttentionGate))
gate = models["A2"].gates[3]
x, g = torch.randn(1, 256, 32, 32), torch.randn(1, 512, 16, 16)
gated, alpha = gate(x, g)
print(
    f"skip {tuple(x.shape)} + gating {tuple(g.shape)} → α {tuple(alpha.shape)}, "
    f"α in [{alpha.min():.3f}, {alpha.max():.3f}], gated skip {tuple(gated.shape)}"
)
```

<!-- cell -->

```python
nb.attention_gate_diagram()
nb.unet_diagram("A2", shapes["A2"], gates=True, transformer=False, head=False)
```

<!-- cell -->

### 6.4 A3 — U-Net with a Transformer bottleneck

A convolution mixes information only within its kernel. Self-attention lets every position exchange information
with every other in one step, which may help relate distant parts of a large or irregular abnormality. A3 applies
it where it is cheapest: at the 16 × 16 bottleneck.

**Tokenization.** The bottleneck feature $c \in \mathbb{R}^{512\times16\times16}$ is projected by a 1 × 1 convolution
to 256 channels and flattened: each of the $N = 16 \cdot 16 = 256$ spatial positions becomes one **token** of
dimension $d = 256$, giving $T \in \mathbb{R}^{256\times256}$. Tokens are positions within one slice; attention never
mixes different slices of a batch (verified by the test suite).

**Positional embedding.** Self-attention is permutation-invariant, so the position of each token is added as a
learned vector, as in the Vision Transformer [7]: $T_0 = T + P$ with $P \in \mathbb{R}^{256\times256}$ trained from a small random start. This fixes
the input size at 256 × 256, which the application therefore enforces.

**Multi-head self-attention** [6]. For each head $h = 1..8$ (head dimension $d_k = 256/8 = 32$), learned
projections produce **queries**, **keys** and **values**: a token's query describes what it is looking for, the
keys describe what each token offers, and the values carry the information that is passed on:

$$Q_h = T W_h^{Q},\quad K_h = T W_h^{K},\quad V_h = T W_h^{V},\qquad
\mathrm{head}_h = \mathrm{softmax}\!\left(\frac{Q_h K_h^{\top}}{\sqrt{d_k}}\right) V_h ,$$

$$\mathrm{MHSA}(T) = \big[\mathrm{head}_1;\dots;\mathrm{head}_8\big]\,W^{O}.$$

Row $i$ of the softmax matrix is a probability distribution saying how much token $i$ draws from every other token;
the $\sqrt{d_k}$ scaling keeps the dot products in a range where the softmax is not saturated.

**Encoder layer (pre-norm) and feed-forward network.** Each of the two layers applies layer normalization [17]
*before* each sub-block and adds a residual connection around it (pre-norm, which trains more stably than post-norm
[18]); the feed-forward network is applied to each token separately:

$$U = T + \mathrm{MHSA}(\mathrm{LN}(T)), \qquad T' = U + \mathrm{FFN}(\mathrm{LN}(U)), \qquad
\mathrm{FFN}(u) = W_2\,\mathrm{GELU}(W_1 u + b_1) + b_2 ,$$

with $W_1: 256 \to 512$, $W_2: 512 \to 256$ and dropout 0.1. A final layer normalization follows the two layers.

**Residual fusion with $\gamma$ scaling.** The tokens are reshaped to $256\times16\times16$, projected back to 512
channels and added to the CNN feature through a learnable scalar $\gamma$, initialized to **0** (D-008, in the
spirit of ReZero [19]):

$$z = c + \gamma \cdot \mathrm{Conv}_{1\times1}\big(\mathrm{reshape}(\mathrm{LN}(T'_{2}))\big).$$

At initialization A3 therefore computes exactly what A1 computes; the Transformer branch only contributes to the
extent that training moves $\gamma$ away from zero. This makes any difference *learned* rather than imposed by
initialization, and makes $|\gamma|$ and the scaled branch norm interpretable after training (Section 10).

```python
print(inspect.getsource(TransformerBottleneck))
```

<!-- cell -->

The γ = 0 property, checked directly: A3 with the backbone weights of A1 reproduces A1's output exactly.

```python
a1, a3 = models["A1"], build_model("A3").eval()
a3.load_state_dict(a1.state_dict(), strict=False)  # backbone copied; Transformer keeps its own init
x = torch.randn(2, 3, 256, 256)
same = torch.equal(a1(x).seg_logits, a3(x).seg_logits)
print(
    f"γ = {a3.transformer.gamma.item():.1f}; A3 output identical to A1 with the same backbone: {same}"
)
assert same
nb.transformer_diagram()
nb.unet_diagram("A3", shapes["A3"], gates=False, transformer=True, head=False)
```

<!-- cell -->

### 6.5 A4 — Hybrid Transformer Attention U-Net

A4 is the professor-requested advanced model: the Transformer bottleneck of A3 **and** the attention gates of A2.
The deepest gate takes the fused bottleneck $z$ as its gating signal, so global context can, in principle, shape
which skip features reach the decoder. A4 completes the 2 × 2 design (gates × Transformer), which is what allows the
interaction contrast in Section 10.

```python
nb.unet_diagram("A4", shapes["A4"], gates=True, transformer=True, head=False)
```

<!-- cell -->

### 6.6 A5 — Multi-task Hybrid U-Net

A5 adds an **auxiliary classification head** to A4. It reads the fused bottleneck $z$:
global average pooling → Linear(512 → 128) → ReLU → Dropout(0.1) → Linear(128 → 1), producing one raw logit
$s$ per slice and $\hat{q} = \sigma(s)$, the probability that the slice contains annotated abnormality. The target is
1 if the (augmented) ground-truth mask has any foreground pixel. The head only **adds** a loss term (Section 7); it
never gates or rescales the segmentation output (changing its weights leaves the segmentation logits bit-identical;
test-enforced). Its gradient reaches the shared encoder and the Transformer, but not the decoder. The motivating idea
(H4) was that learning "is there an abnormality?" would regularize the shared representation and that the head
could serve as a second opinion ("double confirmation") for the mask.

```python
print(inspect.getsource(ClassificationHead))
nb.unet_diagram("A5", shapes["A5"], gates=True, transformer=True, head=True)
```

<!-- cell -->

### 6.7 Trainable parameters

Counted on the models built above (`count_parameters`), split by component:

```python
COMPONENTS = ("gates.", "transformer.", "classifier.")
rows = []
for a, m in models.items():
    by = {c: sum(p.numel() for n, p in m.named_parameters() if n.startswith(c)) for c in COMPONENTS}
    total = count_parameters(m)
    rows.append(
        {
            "Arch": a,
            "Name": nb.NAMES[a],
            "Backbone": f"{total - sum(by.values()):,}",
            "Attention gates": f"{by['gates.']:,}",
            "Transformer": f"{by['transformer.']:,}",
            "Classification head": f"{by['classifier.']:,}",
            "Total": f"{total:,}",
            "Δ vs A1": "–"
            if a == "A1"
            else f"+{100 * (total / count_parameters(models['A1']) - 1):.1f} %",
        }
    )
PARAMS = {a: count_parameters(m) for a, m in models.items()}
assert PARAMS["A1"] == 7_763_041  # Deliverable 2 U-Net, enforced by tests/test_models.py
nb.show(pd.DataFrame(rows), "Trainable parameters (computed from the models in this notebook)")
t = models["A3"].transformer
parts = {
    "two encoder layers": t.encoder.layers,
    "final LayerNorm": t.encoder.norm,
    "1×1 projections in/out": [t.proj_in, t.proj_out],
}
detail = {
    k: sum(p.numel() for mod in (v if isinstance(v, list) else [v]) for p in mod.parameters())
    for k, v in parts.items()
}
detail |= {"position embedding P": t.pos_embed.numel(), "γ": t.gamma.numel()}
print("Transformer bottleneck breakdown:", {k: f"{v:,}" for k, v in detail.items()})
```
