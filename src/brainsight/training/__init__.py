"""Training infrastructure (M4). Typical use::

from brainsight.training import TrainConfig, train, load_checkpoint
summary = train(TrainConfig.load("configs/train/m5_main.toml", arch="A4", seed=42), "runs/x")
model, ckpt = load_checkpoint("runs/x/best.pt")   # eval mode; ckpt["preprocess"] for inference

CLI: ``python -m brainsight.training run|queue|status`` (see ``__main__.py``).
"""

from brainsight.training.engine import (
    EarlyStopping,
    NonFiniteLossError,
    TrainConfig,
    evaluate,
    load_checkpoint,
    read_metrics,
    runs_dir,
    train,
    train_one_epoch,
)
from brainsight.training.losses import soft_dice_loss, training_loss
from brainsight.training.metrics import (
    classification_metrics,
    confusion_counts,
    segmentation_metrics,
)

__all__ = [
    "EarlyStopping",
    "NonFiniteLossError",
    "TrainConfig",
    "classification_metrics",
    "confusion_counts",
    "evaluate",
    "load_checkpoint",
    "read_metrics",
    "runs_dir",
    "segmentation_metrics",
    "soft_dice_loss",
    "train",
    "train_one_epoch",
    "training_loss",
]
