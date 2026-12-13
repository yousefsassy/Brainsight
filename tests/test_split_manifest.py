"""The frozen patient partition must stay byte-identical to the Deliverable 2 notebook output."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np

MANIFEST = Path(__file__).resolve().parents[1] / "configs" / "splits" / "lgg_patient_split_v1.json"
# Recorded in the notebook (cell 26 output) as "Split manifest SHA-256".
NOTEBOOK_MANIFEST_SHA256 = "1ced0557692f274305bb1d7a898958249ce6a59df9625a054baae6b0899df073"
NOTEBOOK_DATASET_SHA256 = "915dfeba2cd581b2c2431bd6be9014a1eb8f5d41a52d072e3a9e868fea17ccd2"
PATIENT_ID = re.compile(r"TCGA_[A-Z]{2}_[A-Z0-9]{4}_\d{8}")


def load():
    raw = MANIFEST.read_bytes()
    return raw, json.loads(raw)


def test_manifest_is_byte_identical_to_notebook_record():
    raw, _ = load()
    assert hashlib.sha256(raw).hexdigest() == NOTEBOOK_MANIFEST_SHA256


def test_partition_sizes_and_disjointness():
    _, manifest = load()
    splits = {name: set(ids) for name, ids in manifest["patients"].items()}
    assert {name: len(ids) for name, ids in splits.items()} == {
        "train": 77,
        "validation": 17,
        "test": 16,
    }
    assert splits["train"].isdisjoint(splits["validation"])
    assert splits["train"].isdisjoint(splits["test"])
    assert splits["validation"].isdisjoint(splits["test"])
    all_ids = set().union(*splits.values())
    assert len(all_ids) == 110
    assert all(PATIENT_ID.fullmatch(patient) for patient in all_ids)
    assert manifest["seed"] == 42
    assert manifest["dataset_sha256"] == NOTEBOOK_DATASET_SHA256


def test_notebook_allocation_rederives_the_frozen_split():
    """Re-run the notebook's allocation (cell 26) to detect NumPy random-stream changes."""
    _, manifest = load()
    ids = np.array(sorted(p for group in manifest["patients"].values() for p in group))
    targets = len(ids) * np.array(manifest["target_fractions"])
    counts = np.floor(targets).astype(int)
    for index in np.argsort(-(targets - counts), kind="stable")[: len(ids) - counts.sum()]:
        counts[index] += 1
    shuffled = np.random.default_rng(manifest["seed"]).permutation(ids)
    groups = np.split(shuffled, np.cumsum(counts)[:-1])
    names = ("train", "validation", "test")
    derived = {name: sorted(g.tolist()) for name, g in zip(names, groups, strict=True)}
    assert derived == manifest["patients"]
