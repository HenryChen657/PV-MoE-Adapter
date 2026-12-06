"""Taihu windows, history features and minibatches."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import torch

from .history_descriptors import apply_t_normalizer, compute_descriptors, fit_t_normalizer

CONTEXT, HORIZON = 256, 64
WINDOW_FIELDS = ("xraw", "xm", "y", "ym", "stats", "station", "start")


def read_windows(path: Path, indices: list[int] | None = None) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in WINDOW_FIELDS}
    if indices is not None:
        arrays = {k: v[indices] for k, v in arrays.items()}
    count = len(arrays["station"])
    shapes = {"xraw": (count, 9, CONTEXT), "xm": (count, 9, CONTEXT),
              "y": (count, 9, HORIZON), "ym": (count, 9, HORIZON), "stats": (count, 2, 9),
              "station": (count,), "start": (count,)}
    if not count or any(arrays[k].shape != v for k, v in shapes.items()):
        raise ValueError("Expected nonempty 9-indicator Taihu windows with 256 history and 64 targets.")
    if arrays["xm"].dtype != np.bool_ or arrays["ym"].dtype != np.bool_:
        raise ValueError("xm and ym must be boolean masks.")
    if (not np.isfinite(arrays["xraw"]).all() or not np.isfinite(arrays["stats"]).all()
            or np.any(arrays["stats"][:, 1] <= 0) or not np.isfinite(arrays["y"][arrays["ym"]]).all()):
        raise ValueError("Invalid values in history, training normalization statistics or scored labels.")
    arrays["means"], arrays["scales"] = arrays["stats"][:, 0], arrays["stats"][:, 1]
    return arrays


def fit_history(train: dict) -> tuple[dict, dict]:
    features = compute_descriptors(train["xraw"], train["xm"], train["scales"])
    normalizer = fit_t_normalizer(features["T_raw"], features["T_valid"])
    return features, normalizer


def make_records(arrays: dict, normalizer: dict, features: dict | None = None) -> list[dict]:
    if features is None:
        features = compute_descriptors(arrays["xraw"], arrays["xm"], arrays["scales"])
    values = apply_t_normalizer(features["T_raw"], features["T_valid"], normalizer)
    t = np.concatenate((values, features["T_valid"].astype(np.float32)), axis=-1)
    return _records(arrays, features["Q"], t)


def _records(arrays: dict[str, np.ndarray], q: np.ndarray, t: np.ndarray) -> list[dict[str, Any]]:
    count = len(arrays["station"])
    output = []
    for row in range(count):
        included = np.flatnonzero(arrays["xm"][row].any(axis=-1))
        scored = np.flatnonzero(arrays["ym"][row].any(axis=-1))
        if np.setdiff1d(scored, included).size:
            raise ValueError(f"a scored variable has no observed history at group {row}")
        if not included.size:
            raise ValueError(f"group {row} has no observed history")
        target_mask = arrays["ym"][row, included].astype(bool, copy=False)
        if not target_mask.any():
            raise ValueError(f"group {row} has no valid target")
        context = arrays["xraw"][row, included].astype(np.float32, copy=False)
        if not np.isfinite(context).all():
            raise FloatingPointError(f"filled context is nonfinite at group {row}")
        output.append({
            "source_index": row,
            "station": str(arrays["station"][row]),
            "start": int(arrays["start"][row]),
            "included": included.astype(np.int64),
            "context": context,
            "target_z": arrays["y"][row, included].astype(np.float32, copy=False),
            "target_mask": target_mask,
            "means": arrays["means"][row, included].astype(np.float32, copy=False),
            "scales": arrays["scales"][row, included].astype(np.float32, copy=False),
            "q": q[row, included].astype(np.float32, copy=False),
            "t": t[row, included].astype(np.float32, copy=False),
        })
    return output


def collate_groups(records: list[dict[str, Any]], indexes: list[int], device: torch.device) -> dict[str, Any]:
    contexts, targets, masks, means, scales, qs, ts = [], [], [], [], [], [], []
    group_ids, row_to_group, row_slices, cursor = [], [], [], 0
    for group_index, record_index in enumerate(indexes):
        record = records[record_index]
        count = len(record["included"])
        contexts.append(record["context"])
        targets.append(record["target_z"])
        masks.append(record["target_mask"])
        means.append(record["means"])
        scales.append(record["scales"])
        qs.append(record["q"])
        ts.append(record["t"])
        group_ids.extend([group_index] * count)
        row_to_group.extend([group_index] * count)
        row_slices.append((cursor, cursor + count))
        cursor += count
    batch = {
        "context": torch.as_tensor(np.concatenate(contexts), dtype=torch.float32, device=device),
        "target_z": torch.as_tensor(np.concatenate(targets), dtype=torch.float32, device=device),
        "target_mask": torch.as_tensor(np.concatenate(masks), dtype=torch.bool, device=device),
        "means": torch.as_tensor(np.concatenate(means), dtype=torch.float32, device=device),
        "scales": torch.as_tensor(np.concatenate(scales), dtype=torch.float32, device=device),
        "q": torch.as_tensor(np.concatenate(qs), dtype=torch.float32, device=device),
        "t": torch.as_tensor(np.concatenate(ts), dtype=torch.float32, device=device),
        "group_ids": torch.as_tensor(group_ids, dtype=torch.long, device=device),
        "row_to_group": torch.as_tensor(row_to_group, dtype=torch.long, device=device),
        "row_slices": row_slices,
        "record_indexes": list(indexes),
        "num_groups": len(indexes),
    }
    if batch["context"].ndim != 2 or batch["context"].shape[-1] != CONTEXT:
        raise ValueError("collated Chronos contexts must have shape [rows,256]")
    if not torch.equal(batch["group_ids"], batch["row_to_group"]):
        raise ValueError("peer grouping and loss grouping differ")
    return batch
