"""Load the pinned Chronos-2 backbone and run the paper adapter."""

from pathlib import Path

import numpy as np
import torch

from .adapter import attach_adapter
from .data import HORIZON, collate_groups
from .scope import configure_trainable_scope


def load_model(config, device, *, backbone_path=None):
    from chronos import Chronos2Pipeline

    ref = config["backbone_id"] if backbone_path is None else str(backbone_path)
    options = {"revision": config["backbone_revision"]} if backbone_path is None else {"local_files_only": True}
    pipeline = Chronos2Pipeline.from_pretrained(
        ref, device_map=str(device), torch_dtype=torch.float32, **options
    )
    model = pipeline.model
    frozen_count = sum(p.numel() for p in model.parameters())
    if frozen_count != config["frozen_parameters"]:
        raise ValueError(f"Backbone count {frozen_count} differs from the paper configuration.")
    model.eval()
    adapter, _hooks = attach_adapter(model, **config["adapter"])
    scope = configure_trainable_scope(model, adapter)
    if scope["trainable_parameter_count"] != config["trainable_parameters"]:
        raise ValueError("Adapter parameter count differs from the paper configuration.")
    return model, adapter


def quantile_index(model, q=0.5):
    levels = np.asarray(model.chronos_config.quantiles)
    matches = np.flatnonzero(np.isclose(levels, q, atol=1e-6, rtol=0))
    if len(matches) != 1:
        raise ValueError(f"Expected one output quantile at level {q}.")
    return int(matches[0])


def predict_batch_z(model, adapter, batch, q50_index):
    adapter.set_history_features(batch["q"], batch["t"])
    output = model(context=batch["context"], group_ids=batch["group_ids"], num_output_patches=4)
    median = output.quantile_preds[:, q50_index, :HORIZON].float()
    return (median - batch["means"][:, None]) / batch["scales"][:, None]


@torch.inference_mode()
def predict_windows(model, adapter, records, shape, batch_size=8):
    model.eval()
    device = next(model.parameters()).device
    q50 = quantile_index(model)
    prediction = np.zeros(shape, dtype=np.float32)
    for first in range(0, len(records), batch_size):
        indices = list(range(first, min(first + batch_size, len(records))))
        batch = collate_groups(records, indices, device)
        values = predict_batch_z(model, adapter, batch, q50).cpu().numpy()
        for index, (left, right) in zip(indices, batch["row_slices"], strict=True):
            prediction[index, records[index]["included"]] = values[left:right]
    return prediction


def read_adapter(model, adapter, path: Path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "adapter" not in payload:
        raise ValueError("The checkpoint must contain an adapter state dictionary.")
    adapter.load_state_dict(payload["adapter"], strict=True)
    model.eval()
    return payload

