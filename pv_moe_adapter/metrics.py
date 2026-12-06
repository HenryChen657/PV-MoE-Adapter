"""Masked station-indicator metrics for the archived protocol."""

import numpy as np


def score_windows(prediction, arrays, config, *, paper_cells=False):
    target, mask, sites = (arrays[k] for k in ("y", "ym", "station"))
    if prediction.shape != target.shape or not np.isfinite(prediction[mask]).all():
        raise ValueError("Predictions and scored target points must be aligned and finite.")
    data = config["data"]
    columns = data["input_indicators"]
    stations = data["paper_stations"] if paper_cells else np.unique(sites)
    indicators = data["paper_indicators"] if paper_cells else columns
    cells = []
    metric_names = ("nMAE", "nMSE", "R2")
    for site in stations:
        rows = sites == site
        for indicator in indicators:
            col = columns.index(indicator)
            valid = mask[rows, col]
            y = target[rows, col][valid].astype(np.float64)
            if not y.size:
                continue
            error = prediction[rows, col][valid].astype(np.float64) - y
            mse = float(np.square(error).mean())
            variance = float(y.var())
            cells.append({
                "station": str(site), "indicator": indicator, "observations": int(y.size),
                "nMAE": float(np.abs(error).mean()), "nMSE": mse,
                "R2": 1 - mse / variance if variance else None,
            })
    if not cells or (paper_cells and len(cells) != len(stations) * len(indicators)):
        raise ValueError("No valid score or an incomplete configured station-indicator slice.")
    macro = {}
    for key in metric_names:
        values = [cell[key] for cell in cells if cell[key] is not None]
        macro[key] = float(np.mean(values)) if values else None
    return {"macro": macro, "station_indicator_scores": cells}

