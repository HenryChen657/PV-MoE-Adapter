"""Build the chronological 8:1:1 main-task windows from the clean Taihu CSV."""

import numpy as np
import pandas as pd

from .data import CONTEXT as CTX, HORIZON
from .io import make_output, save_json, sha256

STRIDES = {"train": 16, "validation": 64, "test": 64}
TEST_END = pd.Timestamp("2026-09-09 16:00:00")
GRID = pd.date_range("2021-01-01 00:00:00", TEST_END, freq="4h")


def fill_context(values: np.ndarray, fallback: float) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(values)
    if valid.sum() < 1:
        return np.full(values.shape, fallback, dtype=np.float32), valid
    index = np.arange(len(values))
    return np.interp(index, index[valid], values[valid]).astype(np.float32), valid


def make_task(groups, variables, include_stations, raw_lookup, z_lookup, stats,
              split, train_end, validation_end):
    xs, xms, xraws, ys, yms, stations, starts, targets, scales = ([] for _ in range(9))
    width = CTX + HORIZON
    for station in include_stations:
        frame = groups[station]
        dates = frame.index.to_numpy(dtype="datetime64[ns]")
        raw, z = raw_lookup[station], z_lookup[station]
        mean, sd = stats[station]
        for s in range(0, len(frame) - width + 1, STRIDES[split]):
            future_start = pd.Timestamp(dates[s + CTX])
            future_end = pd.Timestamp(dates[s + width - 1])
            if split == "train":
                keep = future_end <= train_end
            elif split == "validation":
                keep = future_start > train_end and future_end <= validation_end
            else:
                keep = future_start > validation_end and future_end <= TEST_END
            if not keep:
                continue
            cr, cz = raw[s:s + CTX], z[s:s + CTX]
            fy = z[s + CTX:s + width]
            context_valid = np.isfinite(cr).mean(axis=0) >= 0.70
            future_valid = np.isfinite(fy).mean(axis=0) >= 0.70
            effective = context_valid & future_valid
            if not effective.any():
                continue
            fx, fm, fr = [], [], []
            for c in range(len(variables)):
                fill_z, mask = fill_context(cz[:, c], 0.0)
                fill_r, _ = fill_context(cr[:, c], float(mean[c]))
                if not context_valid[c]:
                    fill_z[:] = 0.0
                    fill_r[:] = mean[c]
                    mask[:] = False
                fx.append(fill_z); fm.append(mask); fr.append(fill_r)
            xs.append(np.stack(fx)); xms.append(np.stack(fm)); xraws.append(np.stack(fr))
            ys.append(np.nan_to_num(fy, nan=0.0).T.astype(np.float32))
            yms.append(np.isfinite(fy).T & effective[:, None])
            stations.append(station); starts.append(s)
            targets.append(dates[s + CTX:s + width]); scales.append(np.stack([mean, sd]))
    if not xs:
        raise RuntimeError(f"no samples for {split} with vars {variables}")
    return {"x": np.stack(xs), "xm": np.stack(xms), "xraw": np.stack(xraws),
            "y": np.stack(ys), "ym": np.stack(yms), "station": np.asarray(stations),
            "start": np.asarray(starts, np.int32), "dates": np.stack(targets),
            "stats": np.stack(scales)}


def prepare(args, config):
    if sha256(args.input) != config["data"]["clean_csv_sha256"]:
        raise ValueError("The clean input CSV differs from the paper archive.")
    variables = config["data"]["input_indicators"]
    frame = pd.read_csv(args.input, parse_dates=["t4"])
    frame = frame.loc[(frame.t4 >= GRID[0]) & (frame.t4 <= TEST_END)]
    stations = sorted(frame["断面名称"].dropna().unique())
    groups = {
        name: group.sort_values("t4").set_index("t4").reindex(GRID)
        for name, group in frame.groupby("断面名称", sort=True)
    }
    train_end = GRID[int(np.floor(len(GRID) * .8)) - 1]
    validation_end = GRID[int(np.floor(len(GRID) * .9)) - 1]
    train_mask = GRID <= train_end
    raw_lookup, z_lookup, stats = {}, {}, {}
    for station, group in groups.items():
        values = group[variables].to_numpy(np.float64)
        fitting = values[train_mask]
        mean = np.zeros(len(variables), dtype=np.float64)
        sd = np.ones_like(mean)
        for col in range(len(variables)):
            observed = fitting[:, col]
            observed = observed[np.isfinite(observed)]
            if observed.size:
                mean[col] = observed.mean()
                spread = observed.std()
                sd[col] = spread if np.isfinite(spread) and spread >= 1e-9 else 1.
        raw_lookup[station] = group[variables].to_numpy(np.float32)
        z_lookup[station] = ((values - mean) / sd).astype(np.float32)
        stats[station] = (mean.astype(np.float32), sd.astype(np.float32))
    output = make_output(args.out)
    counts = {}
    included = config["data"].get("included_stations")
    for split, filename in config["data"]["files"].items():
        result = make_task(groups, variables, stations, raw_lookup, z_lookup, stats,
                           split, train_end, validation_end)
        if included is not None:
            indices = np.flatnonzero(np.isin(result["station"], included))
            result = {key: values[indices] for key, values in result.items()}
            result["source_row"] = indices
        np.savez_compressed(output / filename, **result)
        counts[split] = len(result["station"])
    save_json(output / "manifest.json", {
        "context": CTX, "horizon": HORIZON, "stride": STRIDES, "counts": counts,
        "train_end": str(train_end), "validation_end": str(validation_end), "test_end": str(TEST_END),
        "main_variables": variables, "stations": included or stations,
    })
    print(counts)
