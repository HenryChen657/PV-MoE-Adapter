# PV-MoE-Adapter

PV-MoE-Adapter is a peer-guided, view-specific mixture-of-experts adapter for multivariate water-quality forecasting. It freezes the [Chronos-2 backbone](https://huggingface.co/amazon/chronos-2), uses encoder blocks 3 and 7 to construct expert views, and injects the residual at block 7. Reliability-aware peer aggregation uses indicators from the same station window. A learned Top-2 router combines view-specific experts alongside a shared branch. The model has **2,034,693 trainable adapter parameters** and **119,477,664 frozen backbone parameters**.

## Installation

Use Python 3.10 or later. Run these commands from the repository root in a virtual environment.

```bash
python -m pip install -e .
python -m pv_moe_adapter smoke
```

The smoke check uses synthetic inputs, downloads the configured Chronos-2 revision, and verifies the initialized adapter's forward pass. To reuse a local copy of that revision, pass `--backbone /path/to/chronos-2-snapshot` after the subcommand. CUDA training requires a compatible PyTorch build and NVIDIA driver.

## Three-station Taihu dataset

The three-station protocol uses four-hourly windows with 256 historical steps and 64 forecast steps. This repository provides the configuration and data manifest. The NPZ archives are obtained separately. See the [data instructions](data/README.md) for the required files and how to regenerate them from the matching cleaned source table.

| Station | Training windows | Validation windows | Historical test windows |
| --- | ---: | ---: | ---: |
| S2 · Zhushegang Mouth | 559 | 18 | 18 |
| S3 · Xuhuxin | 458 | 18 | 18 |
| S4 · National Highway 312 Bridge | 451 | 18 | 18 |
| **Total** | **1,468** | **54** | **54** |

The model uses nine indicator channels as inputs. The historical test summary averages scores across the 18 combinations of three stations and six paper indicators (water temperature, total phosphorus, total nitrogen, electrical conductivity, permanganate index, and pH). See the [data dictionary](data/README.md) for the arrays, validation subsets, and checksums.

## Train and evaluate

Place the authorized three-station NPZ archives in `data/taihu_three_station/` as described in the [data instructions](data/README.md).

```bash
python -m pv_moe_adapter train --data data/taihu_three_station --seed 20261015 --device cuda --out runs/seed-20261015
python -m pv_moe_adapter evaluate --data data/taihu_three_station --checkpoint runs/seed-20261015/best.pt --split test --device cuda --out results/seed-20261015
```

Use `--device cpu` for CPU execution. Training uses AdamW at a learning rate of `3e-4`, eight station windows per update, and a masked, group-balanced loss on the median forecast. The default configuration uses 184 updates and selects the checkpoint by development nMAE at initialization and after the final update. The supported seeds are `20261015`, `20261016`, and `20261017`. Use a fresh output directory per run.

Evaluation writes `predictions.npz` and `scores.json`. For each station–indicator cell, nMAE and nMSE use observations and predictions normalized by the archived training split statistics. R² uses `1 − SSE/SST`. All three metrics use the observation mask, and the macro summary gives equal weight to cells with defined scores.

## Paper protocol

[`configs/taihu_811.json`](configs/taihu_811.json) records the full chronological 8:1:1 recipe, with 6,458 training windows, 225 validation windows, 189 historical test windows, and 808 optimizer updates per seed. It requires the corresponding full experiment archive. The three-station dataset supports independent runs on a smaller split and yields scope-specific metrics.

With access to the archived, cleaned four-hour source CSV, regenerate either set of windows with the corresponding config. The program checks the input checksum before preprocessing.

```bash
python -m pv_moe_adapter --config configs/taihu_811.json prepare --input /path/to/cleaned-taihu.csv --out data/taihu_full
```

## Code layout

| Path | Contents |
| --- | --- |
| `pv_moe_adapter/adapter.py`, `peer.py`, `views.py`, `routers.py` | Adapter, peer aggregation, expert views, and routing |
| `pv_moe_adapter/model.py`, `scope.py` | Backbone loading, adapter attachment, and trainable parameter selection |
| `pv_moe_adapter/prepare.py`, `data.py`, `metrics.py` | Window preparation, batching, and metrics |
| `configs/` | Three-station and full paper protocols |
| `data/taihu_three_station/` | Data manifest and local destination for the three NPZ splits |

## License

The original PV-MoE-Adapter code and its software documentation are licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE). The license permits noncommercial research and reproduction, with additional permitted institutional uses defined in its terms. To use the software commercially beyond the permissions in the license, obtain separate permission from the copyright holders.

Required Notice: Copyright (c) 2026 PV-MoE-Adapter contributors.

The software license grants no rights to the water-quality measurements or to third-party model weights. The processed Taihu windows derive from measurements published by the [China National Environmental Monitoring Center](https://www.cnemc.cn/sssj/). Consult the [data documentation](data/README.md) and the original provider's terms for data use and redistribution. The separately downloaded [Chronos-2 weights](https://huggingface.co/amazon/chronos-2) are distributed by their provider under Apache-2.0.
