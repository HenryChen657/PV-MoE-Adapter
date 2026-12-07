# PV-MoE-Adapter

The Pytorch implementation of PV-MoE-Adapter: A Peer-guided View-specific Mixture-of-Experts Adapter for Multivariate Water Quality Forecasting.

PV-MoE-Adapter freezes the [Chronos-2 backbone](https://huggingface.co/amazon/chronos-2). Encoder blocks 3 and 7 provide features for the expert views, and the adapter injects its residual at block 7. The adapter weights peer indicators by their reliability and similarity. A learned Top-2 router selects two of the four view-specific experts, and their weighted outputs are added to a shared residual branch. The adapter has **2,034,693 trainable parameters** and the frozen backbone has **119,477,664 parameters**.

## Model architecture

<p align="center"><img src="figures/model_architecture.png" width="1050" alt="PV-MoE-Adapter architecture showing the frozen Chronos-2 backbone, peer-guided aggregation, view-specific experts, and content-matching Top-2 routing"></p>

**Figure 1.** PV-MoE-Adapter architecture. The adapter reads features from Chronos-2 encoder blocks 3 and 7 and adds its residual at block 7.

## Dataset and evaluation

The paper reports results for **six stations and six water-quality indicators** in the Taihu region. Monitoring records are aligned to a four-hour grid. Each sample uses 256 historical steps to predict the next 64 steps. The historical split follows a chronological 8:1:1 protocol.

| Station | Training windows | Validation windows | Historical test windows | Three-station configuration |
| :--- | ---: | ---: | ---: | :---: |
| S1 · Jiangbian Sluice | 599 | 18 | 18 | — |
| S2 · Zhushegang Mouth | 559 | 18 | 18 | Included |
| S3 · Xuhuxin | 458 | 18 | 18 | Included |
| S4 · National Highway 312 Bridge | 451 | 18 | 18 | Included |
| S5 · Wangting Upstream | 443 | 10 | 18 | — |
| S6 · Qiandengpu Mouth | 561 | 19 | 18 | — |
| **Six-station subtotal** | **3,071** | **101** | **108** | **S2, S3, S4** |

The six reported indicators are **water temperature (WT, °C), total phosphorus (TP, mg/L), total nitrogen (TN, mg/L), electrical conductivity (EC, µS/cm), permanganate index (PI, mg/L), and pH**. The archived model inputs contain nine indicator channels. The paper tables summarize 36 selected station–indicator combinations from the historical test.

For each station and indicator, nMAE and nMSE use the standard deviation fitted on that series' training observations. The evaluation uses the same observed target mask across models and computes residual-based R² as `1 − SSE/SST`. Tables 2 and 3 average the corresponding metric equally over the six reporting stations.

### Data scope of this release

- The [three-station configuration](configs/taihu_3station.json) and [data manifest](data/taihu_three_station/manifest.json) cover S2, S3, and S4, with 1,468 training, 54 validation, and 54 historical test windows. These windows support an independent three-station run. The NPZ files must be obtained separately. See the [data instructions](data/README.md) for authorized inputs and the steps to regenerate the archives from the matching cleaned source table.
- The [full paper configuration](configs/taihu_811.json) uses the original archives of 6,458 training, 225 validation, and 189 historical test windows, with 808 optimizer updates per seed. The table above counts the six reporting stations within those archives. Full reproduction requires the matching full experiment archives.

## Baselines

The paper compares PV-MoE-Adapter with **13 baselines** across three families. The nine task-specific models were trained or adapted on Taihu. The four foundation models use released checkpoints in zero-shot mode for the main comparison. The links below point to upstream projects or checkpoints. The repository provides the PV-MoE-Adapter implementation and experiment configuration files. The baseline implementations and trained weights are obtained separately.

| # | Family | Model | Upstream code or checkpoint |
| ---: | :--- | :--- | :--- |
| 1 | Transformer | Autoformer | [thuml/Autoformer](https://github.com/thuml/Autoformer) |
| 2 | Transformer | iTransformer | [thuml/iTransformer](https://github.com/thuml/iTransformer) |
| 3 | Transformer | PatchTST | [yuqinie98/PatchTST](https://github.com/yuqinie98/PatchTST) |
| 4 | Transformer | FAiT | [AONE-NLP/FAiT](https://github.com/AONE-NLP/FAiT) |
| 5 | Linear and structured temporal | DLinear | [cure-lab/LTSF-Linear](https://github.com/cure-lab/LTSF-Linear) |
| 6 | Linear and structured temporal | LatentTSF | [Muyiiiii/LatentTSF](https://github.com/Muyiiiii/LatentTSF) |
| 7 | Linear and structured temporal | TimesNet | [thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library) |
| 8 | Linear and structured temporal | TimeMixer++ | [ICLR paper and resources](https://openreview.net/forum?id=1CLzLXSFNn) |
| 9 | Linear and structured temporal | XLinear | [Zaiwen/XLinear](https://github.com/Zaiwen/XLinear) |
| 10 | Foundation | Chronos-2 | [amazon/chronos-2](https://huggingface.co/amazon/chronos-2) |
| 11 | Foundation | Moirai-MoE-small | [Salesforce/moirai-moe-1.0-R-small](https://huggingface.co/Salesforce/moirai-moe-1.0-R-small) |
| 12 | Foundation | Time-MoE-50M | [Maple728/TimeMoE-50M](https://huggingface.co/Maple728/TimeMoE-50M) |
| 13 | Foundation | Timestral-123M | [mistralai/Timestral-123M](https://huggingface.co/mistralai/Timestral-123M) |

## Results

### Overall forecasting performance

PV-MoE-Adapter has the lowest nMAE on all six reported indicators. XLinear has the lowest pH nMSE, and DLinear has the highest pH R². The tables below give the six-station averages for all models. **Bold** indicates the best score in each column.

**Table 2. Water temperature, total phosphorus, and total nitrogen**

| Model | WT nMAE↓ | WT nMSE↓ | WT R²↑ | TP nMAE↓ | TP nMSE↓ | TP R²↑ | TN nMAE↓ | TN nMSE↓ | TN R²↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Autoformer | 0.46996 | 0.31172 | 0.5037 | 0.49631 | 1.12534 | -0.0287 | 0.40031 | 0.26621 | 0.2969 |
| iTransformer | 0.17386 | 0.05231 | 0.9165 | 0.40071 | 1.03704 | 0.2384 | 0.27675 | 0.14533 | 0.6049 |
| PatchTST | 0.17257 | 0.05042 | 0.9194 | 0.38675 | 1.00335 | 0.2595 | 0.26906 | 0.13966 | 0.6189 |
| FAiT | 0.15917 | 0.04361 | 0.9301 | 0.40734 | 1.01828 | 0.2274 | 0.27317 | 0.14423 | 0.6053 |
| DLinear | 0.20925 | 0.07162 | 0.8860 | 0.41106 | 1.00643 | 0.2462 | 0.29009 | 0.15286 | 0.5895 |
| LatentTSF | 0.20091 | 0.06563 | 0.8954 | 0.40893 | 1.00342 | 0.2381 | 0.29524 | 0.15740 | 0.5833 |
| TimesNet | 0.16174 | 0.04399 | 0.9299 | 0.41416 | 1.05088 | 0.1678 | 0.27694 | 0.14530 | 0.6047 |
| TimeMixer++ | 0.16576 | 0.04717 | 0.9245 | 0.39026 | 1.00417 | 0.2549 | 0.26978 | 0.14077 | 0.6155 |
| XLinear | 0.15959 | 0.04453 | 0.9287 | 0.40134 | 1.01369 | 0.2710 | 0.26442 | 0.13551 | 0.6226 |
| Chronos-2 | 0.14954 | 0.04240 | 0.9312 | 0.37443 | 0.99854 | 0.2032 | 0.27091 | 0.14677 | 0.5844 |
| Moirai-MoE | 0.14970 | 0.04422 | 0.9281 | 0.39913 | 1.07992 | 0.2523 | 0.27675 | 0.15784 | 0.5516 |
| Time-MoE | 0.15717 | 0.04809 | 0.9221 | 0.42231 | 1.03153 | 0.1847 | 0.29254 | 0.15652 | 0.5631 |
| Timestral | 0.15296 | 0.04627 | 0.9245 | 0.37791 | 0.99956 | 0.2081 | 0.26357 | 0.13558 | 0.6174 |
| PV-MoE-Adapter | **0.13613** | **0.03567** | **0.9422** | **0.35577** | **0.98064** | **0.2948** | **0.25546** | **0.13159** | **0.6256** |

**Table 3. Electrical conductivity, permanganate index, and pH**

| Model | EC nMAE↓ | EC nMSE↓ | EC R²↑ | PI nMAE↓ | PI nMSE↓ | PI R²↑ | pH nMAE↓ | pH nMSE↓ | pH R²↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Autoformer | 0.59961 | 0.62609 | 0.3533 | 0.50763 | 0.69415 | 0.0411 | 0.60367 | 0.65115 | -0.0749 |
| iTransformer | 0.39775 | 0.32874 | 0.6574 | 0.40071 | 0.56621 | 0.3213 | 0.46576 | 0.46684 | 0.2894 |
| PatchTST | 0.39392 | 0.32397 | 0.6615 | 0.39748 | 0.54773 | 0.3296 | 0.46365 | 0.45541 | 0.3106 |
| FAiT | 0.40361 | 0.32536 | 0.6563 | 0.40924 | 0.56951 | 0.3008 | 0.46248 | 0.45075 | 0.3230 |
| DLinear | 0.41493 | 0.33694 | 0.6456 | 0.39478 | 0.54041 | 0.3447 | 0.46644 | 0.45335 | **0.3345** |
| LatentTSF | 0.42302 | 0.34485 | 0.6380 | 0.39804 | 0.54837 | 0.3308 | 0.46767 | 0.45496 | 0.3290 |
| TimesNet | 0.40789 | 0.33955 | 0.6453 | 0.40155 | 0.54429 | 0.3266 | 0.48981 | 0.49028 | 0.2617 |
| TimeMixer++ | 0.40640 | 0.34059 | 0.6442 | 0.39799 | 0.56626 | 0.3220 | 0.45824 | 0.45832 | 0.3131 |
| XLinear | 0.39748 | 0.32392 | 0.6615 | 0.40034 | 0.56005 | 0.3187 | 0.45372 | **0.44174** | 0.3274 |
| Chronos-2 | 0.40377 | 0.36723 | 0.6198 | 0.37279 | 0.52951 | 0.3727 | 0.45488 | 0.48777 | 0.3021 |
| Moirai-MoE | 0.37538 | 0.31970 | 0.6521 | 0.39566 | 0.55937 | 0.3136 | 0.47791 | 0.50756 | 0.2180 |
| Time-MoE | 0.41555 | 0.35248 | 0.6225 | 0.39470 | 0.55139 | 0.3288 | 0.49309 | 0.49838 | 0.2470 |
| Timestral | 0.37603 | 0.31733 | 0.6674 | 0.37636 | 0.53166 | 0.3516 | 0.45523 | 0.44356 | 0.3257 |
| PV-MoE-Adapter | **0.37380** | **0.31071** | **0.6715** | **0.36378** | **0.51597** | **0.3898** | **0.43589** | 0.45029 | 0.3334 |

### Computational efficiency

The efficiency experiment compares the adapter with four fully fine-tuned foundation models. Figure 10 shows training time per 808 updates, the historical test macro nMAE, trainable parameter count, and mean inference latency per batch. The adapter uses 2.035 M trainable parameters and its optimized inference path averages 137.4 ms per batch.

<p align="center"><img src="figures/efficiency_tradeoff.png" width="900" alt="Efficiency comparison for PV-MoE-Adapter and four fully fine-tuned foundation models"></p>

**Figure 10.** Training cost, forecasting error, and inference latency. The bubble size represents trainable parameters. FT denotes full fine-tuning.

### Component ablation

Figures 3 and 4 show the R² comparisons for selected indicators at Jiangbian Sluice and National Highway 312 Bridge, as presented in the manuscript. Each panel has its own vertical scale. Compare bar heights within the same panel.

<p align="center"><img src="figures/ablation_s1_jiangbian.png" width="900" alt="R-squared ablation at Jiangbian Sluice for water temperature, electrical conductivity, and permanganate index"></p>

**Figure 3.** Component ablation at Jiangbian Sluice (S1).

<p align="center"><img src="figures/ablation_s4_nh312.png" width="900" alt="R-squared ablation at National Highway 312 Bridge for water temperature, total phosphorus, and total nitrogen"></p>

**Figure 4.** Component ablation at National Highway 312 Bridge (S4).

### Forecast error by lead time

Figures 5 and 6 compare nMAE across forecast leads for the six paper indicators. Each forecasting step corresponds to four hours. The charts use the historical test windows and include the Timestral-123M zero-shot baseline.

<p align="center"><img src="figures/horizon_s2_zhushegang.png" width="900" alt="Lead-time nMAE across six indicators at Zhushegang Mouth"></p>

**Figure 5.** Forecast error by lead time at Zhushegang Mouth (S2).

<p align="center"><img src="figures/horizon_s3_xuhuxin.png" width="900" alt="Lead-time nMAE across six indicators at Xuhuxin"></p>

**Figure 6.** Forecast error by lead time at Xuhuxin (S3).

## Installation, training, and evaluation

Use Python 3.10 or later. Run the commands from the repository root in a virtual environment.

```bash
python -m pip install -e .
python -m pv_moe_adapter smoke
```

The smoke check uses synthetic inputs and downloads the configured Chronos-2 revision. To use that revision from a local snapshot, pass `--backbone /path/to/chronos-2-snapshot` after the subcommand. CUDA training requires a compatible PyTorch build and NVIDIA driver.

For the three-station run, place the authorized NPZ archives in `data/taihu_three_station/` as described in the [data instructions](data/README.md).

```bash
python -m pv_moe_adapter train --data data/taihu_three_station --seed 20261015 --device cuda --out runs/seed-20261015
python -m pv_moe_adapter evaluate --data data/taihu_three_station --checkpoint runs/seed-20261015/best.pt --split test --device cuda --out results/seed-20261015
```

The default three-station recipe runs 184 updates and selects a checkpoint by development nMAE measured at initialization and after the final update. It uses AdamW at a learning rate of `3e-4`, eight station windows per update, and a masked, group-balanced loss on the median forecast. Supported seeds are `20261015`, `20261016`, and `20261017`. Use a fresh output directory for each run and use `--device cpu` for CPU execution. Evaluation writes `predictions.npz` and `scores.json`.

With access to the archived, cleaned four-hour source CSV, regenerate the full experiment windows with the full config. The preparation command verifies the source checksum.

```bash
python -m pv_moe_adapter --config configs/taihu_811.json prepare --input /path/to/cleaned-taihu.csv --out data/taihu_full
```

## Code layout

| Path | Contents |
| :--- | :--- |
| [`pv_moe_adapter/`](pv_moe_adapter/) | Adapter, peer aggregation, expert views, routing, backbone integration, and evaluation |
| [`configs/`](configs/) | Three-station and full paper protocols |
| [`data/`](data/) | Dataset instructions, three-station data manifest, and data terms |
| [`figures/`](figures/) | Ablation, forecast lead time, and efficiency graphics |

## License

The original PV-MoE-Adapter code and its software documentation are licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE). The license permits noncommercial research and reproduction, with additional permitted institutional uses defined in its terms. To use the software commercially beyond the permissions in the license, obtain separate permission from the copyright holders.

Required Notice: Copyright (c) 2026 PV-MoE-Adapter contributors.

The software license grants no rights to the water-quality measurements or to third-party model weights. The processed Taihu windows derive from measurements published by the [China National Environmental Monitoring Center](https://www.cnemc.cn/sssj/). Consult the [data documentation](data/README.md) and the original provider's terms for data use and redistribution. The separately downloaded [Chronos-2 weights](https://huggingface.co/amazon/chronos-2) are distributed by their provider under Apache-2.0.
