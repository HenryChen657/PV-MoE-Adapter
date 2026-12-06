# Processed Taihu windows

The public source package includes the configuration and [data manifest](taihu_three_station/manifest.json). To run the three-station configuration, place authorized copies of `main_train.npz`, `main_validation.npz`, and `main_test.npz` in `data/taihu_three_station/`. The training and evaluation commands verify the archive checksums.

If you have access to the exact archived, cleaned four-hour source CSV, reconstruct the three-station windows as follows. Use a new output directory and then copy the generated NPZ files into the dataset directory. The preparation command checks the source checksum.

```bash
python -m pv_moe_adapter --config configs/taihu_3station.json prepare --input /path/to/cleaned-taihu.csv --out ./prepared-taihu
```

The three NPZ files retain the original windows for Zhushegang Mouth (S2), Xuhuxin (S3), and National Highway 312 Bridge (S4). Site codes match the manuscript. The archives use nine channels in this order: water temperature, pH, dissolved oxygen, permanganate index, ammonia nitrogen, total phosphorus, total nitrogen, electrical conductivity, and turbidity.

| Array | Description |
| --- | --- |
| `x`, `xraw` | Filled 256-step context in normalized and original units, respectively |
| `xm`, `ym` | Boolean observation masks for history and forecast targets |
| `y` | Normalized 64-step forecast targets. Use `ym` when scoring |
| `stats` | Training-period means and scales used for normalization, per row and channel |
| `station`, `start` | Station name and the original window start index |
| `dates` | Timestamps of the forecast steps |
| `source_row` | Zero-based row in the corresponding original split archive |

`main_validation.npz` contains 31 development windows (D), 20 confirmation windows (C), and 3 held-aside windows. The exact row membership is in [`configs/taihu_3station.json`](../configs/taihu_3station.json). The [manifest](taihu_three_station/manifest.json) records input order, counts, and the SHA-256 digest of each split. Open the arrays using `numpy.load(path, allow_pickle=False)`.

## Data terms

The observation values in these processed files derive from the [China National Environmental Monitoring Center](https://www.cnemc.cn/sssj/). The repository's software license does not grant rights to the monitoring data. Use and redistribution are subject to the original provider's applicable terms.
