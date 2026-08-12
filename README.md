# Arista_Channel_Switching_GNN

Modeling AP-to-AP interference with a Graph Neural Network (GNN), using measured wireless network data (AP/client RSSI, SNR, load, throughput, retry rates) across varying positions and transmit power configurations.

## Overview

1. **Data parsing** (`src/parser.py`) — walks raw per-experiment folders (one per position `x, y, z` and transmit power pair `tx1, tx2`), each containing `ap_perceived.csv` and `sta_perceived.csv`, and merges them into a single flat table (`data/final_merged_ap_only.csv`) with one row per configuration.

2. **Feature selection** (`src/parser_of_parser.py`) — takes the merged table, averages uplink/downlink throughput across both APs, computes retry rates, keeps a reduced set of relevant features, normalizes them, and produces `data/final_selected_ap_features_with_avg_throughput.csv` plus a correlation-matrix plot for exploration.

3. **Modeling** (`notebooks/gnn_with_retry.ipynb`) — trains a GNN (`torch_geometric`, using `GCNConv` + mean pooling) to predict average downlink throughput from AP/STA features, position, and transmit power.

## Repo structure

```
.
├── data/
│   ├── final_merged_ap_only.csv
│   └── final_selected_ap_features_with_avg_throughput.csv
├── src/
│   ├── parser.py            # Raw per-experiment CSVs -> merged dataset
│   └── parser_of_parser.py  # Merged dataset -> selected/normalized features + correlation plot
├── notebooks/
│   └── gnn_with_retry.ipynb # GNN model training and evaluation
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Usage

1. **Parse raw data** into the merged CSV (raw data itself is not included in this repo — point `--root` at wherever your raw experiment folders live):
   ```bash
   python src/parser.py --root /path/to/raw_data --output data/final_merged_ap_only.csv
   ```

2. **Build the selected/normalized feature set**:
   ```bash
   python src/parser_of_parser.py \
       --input data/final_merged_ap_only.csv \
       --output data/final_selected_ap_features_with_avg_throughput.csv
   ```

3. **Train the model** — open and run `notebooks/gnn_with_retry.ipynb`.

## Data

Raw data isn't checked into this repo (each experiment folder is expected as `<x>_<y>_<z>/tx_<tx1>_tx_<tx2>/{ap_perceived.csv, sta_perceived.csv}`). Two derived CSVs are included:

- **`final_merged_ap_only.csv`** — one row per `(x, y, z, tx1, tx2)` configuration, with all AP1/AP2 and STA_1/STA_2 metrics (RSSI, SNR, load, datarate, MCS, throughput) as columns.
- **`final_selected_ap_features_with_avg_throughput.csv`** — reduced feature set (TX power, SNR, RSSI, retry rates) plus `avg_downlink`/`avg_uplink`, used directly for model training.