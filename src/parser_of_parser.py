#!/usr/bin/env python3
"""
Takes the merged dataset produced by parser.py and:
  1. Averages downlink/uplink throughput across both APs/STAs.
  2. Computes per-AP retry rates.
  3. Selects a reduced feature set relevant for modeling.
  4. Saves the filtered dataset.
  5. Normalizes numeric columns and plots a correlation matrix (for exploration).

Usage:
    python src/parser_of_parser.py \
        --input data/final_merged_ap_only.csv \
        --output data/final_selected_ap_features_with_avg_throughput.csv
"""

import argparse
import pandas as pd
import matplotlib.pyplot as plt


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default="data/final_merged_ap_only.csv", help="Path to the merged CSV from parser.py")
    p.add_argument("--output", default="data/final_selected_ap_features_with_avg_throughput.csv", help="Path to write the filtered/selected CSV")
    p.add_argument("--no-plot", action="store_true", help="Skip showing the correlation matrix plot (useful for headless runs)")
    return p.parse_args()


def main():
    args = parse_args()

    # ---------------------------------------------------
    # 1. Load full merged dataset
    # ---------------------------------------------------
    df = pd.read_csv(args.input)

    # ---------------------------------------------------
    # 2. Throughput averages (DL & UL across both APs)
    # ---------------------------------------------------
    down_cols = ["uplinkthroughput_AP1", "uplinkthroughput_AP2"]
    up_cols = ["throughputDown_STA_2", "throughputDown_STA_1"]

    down_cols_existing = [c for c in down_cols if c in df.columns]
    up_cols_existing = [c for c in up_cols if c in df.columns]

    df["avg_downlink"] = df[down_cols_existing].mean(axis=1) if down_cols_existing else 0.0
    df["avg_uplink"] = df[up_cols_existing].mean(axis=1) if up_cols_existing else 0.0

    df = df.drop(columns=down_cols_existing + up_cols_existing, errors="ignore")

    # ---------------------------------------------------
    # 2.5 Compute retry rates for AP1 and AP2
    # ---------------------------------------------------
    def compute_retry_rate(retries, total):
        return (retries / total).replace([float("inf"), -float("inf")], 0).fillna(0)

    if "retriesdown_AP1" in df.columns and "totaldown_AP1" in df.columns:
        df["retryRateDown_AP1"] = compute_retry_rate(df["retriesdown_AP1"], df["totaldown_AP1"])
    else:
        df["retryRateDown_AP1"] = 0.0

    if "retriesdown_AP2" in df.columns and "totaldown_AP2" in df.columns:
        df["retryRateDown_AP2"] = compute_retry_rate(df["retriesdown_AP2"], df["totaldown_AP2"])
    else:
        df["retryRateDown_AP2"] = 0.0

    # ---------------------------------------------------
    # 3. Select only the features we care about
    # ---------------------------------------------------
    keep_cols = [
        # Structural
        "x", "y", "z", "tx1", "tx2",
        # AP1 features
        "txpowerdbm_AP1", "avgsnrdb_AP1", "avgrssidbm_AP1",
        # AP2 features
        "txpowerdbm_AP2", "avgsnrdb_AP2", "avgrssidbm_AP2",
        # Client-side RSSI & SNR
        "ap_rssiDbm_STA_1", "ap_rssiDbm_STA_2",
        "ap_snrDb_STA_1", "ap_snrDb_STA_2",
        # Retry rates (existing from earlier)
        "retryRateDown_STA_1", "retryRateDown_STA_2",
        # Newly computed retry rates
        "retryRateDown_AP1", "retryRateDown_AP2",
        # Averaged throughputs
        "avg_downlink", "avg_uplink",
    ]

    existing_keep = [c for c in keep_cols if c in df.columns]
    df_filtered = df[existing_keep].copy()

    # ---------------------------------------------------
    # 4. Replace NaNs with 0
    # ---------------------------------------------------
    df_filtered = df_filtered.fillna(0)
    df_filtered.to_csv(args.output, index=False)
    print(f"Saved filtered dataset -> {args.output}")

    # ---------------------------------------------------
    # 5. Normalize all numeric columns (0-1)
    # ---------------------------------------------------
    df_norm = df_filtered.copy()
    numeric_cols = df_norm.select_dtypes(include=["number"]).columns

    for col in numeric_cols:
        col_min = df_norm[col].min()
        col_max = df_norm[col].max()
        if col_max == col_min:
            df_norm[col] = 0.0
        else:
            df_norm[col] = (df_norm[col] - col_min) / (col_max - col_min)

    # ---------------------------------------------------
    # 6. Correlation matrix
    # ---------------------------------------------------
    corr = df_norm[numeric_cols].corr()

    # ---------------------------------------------------
    # 7. Plot correlation matrix
    # ---------------------------------------------------
    if not args.no_plot:
        plt.figure(figsize=(12, 10))
        im = plt.imshow(corr, cmap="viridis")
        plt.colorbar(im)
        plt.xticks(range(len(numeric_cols)), numeric_cols, rotation=90)
        plt.yticks(range(len(numeric_cols)), numeric_cols)
        plt.title("Correlation Matrix (AP + STA Features + UL/DL + Retry Rate, Normalized)")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
