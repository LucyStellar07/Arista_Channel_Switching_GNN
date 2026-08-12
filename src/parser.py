#!/usr/bin/env python3
"""
Parses raw per-experiment measurement folders into a single merged CSV.

Expects a directory structure like:

    <root>/
      <x>_<y>_<z>/
        tx_<tx1>_tx_<tx2>/
          ap_perceived.csv
          sta_perceived.csv

Each combination of position (x, y, z) and transmit power (tx1, tx2) is
flattened into one row containing AP1/AP2 metrics and STA_1/STA_2 metrics.

Usage:
    python src/parser.py --root /path/to/raw_data --output data/final_merged_ap_only.csv
"""

import argparse
import os
import re
import csv
from typing import Dict, Any, List

import pandas as pd

# -------------------------------------------------------------------
# 1. Matching pairs
# -------------------------------------------------------------------
PAIRINGS = [
    ("00:00:00:00:00:01", "00:00:00:00:00:02"),  # AP1, client1
    ("00:00:00:00:00:03", "00:00:00:00:00:04"),  # AP2, client2
]

STA_PAIRINGS = [
    ("00:00:00:00:00:02", "00:00:00:00:00:01"),  # client1, AP1
    ("00:00:00:00:00:04", "00:00:00:00:00:03"),  # client2, AP2
]

# Explicitly map which pairing is AP1 vs AP2
AP_ROLE_FROM_PAIR = {
    PAIRINGS[0]: "AP1",
    PAIRINGS[1]: "AP2",
}

STA_ROLE_FROM_PAIR = {
    STA_PAIRINGS[0]: "STA_1",  # client1
    STA_PAIRINGS[1]: "STA_2",  # client2
}


# -------------------------------------------------------------------
# 2. Safe float parser
# -------------------------------------------------------------------
def parse_float_safe(val) -> float:
    """Convert value to float safely; missing/NaN/garbage -> 0.0."""
    if val is None:
        return 0.0
    if isinstance(val, (int, float)):
        if isinstance(val, float) and val != val:  # NaN
            return 0.0
        return float(val)
    s = str(val).strip()
    if s == "" or s.lower() in {"nan", "none", "null"}:
        return 0.0
    s = s.replace(",", "")
    m = re.match(r"^([+-]?[0-9]*\.?[0-9]+([eE][+-]?\d+)?)", s)
    if not m:
        return 0.0
    try:
        return float(m.group(1))
    except Exception:
        return 0.0


# -------------------------------------------------------------------
# 3. Folder name parsing: tx_<tx1>_tx_<tx2>
# -------------------------------------------------------------------
def find_tx_from_folder(name: str):
    m = re.match(r"^tx_([^-_/]+)_tx_([^-_/]+)$", name)
    if not m:
        raise ValueError(f"Folder '{name}' does not match tx_<tx1>_tx_<tx2>")
    return m.group(1), m.group(2)


# -------------------------------------------------------------------
# 4. Read AP data: one row per AP (no averaging)
# -------------------------------------------------------------------
def read_ap_rows(ap_csv_path: str) -> Dict[str, Dict[str, float]]:
    """
    Return:
        {
          "AP1": { "<metric>_AP1": float, ... },
          "AP2": { "<metric>_AP2": float, ... }
        }
    using ap_perceived.csv rows matching PAIRINGS.
    No averaging: we just take the first matching row per AP.
    """
    result: Dict[str, Dict[str, float]] = {"AP1": {}, "AP2": {}}
    if not os.path.isfile(ap_csv_path):
        return result

    seen = {"AP1": False, "AP2": False}
    with open(ap_csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row_norm = {k.strip().lower(): v for k, v in row.items()}
            ap_bssid = row_norm.get("ap_bssid", "").strip()
            client_mac = row_norm.get("client_mac", "").strip()
            pair = (ap_bssid, client_mac)
            if pair not in AP_ROLE_FROM_PAIR:
                continue
            role = AP_ROLE_FROM_PAIR[pair]  # "AP1" or "AP2"
            # if we already captured one row for this AP, skip further rows
            if seen[role]:
                continue

            metrics_for_ap: Dict[str, float] = {}
            for col, val in row_norm.items():
                # Ignore ID/SSID/channel columns
                if col in {"ssid", "ap_bssid", "client_mac", "client_channel"}:
                    continue
                metrics_for_ap[f"{col}_{role}"] = parse_float_safe(val)

            result[role] = metrics_for_ap
            seen[role] = True

    return result


# -------------------------------------------------------------------
# 5. Read STA data for all client-perceived metrics
# -------------------------------------------------------------------
def read_sta_metrics(sta_csv_path: str) -> Dict[str, float]:
    """
    From sta_perceived.csv, get all desired client-perceived metrics for
    STA_1 and STA_2 and add suffixes _STA_1 / _STA_2.

    Columns used (from sta_perceived.csv):
        ap_rssiDbm, ap_snrDb, ap_load,
        avgDatarateDown, avgDatarateUp,
        avgMcsDownlink, avgMcsUplink,
        throughputDown, throughputUp
    """
    # map lowercase keys in CSV -> nicer base output names
    metric_map = {
        "ap_rssidbm": "ap_rssiDbm",
        "ap_snrdb": "ap_snrDb",
        "ap_load": "ap_load",
        "avgdataratedown": "avgDatarateDown",
        "avgdatarateup": "avgDatarateUp",
        "avgmcsdownlink": "avgMcsDownlink",
        "avgmcsuplink": "avgMcsUplink",
        "throughputdown": "throughputDown",
        "throughputup": "throughputUp",
    }

    # initialize result with zeros for all metrics for both STA_1 and STA_2
    result: Dict[str, float] = {}
    for base in metric_map.values():
        result[f"{base}_STA_1"] = 0.0
        result[f"{base}_STA_2"] = 0.0

    if not os.path.isfile(sta_csv_path):
        return result

    seen = {"STA_1": False, "STA_2": False}
    with open(sta_csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row_norm = {k.strip().lower(): v for k, v in row.items()}
            sta_mac = row_norm.get("sta_mac", "").strip()
            ap_bssid = row_norm.get("ap_bssid", "").strip()
            pair = (sta_mac, ap_bssid)
            if pair not in STA_ROLE_FROM_PAIR:
                continue
            role = STA_ROLE_FROM_PAIR[pair]  # "STA_1" or "STA_2"
            if seen[role]:
                continue  # only first row per STA

            for lc_key, base_name in metric_map.items():
                val = parse_float_safe(row_norm.get(lc_key, 0))
                result[f"{base_name}_{role}"] = val
            seen[role] = True

    return result


# -------------------------------------------------------------------
# 6. f(folder_path): combine AP1 & AP2 data + STA metrics
# -------------------------------------------------------------------
def f(folder_path: str) -> Dict[str, float]:
    ap_csv = os.path.join(folder_path, "ap_perceived.csv")
    sta_csv = os.path.join(folder_path, "sta_perceived.csv")

    ap_data = read_ap_rows(ap_csv)
    sta_data = read_sta_metrics(sta_csv)

    combined: Dict[str, float] = {}
    combined.update(ap_data["AP1"])
    combined.update(ap_data["AP2"])
    combined.update(sta_data)
    return combined


# -------------------------------------------------------------------
# 7. Walk <root>/x_y_z/tx_tx1_tx2 and build dataframe
# -------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="Path to the raw data root directory (contains x_y_z/tx_.../ folders)")
    p.add_argument("--output", default="data/final_merged_ap_only.csv", help="Path to write the merged CSV")
    return p.parse_args()


def main():
    args = parse_args()
    root = args.root
    output = args.output

    rows: List[Dict[str, Any]] = []

    for outer in sorted(os.listdir(root)):
        outer_path = os.path.join(root, outer)
        if not os.path.isdir(outer_path):
            continue

        # outer folder: x_y_z
        parts = outer.split("_")
        if len(parts) != 3:
            continue
        x_str, y_str, z_str = parts
        x = parse_float_safe(x_str)
        y = parse_float_safe(y_str)
        z = parse_float_safe(z_str)

        for inner in sorted(os.listdir(outer_path)):
            inner_path = os.path.join(outer_path, inner)
            if not os.path.isdir(inner_path):
                continue
            try:
                tx1_str, tx2_str = find_tx_from_folder(inner)
            except ValueError:
                continue
            tx1 = parse_float_safe(tx1_str)
            tx2 = parse_float_safe(tx2_str)

            metrics = f(inner_path)
            row: Dict[str, Any] = {
                "x": x,
                "y": y,
                "z": z,
                "tx1": tx1,
                "tx2": tx2,
            }
            row.update(metrics)
            rows.append(row)

    df = pd.DataFrame(rows)
    df = df.sort_values(["x", "y", "z", "tx1", "tx2"]).reset_index(drop=True)

    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    df.to_csv(output, index=False)
    print(df.head())
    print(f"\nSaved -> {output}\n")


if __name__ == "__main__":
    main()
