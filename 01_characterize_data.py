#!/usr/bin/env python
# coding: utf-8
"""
01_characterize_data.py
-----------------------
Analyze raw 802.11 pcap captures for the 4 IoT devices.

Produces per-device timing/size statistics, idle period analysis,
and per-window-size feature-space summaries.

Usage:
    python 01_characterize_data.py --data-dir PCAPs --output-dir results/characterization

Requires: numpy, scipy (+ pcap_parser.py in same directory)
"""

import os, sys, csv, json, argparse, math
from collections import Counter
import numpy as np
from scipy import stats as sp_stats
from pcap_parser import load_device_traffic

DEVICES = {
    "Bulb": "48:e1:e9:1a:22:6c", "Plug": "d8:47:32:c2:24:be",
    "Doorbell": "9c:8e:cd:27:1f:3b", "Camera": "2c:aa:8e:8f:74:2d",
}
AP_MACS = {"30:23:03:c2:74:9e", "30:23:03:c2:74:9f"}
WINDOW_SIZES = [1, 5, 10, 30, 60, 120]
IDLE_THRESHOLD = 1.0

FEATURE_NAMES = [
    "total_packets", "total_bytes", "unique_sizes",
    "avg_pkt_size", "std_pkt_size", "max_pkt_size", "mode_pkt_size",
    "var_pkt_size", "var_size_freq",
    "mean_iat", "median_iat", "var_iat", "std_iat",
    "skew_iat", "kurt_iat", "min_iat", "max_iat",
    "bytes_per_sec",
]

def compute_percentiles(arr):
    if len(arr) == 0: return {}
    return {"count": len(arr), "mean": float(np.mean(arr)), "std": float(np.std(arr)),
            "min": float(np.min(arr)), "p5": float(np.percentile(arr, 5)),
            "p25": float(np.percentile(arr, 25)), "median": float(np.median(arr)),
            "p75": float(np.percentile(arr, 75)), "p95": float(np.percentile(arr, 95)),
            "max": float(np.max(arr))}

def compute_window_features(timestamps, lengths, window_start, window_end):
    mask = (timestamps >= window_start) & (timestamps < window_end)
    win_ts, win_sz = timestamps[mask], lengths[mask]
    n = len(win_sz)
    duration = window_end - window_start
    if n == 0:
        return {f: 0.0 for f in FEATURE_NAMES}
    total_bytes = int(np.sum(win_sz))
    size_counts = Counter(win_sz.tolist())
    mode_size = max(size_counts, key=size_counts.get)
    counts_arr = np.array(list(size_counts.values()), dtype=np.float64)
    result = {
        "total_packets": n, "total_bytes": total_bytes,
        "unique_sizes": len(np.unique(win_sz)),
        "avg_pkt_size": float(np.mean(win_sz)), "std_pkt_size": float(np.std(win_sz)),
        "max_pkt_size": int(np.max(win_sz)), "mode_pkt_size": mode_size,
        "var_pkt_size": float(np.var(win_sz)),
        "var_size_freq": float(np.var(counts_arr)) if len(counts_arr) > 0 else 0.0,
    }
    if n >= 2:
        iats = np.diff(win_ts)
        result.update({"mean_iat": float(np.mean(iats)), "median_iat": float(np.median(iats)),
                        "var_iat": float(np.var(iats)), "std_iat": float(np.std(iats)),
                        "skew_iat": float(sp_stats.skew(iats)) if len(iats) >= 3 else 0.0,
                        "kurt_iat": float(sp_stats.kurtosis(iats)) if len(iats) >= 4 else 0.0,
                        "min_iat": float(np.min(iats)), "max_iat": float(np.max(iats))})
    else:
        for k in ["mean_iat","median_iat","var_iat","std_iat","skew_iat","kurt_iat","min_iat","max_iat"]:
            result[k] = 0.0
    result["bytes_per_sec"] = total_bytes / duration if duration > 0 else 0.0
    return result

def analyze_device(device_name, pcap_path, output_dir):
    device_mac = DEVICES[device_name]
    print(f"\n{'='*60}\nAnalyzing: {device_name} ({device_mac})\n  Pcap: {pcap_path}\n{'='*60}")
    ts_list, len_list = load_device_traffic(pcap_path, device_mac, AP_MACS)
    timestamps = np.array(ts_list, dtype=np.float64)
    lengths = np.array(len_list, dtype=np.int64)
    n = len(timestamps)
    if n == 0:
        print(f"  WARNING: No packets found for {device_name}!"); return None
    duration = timestamps[-1] - timestamps[0]
    print(f"  Packets: {n:,}\n  Duration: {duration:.2f}s ({duration/60:.1f} min)\n  Packets/sec: {n/duration:.1f}")

    iats = np.diff(timestamps)
    iat_stats = compute_percentiles(iats)
    idle_frac = float(np.sum(iats[iats > IDLE_THRESHOLD]) / np.sum(iats)) if np.sum(iats) > 0 else 0.0
    iat_stats["idle_fraction"] = idle_frac
    print(f"\n  IAT: median={iat_stats['median']:.6f}s mean={iat_stats['mean']:.6f}s idle={idle_frac*100:.1f}%")

    size_stats = compute_percentiles(lengths.astype(np.float64))
    size_stats["unique_sizes"] = len(Counter(lengths.tolist()))
    print(f"  Size: mean={size_stats['mean']:.1f} median={size_stats['median']:.0f} unique={size_stats['unique_sizes']}")

    idle_gaps = iats[iats > IDLE_THRESHOLD]
    idle_info = {"n_idle_periods": int(len(idle_gaps)), "total_idle_time": float(np.sum(idle_gaps)),
                 "mean_idle_duration": float(np.mean(idle_gaps)) if len(idle_gaps)>0 else 0.0,
                 "max_idle_duration": float(np.max(idle_gaps)) if len(idle_gaps)>0 else 0.0}

    t0 = timestamps[0]
    window_summaries = {}
    for win_sec in WINDOW_SIZES:
        n_windows = int(math.ceil(duration / win_sec)) + 1
        features_list = [compute_window_features(timestamps, lengths, t0+i*win_sec, t0+(i+1)*win_sec) for i in range(n_windows)]
        zero_count = sum(1 for f in features_list if f["total_packets"] == 0)
        feat_summary = {fname: compute_percentiles(np.array([f[fname] for f in features_list], dtype=np.float64)) for fname in FEATURE_NAMES}
        window_summaries[win_sec] = {"n_windows": n_windows, "zero_windows": zero_count,
                                      "zero_pct": round(100*zero_count/n_windows,1) if n_windows>0 else 0, "feature_summary": feat_summary}
        print(f"  Window={win_sec}s: {n_windows} windows, {zero_count} zero ({window_summaries[win_sec]['zero_pct']}%)")

    result = {"device": device_name, "mac": device_mac, "n_packets": n, "duration_sec": round(duration,2),
              "iat_stats": iat_stats, "size_stats": size_stats, "idle_info": idle_info,
              "window_summaries": {str(k): v for k,v in window_summaries.items()}}
    out_path = os.path.join(output_dir, f"characterization_{device_name}.json")
    with open(out_path, "w") as fh: json.dump(result, fh, indent=2, default=str)
    print(f"  Saved: {out_path}")
    return result

def write_summary_tables(all_results, output_dir):
    with open(os.path.join(output_dir, "table_iat_summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Device","Packets","Duration_s","Median_IAT","Mean_IAT","Std_IAT","P5_IAT","P95_IAT","Idle_Fraction"])
        for r in all_results:
            iat = r["iat_stats"]
            w.writerow([r["device"],r["n_packets"],r["duration_sec"],iat["median"],iat["mean"],iat["std"],iat["p5"],iat["p95"],iat["idle_fraction"]])
    with open(os.path.join(output_dir, "table_size_summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Device","Mean_Size","Median_Size","Std_Size","Min_Size","Max_Size","Unique_Sizes"])
        for r in all_results:
            s = r["size_stats"]
            w.writerow([r["device"],s["mean"],s["median"],s["std"],s["min"],s["max"],s["unique_sizes"]])
    with open(os.path.join(output_dir, "table_zero_windows_baseline.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Device","Window_s","Total_Windows","Zero_Windows","Zero_Pct"])
        for r in all_results:
            for ws_str, ws_data in r["window_summaries"].items():
                w.writerow([r["device"],ws_str,ws_data["n_windows"],ws_data["zero_windows"],ws_data["zero_pct"]])
    print(f"\nSummary tables saved to {output_dir}")

def main():
    parser = argparse.ArgumentParser(description="Characterize raw IoT pcap captures")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--devices", nargs="+", default=list(DEVICES.keys()))
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    all_results = []
    for dev in args.devices:
        pcap_path = os.path.join(args.data_dir, f"{dev}.pcap")
        if not os.path.exists(pcap_path):
            print(f"WARNING: {pcap_path} not found, skipping {dev}"); continue
        result = analyze_device(dev, pcap_path, args.output_dir)
        if result: all_results.append(result)
    if all_results: write_summary_tables(all_results, args.output_dir)

if __name__ == "__main__":
    main()
