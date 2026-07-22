#!/usr/bin/env python
# coding: utf-8
"""
02_simulate_and_extract.py
--------------------------
Cover traffic injection simulation + feature extraction.

Defense model: Original packets unchanged; additional packets injected using
donor-device frame sizes. Timing of injected packets varies by method.

Usage:
    python 02_simulate_and_extract.py --data-dir PCAPs --output-dir data \\
        --method fixed --window 10 --delta 0.01

Requires: numpy, scipy (+ pcap_parser.py in same directory)
"""

import os, sys, csv, json, math, argparse
from collections import Counter
import numpy as np
from scipy import stats as sp_stats
from pcap_parser import load_device_traffic

np.random.seed(42)

DEVICES = {
    "Bulb": "48:e1:e9:1a:22:6c", "Plug": "d8:47:32:c2:24:be",
    "Doorbell": "9c:8e:cd:27:1f:3b", "Camera": "2c:aa:8e:8f:74:2d",
}
AP_MACS = {"30:23:03:c2:74:9e", "30:23:03:c2:74:9f"}
DONOR_PAIRS = {"Bulb": "Plug", "Plug": "Bulb", "Camera": "Doorbell", "Doorbell": "Camera"}

FEATURE_NAMES = [
    "total_packets", "total_bytes", "unique_sizes",
    "avg_pkt_size", "std_pkt_size", "max_pkt_size", "mode_pkt_size",
    "var_pkt_size", "var_size_freq",
    "mean_iat", "median_iat", "var_iat", "std_iat",
    "skew_iat", "kurt_iat", "min_iat", "max_iat",
    "bytes_per_sec",
]


def load_donor_gaps_and_sizes(pcap_path, donor_mac):
    """Load donor traffic, return (gaps, sizes). gaps = np.diff(sorted_ts)."""
    ts_list, len_list = load_device_traffic(pcap_path, donor_mac, AP_MACS)
    sizes = np.array(len_list, dtype=np.int64)
    if len(ts_list) < 2:
        return np.array([]), sizes
    ts = np.array(ts_list, dtype=np.float64)
    gaps = np.diff(ts)
    gaps = np.maximum(gaps, 1e-9)
    return gaps, sizes


def generate_injected_traffic(original_ts, original_sz, donor_gaps, donor_sizes,
                              method, delta, window_sec):
    """
    Simulate cover traffic injection.

    Returns:
        combined_ts:  merged timestamps (original + injected), sorted
        combined_sz:  merged sizes, same order
        combined_tags: 'original' or 'injected' for each packet
        n_injected:   count of injected packets
        mean_latency: mean gap between injected packets

    INJECTION MODEL (aggressive, throughout-window):
      - A separate injection stream runs continuously from trace start to end.
      - Gap between injected packets depends on method:
          fixed:       gap = δ  (constant, rate controlled by δ)
          exponential: gap ~ Exp(δ), capped at 3δ  (rate controlled by δ)
          uniform:     gap ~ Uniform(0, 2δ)  (rate controlled by δ)
          donor:       gap = donor device's real IATs, cycled  (δ IGNORED,
                       injects at donor's natural rate to create a complete
                       behavioral replica of the paired device)
      - All methods inject donor-device packet sizes (cycled).
      - For fixed/exp/uniform: δ controls injection rate uniformly.
      - For donor: injection volume is determined by the donor's traffic
        pattern, producing ~100% overhead (one full replica).
    """
    if len(original_ts) == 0:
        return original_ts, original_sz, np.array([]), 0, 0.0

    t0 = original_ts[0]
    duration = original_ts[-1] - t0
    n_windows = int(math.ceil(duration / window_sec)) + 1
    trace_end = t0 + n_windows * window_sec

    # Gap generators
    # - Fixed/Exponential/Uniform: δ controls injection rate (mean gap = δ)
    # - Donor: injects at the donor device's NATURAL rate, ignoring δ.
    #   This replicates the donor's complete behavioral pattern, which is
    #   what makes the defense effective — the combined traffic looks like
    #   a genuine mixture of both devices. δ is not used for donor.
    donor_gap_idx = [0]

    # Gap cap for synthetic methods: 3× delta prevents exponential outliers
    gap_cap = 3.0 * delta

    def gap_fixed(): return delta
    def gap_exp(): return min(max(np.random.exponential(scale=delta), 1e-9), gap_cap)
    def gap_uniform(): return max(np.random.uniform(0, 2 * delta), 1e-9)
    def gap_donor():
        if len(donor_gaps) == 0: return delta
        g = donor_gaps[donor_gap_idx[0] % len(donor_gaps)]
        donor_gap_idx[0] += 1
        return max(float(g), 1e-9)  # raw donor gaps, no scaling

    get_gap = {"fixed": gap_fixed, "exponential": gap_exp,
               "uniform": gap_uniform, "donor": gap_donor}[method]

    # Donor size cycler
    donor_sz_idx = [0]
    def get_size():
        if len(donor_sizes) == 0: return 100
        s = donor_sizes[donor_sz_idx[0] % len(donor_sizes)]
        donor_sz_idx[0] += 1
        return int(s)

    # Generate injection stream
    injected_ts = []
    injected_sz = []
    t = t0
    while True:
        t += get_gap()
        if t >= trace_end:
            break
        injected_ts.append(t)
        injected_sz.append(get_size())

    n_injected = len(injected_ts)
    if n_injected == 0:
        tags = np.array(["original"] * len(original_ts))
        return original_ts, original_sz, tags, 0, 0.0

    inj_ts = np.array(injected_ts)
    inj_sz = np.array(injected_sz, dtype=np.int64)

    if n_injected > 1:
        mean_latency = float(np.mean(np.diff(inj_ts)))
    else:
        mean_latency = delta

    # Merge and sort
    combined_ts = np.concatenate([original_ts, inj_ts])
    combined_sz = np.concatenate([original_sz, inj_sz])
    tags = np.array(["original"] * len(original_ts) + ["injected"] * n_injected)
    order = np.argsort(combined_ts)
    return combined_ts[order], combined_sz[order], tags[order], n_injected, mean_latency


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
        result.update({
            "mean_iat": float(np.mean(iats)), "median_iat": float(np.median(iats)),
            "var_iat": float(np.var(iats)), "std_iat": float(np.std(iats)),
            "skew_iat": float(sp_stats.skew(iats)) if len(iats) >= 3 else 0.0,
            "kurt_iat": float(sp_stats.kurtosis(iats)) if len(iats) >= 4 else 0.0,
            "min_iat": float(np.min(iats)), "max_iat": float(np.max(iats)),
        })
    else:
        for k in ["mean_iat","median_iat","var_iat","std_iat","skew_iat","kurt_iat","min_iat","max_iat"]:
            result[k] = 0.0
    result["bytes_per_sec"] = total_bytes / duration if duration > 0 else 0.0
    return result


def extract_features_for_device(timestamps, lengths, window_sec, t0, label, source_file):
    if len(timestamps) == 0: return []
    duration = timestamps[-1] - t0
    n_windows = int(math.ceil(duration / window_sec)) + 1
    rows = []
    for widx in range(n_windows):
        w_start = t0 + widx * window_sec
        w_end = w_start + window_sec
        feats = compute_window_features(timestamps, lengths, w_start, w_end)
        feats["label"] = label
        feats["source_file"] = source_file
        feats["window_idx"] = widx
        feats["group_id"] = f"{label}_{widx * window_sec // 300}"
        rows.append(feats)
    return rows


def write_pcap(filepath, timestamps, sizes):
    """
    Write a minimal pcap file (linktype 105 = raw 802.11).
    Each packet is a dummy Dot11 frame with correct timestamp and size.
    The frame content is zero-filled — only timestamps and lengths matter
    for feature extraction and visualization.
    """
    import struct
    with open(filepath, "wb") as f:
        # Global header: magic, version 2.4, timezone 0, sigfigs 0, snaplen 65535, linktype 105
        f.write(struct.pack("<IHHiIII", 0xa1b2c3d4, 2, 4, 0, 0, 65535, 105))
        for ts, sz in zip(timestamps, sizes):
            ts_sec = int(ts)
            ts_usec = int((ts - ts_sec) * 1e6)
            pkt_len = int(sz)
            # Packet header: ts_sec, ts_usec, incl_len, orig_len
            f.write(struct.pack("<IIII", ts_sec, ts_usec, pkt_len, pkt_len))
            # Packet data: zero-filled dummy frame
            f.write(b"\x00" * pkt_len)


def run_scenario(data_dir, output_dir, method, window_sec, delta, save_pcaps=False):
    is_baseline = (method == "baseline")
    scenario_id = f"w{window_sec}_baseline" if is_baseline else f"w{window_sec}_d{delta}"
    scenario_dir = os.path.join(output_dir, method, scenario_id)
    os.makedirs(scenario_dir, exist_ok=True)

    print(f"\n{'='*60}\nScenario: method={method}, window={window_sec}s, delta={delta}\nOutput: {scenario_dir}\n{'='*60}")

    all_rows, zero_windows, defender_costs = [], {}, {}

    for device_name, device_mac in DEVICES.items():
        pcap_path = os.path.join(data_dir, f"{device_name}.pcap")
        if not os.path.exists(pcap_path):
            print(f"  WARNING: {pcap_path} not found, skipping"); continue

        print(f"\n  Loading {device_name}...")
        ts_list, len_list = load_device_traffic(pcap_path, device_mac, AP_MACS)
        orig_ts = np.array(ts_list, dtype=np.float64)
        orig_sz = np.array(len_list, dtype=np.int64)
        if len(orig_ts) == 0:
            print(f"  WARNING: No packets for {device_name}"); continue
        print(f"    Packets: {len(orig_ts):,}, Duration: {orig_ts[-1]-orig_ts[0]:.1f}s")

        if is_baseline:
            combined_ts, combined_sz = orig_ts, orig_sz
            tags = np.array(["original"] * len(orig_ts))
            n_injected, mean_latency = 0, 0.0
        else:
            donor_name = DONOR_PAIRS[device_name]
            donor_mac = DEVICES[donor_name]
            donor_pcap = os.path.join(data_dir, f"{donor_name}.pcap")
            print(f"    Loading donor: {donor_name}...")
            donor_gaps, donor_sizes = load_donor_gaps_and_sizes(donor_pcap, donor_mac)
            print(f"    Donor: {len(donor_sizes)} packets, {len(donor_gaps)} gaps")
            print(f"    Simulating injection (method={method}, delta={delta})...")
            combined_ts, combined_sz, tags, n_injected, mean_latency = \
                generate_injected_traffic(orig_ts, orig_sz, donor_gaps, donor_sizes, method, delta, window_sec)
            print(f"    Injected: {n_injected:,} packets, mean gap: {mean_latency:.6f}s")

        # Save per-device packet timeline CSV
        timeline_path = os.path.join(scenario_dir, f"{device_name}_timeline.csv")
        with open(timeline_path, "w", newline="") as fh:
            tw = csv.writer(fh)
            tw.writerow(["timestamp", "length", "source"])
            for ts_val, sz_val, tag_val in zip(combined_ts, combined_sz, tags):
                tw.writerow([f"{ts_val:.6f}", int(sz_val), tag_val])

        # Save per-device obfuscated pcap
        if save_pcaps:
            pcap_out = os.path.join(scenario_dir, f"{device_name}_obfuscated.pcap")
            write_pcap(pcap_out, combined_ts, combined_sz)
            print(f"    Pcap saved: {pcap_out}")

        t0 = combined_ts[0]
        source_label = f"{device_name}_{method}_{scenario_id}"
        rows = extract_features_for_device(combined_ts, combined_sz, window_sec, t0, device_name, source_label)

        n_zero = sum(1 for r in rows if r["total_packets"] == 0)
        zero_windows[device_name] = {"total_windows": len(rows), "zero_windows": n_zero,
                                      "zero_pct": round(100*n_zero/len(rows),1) if rows else 0}
        defender_costs[device_name] = {"n_original": len(orig_ts), "n_injected": n_injected,
                                        "n_combined": len(combined_ts),
                                        "mean_injection_gap": round(mean_latency, 9),
                                        "injection_ratio": round(n_injected/len(orig_ts),4) if len(orig_ts)>0 else 0}
        all_rows.extend(rows)
        print(f"    Features: {len(rows)} windows, {n_zero} zero")

    if not all_rows:
        print("  WARNING: No data produced!"); return

    csv_columns = FEATURE_NAMES + ["label", "source_file", "window_idx", "group_id"]
    features_path = os.path.join(scenario_dir, "features.csv")
    with open(features_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_columns)
        writer.writeheader()
        for row in all_rows: writer.writerow(row)
    print(f"\n  Features saved: {features_path} ({len(all_rows)} rows)")

    with open(os.path.join(scenario_dir, "defender_costs.json"), "w") as fh:
        json.dump({"method": method, "window_sec": window_sec, "delta": delta, "per_device": defender_costs}, fh, indent=2)
    with open(os.path.join(scenario_dir, "zero_windows.json"), "w") as fh:
        json.dump({"method": method, "window_sec": window_sec, "delta": delta, "per_device": zero_windows}, fh, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Simulate obfuscation + extract features")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--method", required=True, choices=["baseline","fixed","exponential","uniform","donor"])
    parser.add_argument("--window", type=int, required=True, choices=[1,5,10,30,60,120])
    parser.add_argument("--delta", type=float, default=0.0)
    parser.add_argument("--save-pcaps", action="store_true",
                        help="Save per-device obfuscated pcap files (increases disk usage)")
    args = parser.parse_args()
    if args.method != "baseline" and args.delta <= 0:
        parser.error("--delta must be positive for non-baseline methods")
    run_scenario(args.data_dir, args.output_dir, args.method, args.window, args.delta,
                 save_pcaps=args.save_pcaps)

if __name__ == "__main__":
    main()
