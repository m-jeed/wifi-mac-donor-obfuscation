#!/usr/bin/env python
# coding: utf-8
"""
validate_pipeline.py — Smoke test before SLURM submission (~5 min).

Usage:
    cd /path/to/gt_research/gt
    module load python/python-3.11.4-gcc-12.2.0
    source .venv/bin/activate
    python validate_pipeline.py
"""

import os, sys, json, subprocess, time

ROOT = "/path/to/gt_research/gt"
PYTHON = os.path.join(ROOT, ".venv/bin/python")
SCRIPTS = os.path.join(ROOT, "scripts")
DATA = os.path.join(ROOT, "PCAPs")
TMP = os.path.join(ROOT, "_validation_tmp")

def run_cmd(desc, cmd):
    print(f"\n{'─'*60}\n  {desc}\n  $ {cmd}\n{'─'*60}")
    t0 = time.time()
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    elapsed = time.time() - t0
    lines = result.stdout.strip().split('\n') if result.stdout else []
    for line in lines[-20:]:
        print(f"  {line}")
    if result.returncode != 0:
        print(f"  STDERR: {result.stderr[:500]}")
        print(f"  FAILED (exit {result.returncode}) [{elapsed:.1f}s]")
        return False
    print(f"  OK [{elapsed:.1f}s]")
    return True

def check_file(path, min_bytes=10):
    if not os.path.exists(path):
        print(f"  MISSING: {path}"); return False
    size = os.path.getsize(path)
    if size < min_bytes:
        print(f"  TOO SMALL ({size}B): {path}"); return False
    print(f"  OK ({size:,}B): {os.path.basename(path)}")
    return True

def main():
    os.makedirs(TMP, exist_ok=True)
    ok = True

    # Check pcaps exist
    print("Checking PCAPs...")
    for dev in ["Bulb", "Plug", "Doorbell", "Camera"]:
        ok &= check_file(os.path.join(DATA, f"{dev}.pcap"), min_bytes=1000)
    if not ok:
        print("\nPCAPs missing — cannot continue."); return 1

    # Check imports
    ok &= run_cmd("Check imports",
        f'{PYTHON} -c "import numpy, pandas, scipy, sklearn, matplotlib; print(\'Core imports OK\')"')

    xgb_ok = run_cmd("Check xgboost (optional)",
        f'{PYTHON} -c "import xgboost; print(\'xgboost OK\')"')
    if not xgb_ok:
        print("  NOTE: xgboost not installed. XGB classifier will be skipped.")
        print("  Install with: pip install xgboost")

    # Step 1: Characterize (2 devices only)
    char_dir = os.path.join(TMP, "characterization")
    os.makedirs(char_dir, exist_ok=True)
    ok &= run_cmd("Step 1: Characterize Bulb + Plug",
        f'{PYTHON} {SCRIPTS}/01_characterize_data.py --data-dir {DATA} --output-dir {char_dir} --devices Bulb Plug')
    ok &= check_file(os.path.join(char_dir, "characterization_Bulb.json"))

    # Step 2a: Baseline
    sim_dir = os.path.join(TMP, "data")
    ok &= run_cmd("Step 2a: Baseline (w=10)",
        f'{PYTHON} {SCRIPTS}/02_simulate_and_extract.py --data-dir {DATA} --output-dir {sim_dir} --method baseline --window 10')
    bl_feat = os.path.join(sim_dir, "baseline/w10_baseline/features.csv")
    ok &= check_file(bl_feat)

    # Step 2b: One obfuscation
    ok &= run_cmd("Step 2b: Fixed obfuscation (w=10, d=0.1)",
        f'{PYTHON} {SCRIPTS}/02_simulate_and_extract.py --data-dir {DATA} --output-dir {sim_dir} --method fixed --window 10 --delta 0.1')
    fix_feat = os.path.join(sim_dir, "fixed/w10_d0.1/features.csv")
    ok &= check_file(fix_feat)
    ok &= check_file(os.path.join(sim_dir, "fixed/w10_d0.1/defender_costs.json"))

    # Step 3: Classify baseline with RF
    cls_dir = os.path.join(TMP, "results/classification")
    ok &= run_cmd("Step 3: Classify baseline (RF)",
        f'{PYTHON} {SCRIPTS}/03_classify.py --features {bl_feat} --model rf --output-dir {cls_dir} --scenario-id w10_baseline --method baseline')
    metrics_path = os.path.join(cls_dir, "baseline/w10_baseline/rf/metrics.json")
    ok &= check_file(metrics_path)

    if os.path.exists(metrics_path):
        with open(metrics_path) as fh: m = json.load(fh)
        print(f"\n  Baseline RF Results:")
        print(f"    Balanced Accuracy: {m.get('balanced_accuracy_mean','?')} +/- {m.get('balanced_accuracy_std','?')}")
        print(f"    Macro F1:          {m.get('macro_f1_mean','?')} +/- {m.get('macro_f1_std','?')}")
        print(f"    CV Strategy:       {m.get('cv_strategy','?')}")
        print(f"    Samples:           {m.get('n_samples','?')}")
        print(f"    Classes:           {m.get('class_names','?')}")

    print(f"\n{'='*60}")
    if ok:
        print("  ALL CHECKS PASSED — safe to submit SLURM jobs")
        print(f"  Clean up: rm -rf {TMP}")
    else:
        print("  SOME CHECKS FAILED — fix issues before submitting")
    print(f"{'='*60}")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
