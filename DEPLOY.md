# Deployment Guide — Step-by-Step

## Step 0: Deploy files

```bash
# SSH into Stokes
cd /path/to/gt_research/gt

# Upload pipeline.tar.gz via scp/sftp, then extract:
tar xzf pipeline.tar.gz --strip-components=1

# Your tree should now look like:
# gt/
# ├── PCAPs/           (already exists — your pcap files)
# ├── scripts/         (just extracted — 6 Python files)
# ├── jobs/            (just extracted — SLURM scripts + param generator)
# ├── validate_pipeline.py
# ├── .venv/           (already exists — your Python env)
# └── ...

# Create output directories:
mkdir -p data logs results/{classification,game_theory,paper_tables,paper_figures,characterization}
```

## Step 1: Install xgboost (recommended, one time)

XGBoost is one of the 8 attacker classifiers and likely the strongest.
Without it, the pipeline runs 7 classifiers instead of 8.

```bash
module load python/python-3.11.4-gcc-12.2.0
source .venv/bin/activate
pip install xgboost
```

If xgboost won't install (e.g., no compiler available), the pipeline
still works — it skips XGB and logs a warning.

## Step 2: Generate parameter files

```bash
cd /path/to/gt_research/gt
module load python/python-3.11.4-gcc-12.2.0
source .venv/bin/activate

python jobs/generate_params.py
```

Expected output:
```
Simulation params: 198 scenarios → jobs/params_simulate.txt
Classification params: 1584 jobs → jobs/params_classify.txt
```

Quick check:
```bash
wc -l jobs/params_simulate.txt    # 199 (198 + header)
wc -l jobs/params_classify.txt    # 1585 (1584 + header)
```

## Step 3: Smoke test (~5 minutes)

Run on a login node or interactive session. Tests the full pipeline
on a small subset before committing to 1,584 SLURM jobs:

```bash
cd /path/to/gt_research/gt
module load python/python-3.11.4-gcc-12.2.0
source .venv/bin/activate

python validate_pipeline.py
```

Look for `ALL CHECKS PASSED` at the end. If it fails, fix the issue
before proceeding. Common problems:
- Missing package → `pip install <package>`
- Pcap not found → check PCAPs/ directory
- Import error in pcap_parser → check scripts/pcap_parser.py exists

Clean up after:
```bash
rm -rf _validation_tmp
```

## Step 4: Run Step 1 — Characterize data

```bash
cd /path/to/gt_research/gt
sbatch jobs/run_01_characterize.sh
```

Takes ~20–30 minutes (Camera.pcap is large). Monitor:
```bash
tail -f logs/01_characterize_*.out
```

When done, verify:
```bash
ls results/characterization/
# characterization_{Bulb,Plug,Doorbell,Camera}.json
# table_iat_summary.csv  table_size_summary.csv  table_zero_windows_baseline.csv

cat results/characterization/table_iat_summary.csv
```

## Step 5: Run Step 2 — Simulation (198 array tasks)

```bash
cd /path/to/gt_research/gt
JOB2=$(sbatch --parsable jobs/run_02_simulate.sh)
echo "Simulation job ID: $JOB2"
```

198 tasks, 40 at a time. Wall time: ~2–4 hours total.

Monitor:
```bash
squeue -u $USER | grep iot_sim | wc -l     # running tasks
sacct -j $JOB2 --format=JobID,State | grep -c COMPLETED
sacct -j $JOB2 --format=JobID,State | grep -c FAILED

# Spot check:
ls data/fixed/w10_d0.1/
wc -l data/fixed/w10_d0.1/features.csv
```

Wait for ALL tasks, then verify:
```bash
find data -name "features.csv" | wc -l    # should be 198
```

## Step 6: Run Step 3 — Classification (1,584 array tasks)

```bash
cd /path/to/gt_research/gt
JOB3=$(sbatch --parsable --dependency=afterok:$JOB2 jobs/run_03_classify.sh)
echo "Classification job ID: $JOB3"
```

1,584 tasks, 40 at a time. Each takes 1–15 minutes.
Wall time: ~1–2 hours total.

Wait for ALL tasks:
```bash
find results/classification -name "metrics.json" | wc -l   # should be 1584
```

## Step 7: Run Steps 4–5 — Aggregate + Game Theory

```bash
cd /path/to/gt_research/gt
sbatch --dependency=afterok:$JOB3 jobs/run_04_aggregate.sh
```

~10 minutes. When done:
```bash
ls results/paper_tables/     # T1-T5 + payoff matrices
ls results/paper_figures/    # F1-F5 as PDF + PNG
cat results/game_theory/nash_equilibrium.json | python -m json.tool
```

---

## Copy-paste block (the whole run)

```bash
cd /path/to/gt_research/gt
module load python/python-3.11.4-gcc-12.2.0
source .venv/bin/activate

# One-time setup
tar xzf pipeline.tar.gz --strip-components=1
mkdir -p data logs results/{classification,game_theory,paper_tables,paper_figures,characterization}
pip install xgboost                        # optional but recommended
python jobs/generate_params.py

# Smoke test
python validate_pipeline.py
rm -rf _validation_tmp

# Full run
sbatch jobs/run_01_characterize.sh                                        # ~20 min
# Wait for it to finish, then:
JOB2=$(sbatch --parsable jobs/run_02_simulate.sh)                        # 198 tasks
JOB3=$(sbatch --parsable --dependency=afterok:$JOB2 jobs/run_03_classify.sh)  # 1584 tasks
sbatch --dependency=afterok:$JOB3 jobs/run_04_aggregate.sh               # Final

# Monitor
squeue -u $USER
find data -name "features.csv" | wc -l             # → 198
find results/classification -name "metrics.json" | wc -l  # → 1584
```

---

## Troubleshooting

**Process limit crashes (ulimit -u = 100)**
All sklearn models use `n_jobs=1`. The threading env vars are set in
your venv activation script. If you still hit limits, check that
`source .venv/bin/activate` ran before Python.

**Camera simulation OOMs on 16G**
Camera.pcap is 500+ MB and loads into memory. Bump to `--mem=32G`
in `run_02_simulate.sh`.

**Rerun failed tasks**
```bash
# Find which tasks failed:
sacct -j $JOB2 --format=JobID%20,State,ExitCode | grep FAILED
# Task index is the number after the underscore, e.g., 12345_42 → task 42
# Rerun just that task:
sbatch --array=42 jobs/run_02_simulate.sh
```

**No partition specified**
The SLURM scripts don't specify `--partition`. If Stokes requires one:
```bash
sed -i '/#SBATCH --mem/a #SBATCH --partition=YOUR_PARTITION' jobs/run_*.sh
```

**xgboost not available**
The pipeline gracefully skips XGB if not installed. You'll get 7×198 = 1,386
classification jobs instead of 1,584. Update the classify array range:
```bash
# In run_03_classify.sh, change:
#SBATCH --array=0-1583%40
# to:
#SBATCH --array=0-1385%40
```
And regenerate params without xgb (or just let the xgb tasks fail — they'll
exit immediately with an error message, wasting only seconds of queue time).
