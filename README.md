# Game-Theoretic Obfuscation of Wi-Fi MAC-Layer Traffic

This repository contains the source code, analysis scripts, and derived data artifacts associated with the paper:

> **Game-Theoretic Obfuscation of Wi-Fi MAC-Layer Traffic Against IoT Device Fingerprinting Attacks**
> *Sensors*, 2026.

The repository supports traffic characterization, cover-traffic simulation, feature extraction, classifier evaluation, game-theoretic analysis, and publication figure generation.

## Analysis Pipeline

The primary analysis pipeline consists of the following scripts:

* `pcap_parser.py`: Parses IEEE 802.11 packet captures.
* `01_characterize_data.py`: Characterizes device-level network traffic.
* `02_simulate_and_extract.py`: Simulates cover-traffic injection and extracts classification features.
* `03_classify.py`: Evaluates classifiers using grouped cross-validation with `GroupKFold`.
* `04_aggregate_and_plot.py`: Aggregates experimental results and generates summary plots.
* `05_game_theory_analysis.py`: Computes the defender-attacker Nash equilibrium.
* `06_roc_curves.py`: Performs receiver operating characteristic analysis.
* `pairing_aware_metrics.py`: Computes oracle-relabeling and pairing-aware metrics from confusion matrices.
* `validate_pipeline.py`: Validates pipeline inputs, outputs, and intermediate results.

## Figure and Statistical Analysis Scripts

The following supplementary scripts generate publication figures and packet-capture statistics:

* `06_roc_curves_palatino.py`
* `generate_roc_curves.py`
* `make_fig5_metric_comparison.py`
* `make_fig11_pareto.py`
* `pareto.py`
* `pcap_stats.py`
* `pcap_src_stats.py`

## Derived Data

The repository includes the following derived analysis outputs:

* `payoff_matrix.csv`: A 198 × 8 empirical payoff matrix containing mean balanced accuracy. Rows represent defender configurations, and columns represent attacker classifiers.
* `payoff_matrix_std.csv`: Cross-validation standard deviations corresponding to the entries in `payoff_matrix.csv`.
* `nash_equilibrium.json`: Mixed-strategy equilibrium results, robustness statistics, and attacker-cost calculations.
* `pareto_frontier.csv`: The empirical privacy-cost Pareto frontier for the defender.

### Interpretation of the Equilibrium Output

The defender's mixed strategy is represented across all 16 donor-labeled rows in the equilibrium output. Donor-based injection is independent of δ. Therefore, rows that differ only in their δ labels represent duplicate strategies.

Aggregating the probabilities of the eight δ-labeled rows associated with each window size produces the two donor configurations reported in the paper:

* Donor injection with `w = 60 s`: **0.7245**
* Donor injection with `w = 10 s`: **0.2755**

Per-configuration attacker rankings can be reconstructed by sorting each row of `payoff_matrix.csv` in descending order of balanced accuracy.

## Packet-Capture Data

The raw IEEE 802.11 packet captures are not included in this repository because they were collected in a residential environment and may contain privacy-sensitive metadata.

The captures may be made available for research purposes upon reasonable request to the corresponding author.

Access may be subject to applicable privacy, institutional, and data-sharing requirements.

## Environment

The experiments were conducted using Python 3.11.4.

Install the exact package versions listed in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

Deployment instructions for HPC and SLURM environments are provided in [`DEPLOY.md`](DEPLOY.md).

## Citation

Please cite the associated paper when using this repository:

```bibtex
@article{alghamdi2026game,
  title   = {Game-Theoretic Obfuscation of Wi-Fi MAC-Layer Traffic Against IoT Device Fingerprinting Attacks},
  author  = {Alghamdi, A. and Alyami, M. and Alqurashi, I. and Zou, C.},
  journal = {Sensors},
  year    = {2026}
}
```

The citation will be updated with the volume, issue, article number, and DOI when the final publication metadata becomes available.
