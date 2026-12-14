# WAIT: Waiting-Aware I/O Tiering for Lustre

Code, workloads and measurement data for the paper *WAIT: Waiting-Aware I/O
Tiering for Lustre* (BAŞARIM 2026).

## Which data is which

- `out/` holds the campaign of 2026-10-05 (539 ledger rows, SLURM jobs
  6447812-6448246) that the revised paper reports. The tables and figure data in
  `out/tables/` and `out/figures/` are generated from `out/ledgers/` by
  `analysis/report.py`, and `labels/` holds the 80 language-model readings used
  in the revised paper.
- `out/archive/2026-08-24/` holds the campaign the submitted version reported
  (475 rows), kept unchanged. Its README explains why it was superseded.
- `out/platform/` records the filesystem layout and node hardware.

The revised paper's artifact is the branch `conference` of this repository; the journal version is on `main`.

## Layout

- `wait/`: the value model and allocator (`model.py`, `advisor.py`,
  `policies.py`, `arms.py`), the measurement harness (`campaign.py`, `ranks.py`,
  `lustre.py`, `probe.py`) and the experiments (`experiments/`).
- `agent/`: the language-model reader (`classify.py`) and its evaluation
  (`stage3.py`).
- `analysis/report.py`: tables, figure data and `constants.json` from the ledgers.
- `scripts/`: SLURM job scripts for TRUBA (`submit.sh`, `submit_scenario.sh`,
  `constants.sh`).
- `tests/`: `python3 -B -m unittest discover -s tests -t .` (the agent tests need
  the `anthropic` package).
