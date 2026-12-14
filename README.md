# WAIT: Waiting-Aware I/O Tiering for Lustre

Code, workloads and measurements for the journal version of the WAIT paper.
WAIT places the files a parallel job waits on onto Data-on-MDT (DoM) or the
flash pool of a Lustre file system, within a budget, from what a language model
reads in the job's source. All runs were on TRUBA (barbun nodes, `/arf`).

The journal version is on the branch `main`. The conference version is on the
branch `conference`.

## Layout

- `wait/`: the value model, the allocators, the harness and the workloads
  (`experiments/`).
- `programs/image_pipeline/`: the image pipeline.
- `agent/`: the reader, its evaluation and the rewritten variants of S1 to S3.
- `scripts/`: SLURM scripts. Each header has the commands that were run.
- `out/ledgers/`: one JSON line per measured cell. `out/profiles/`: what was
  parsed from the Darshan logs. `out/inputs/`: what the timed runs read.
  `out/results/`: the numbers in the paper.
- `labels/`: the reader's answers.
- `analysis/`: from ledgers to results. `paper/`: from results to the tables
  and figures.

The Darshan logs and the Imagenette archives are not included.

The profile of S3 has Darshan on the consumer only, because Darshan on the producers slows the
writes that set the window. Its Default cells drop units like a run without Darshan on the same
day (`out/ledgers/plain_s3_32.jsonl`, compared in `out/results/s3_profile_check.csv`). The earlier
profile with Darshan on all ranks dropped no unit and gave the same picks
(`out/ledgers/check_s3_all_ranks.jsonl`, `out/profiles/check_s3_all_ranks.csv`).

## Names in the code

| Paper | Code |
|---|---|
| barrier, hidden, deadline workloads | S1, S2, S3 (`s1_barrier`, `s2_hidden`, `s3_deadline`) |
| forcing workload | S6 (`s6_forcing`), ledgers `forcing_probe_*` (the `_probe` files hold the disk check); their `compute_ms` field is from an older version, and every run used 64 hashes |
| small network, MobileNet | `tiny`, `mobilenet` |
| Default | `default` (S1 to S3), `default_home` (forcing, image) |
| Counts | `heuristic` (S1 to S3 ledgers), `counts_profile` (forcing), `counts` (image) |
| Time per byte | `tpb` |
| WAIT | `wait` (S1 to S3, DoM only), `wait_menu` (forcing, image, DoM and flash) |

## Regenerate the results

From the repository root, with Python 3.9 or later (matplotlib for the figures):

```bash
python3 -B analysis/read_cost.py       # Table 1 and out/inputs/layout_costs.json
python3 -B analysis/constructed.py     # Table 2, constructed workloads
python3 -B analysis/timed.py           # Table 2, last three rows, and Table 3
python3 -B analysis/readings.py        # Table 4
python3 -B paper/tables.py             # paper/tables/*.tex
python3 -B paper/fig1_placement.py     # Fig. 1, a schematic
python3 -B paper/fig2_savings.py       # Fig. 2
```

`analysis/profiles.py`, `analysis/dom_saving.py` and
`analysis/image_profiles.py` made the committed inputs. The first needs the
Darshan logs on TRUBA.

The readings in `labels/` were made with Claude Code, logged in, from the
repository root. Existing readings are kept, so the command only fills gaps:

```bash
python3 -B -m agent.stage3
```

## Tests

```bash
python3 -B -m unittest discover -s tests -t .
```
