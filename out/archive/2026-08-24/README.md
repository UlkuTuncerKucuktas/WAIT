# Campaign of 2026-08-24 (the submitted paper's data)

Everything the BAŞARIM 2026 submission reports: 475 ledger rows measured at
revision `4a6f073` between 19:56:59 and 20:17:46 UTC on 2026-08-24 (SLURM jobs
6281918-6281941, logs in `logs/`), the 80 classifier labels, the tables and
figure data `analysis/report.py` produced from them, and the `constants.json`
the scenarios were allocated with.

That `constants.json` was refitted in the working tree and not committed at
`4a6f073`. The revision's own file has different savings (4 KiB read/write
471,885 / 253,496 ns, against 681,882 / 423,194 ns here), and `git_rev` at that
revision did not mark a dirty tree. To reproduce these rows, use the code of
`4a6f073` with this `constants.json`, which is also committed as
`0035a47:constants.json` and `2db04d6:constants.json`.

It is kept unchanged.  The revision after it fixes defects that affect how these
numbers were produced -- a fixed arm order, promotion of the earliest files only,
S3's deadline check before rather than after the last read, S1's per-rank
rounding, and two jobs that shared nodes -- so the current `out/` is a fresh
campaign (2026-10-05, 539 rows, commit 9cd6cc3), not an edit of this one. It ran
with those fixes plus two later ones (65e5cfb, aea2ac5): A2 rows carry `git_rev`
39a32c8, A6 rows aea2ac5, and all other rows 241b77a.  `analysis/report.py` reads
only `out/ledgers/*.jsonl`, so nothing here is mixed into it.
