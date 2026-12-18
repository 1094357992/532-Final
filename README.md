# HydroGate: Evidence-Bounded Maintenance Decisions (ECE 532 final project)

Yilong Peng, graduate track. Repository: https://github.com/1094357992/532-Final

HydroGate turns 17 multi-rate sensor channels from the UCI #447 hydraulic test rig into typed
component-condition claims. Each claim carries provenance and a risk tier. A maintenance action is
licensed only after every obligation for that tier passes; otherwise the system repairs, requests
evidence, hands off, or defers.

| Obligation | Source | medium (schedule) | high (continue) | critical (stop) |
|---|---|:-:|:-:|:-:|
| O1 per-channel integrity | checker C1 | ✓ | ✓ | ✓ |
| O2 cross-modal physical balance | checker C2 | | ✓ | ✓ |
| O3 calibrated confidence ≥ τ (0.80 / 0.90 / 0.95) | A2 | ✓ | ✓ | ✓ |
| O4 causal signature matches grade | A3 | | | ✓ |
| O5 singleton conformal set | A2 | | ✓ | ✓ |

C2 uses only measured channels (relations on the virtual signals CE, CP, SE are excluded as circular;
the old C2 is still evaluated as `G_C2_virtual` for comparison). Whether C2 also vetoes medium-tier
claims, and whether repair needs C1 to isolate exactly one sensor (repair guard), is chosen per seed by
a held-out-family protocol: candidates are compared on calibration blocks with injected offset and spike
faults only, and every other fault family stays held out (`tuning` in the configs).

Comparisons in every run: B0 always act; B1 fixed confidence; B1_sgr selective guaranteed risk
(Geifman & El-Yaniv, 2017); B2 confidence + conformal singleton; B3 physics-free anomaly gate
(Mahalanobis conformal p-value on the A1 features); ablations without C1, C2, or the A3 signature.
Faults: dropout, stuck, offset, gain, time shift, spikes, slow drift, two simultaneous faults, and a
checker-aware adversarial bias.

## Reproduction gate (CPU only, no network)

Python 3.13 is required. Run every step with the project environment (`.venv`): system Python does not have
the packages, and `src.run` / `src.evaluate` then fail with `ModuleNotFoundError: No module named 'yaml'`.

**Linux / macOS (bash):**

```bash
python3.13 -m venv .venv && . .venv/bin/activate
pip install --require-hashes -r requirements.lock     # exact, hashed pins (requirements.txt = top-level pins)
pytest -q
python -m src.run --config config/smoke.yaml --device cpu
python -m src.evaluate --config config/cpu.yaml --device cpu
python -m utilities.verification.validate --strict experiments/receipt.json
```

**Windows (PowerShell):** run the lines one at a time. Windows PowerShell does not accept `&&`, and
`.venv/bin/activate` exists only on Linux and macOS. Calling `.venv\Scripts\python.exe` directly avoids
activating the environment, which PowerShell's script policy may block.

```powershell
python --version                      # must print Python 3.13.x
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --require-hashes -r requirements.lock
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m src.run --config config/smoke.yaml --device cpu
.\.venv\Scripts\python.exe -m src.evaluate --config config/cpu.yaml --device cpu
.\.venv\Scripts\python.exe -m utilities.verification.validate --strict experiments/receipt.json
```

Expected: `11 passed`; the smoke run takes about 15 s; the full CPU evaluation about 43 min (two workers);
the validator prints `VALID — project run ...`. Each run rewrites the files under `experiments/`, so the
committed results are the ones the report quotes; run the gate in a separate clone if you want to keep them.

The dataset archive is bundled in `data/`. On first use, `run`/`evaluate` check its SHA-256 against
`data/manifest.json`, unpack it into `data/raw/`, and check every file hash (fail closed on any mismatch).
`python scripts/fetch_data.py` does the same step explicitly.

Each run writes `receipt.json`, `audit.json`, `compute.json` (wall time, peak memory), and
`trace.jsonl.gz` (every decision) to `experiments/<run_id>/`, and mirrors the latest run to
`experiments/`. `python -m src run|evaluate ...` is an equivalent spelling.

`python scripts/summarize.py experiments/cpu/audit.json` writes `summary.md`, `summary.json`, and the
figure `fa_vs_cov.png` (false admission vs. coverage on held-out faults, with 95% CIs; the plotted numbers
are in `fa_vs_cov.json`; `python scripts/make_figure.py` draws only the figure). The summary covers,
per fault family, mean false admission, coverage, and unnecessary deferral with bootstrap 95% CIs,
the tuned configuration per seed, false admission by true component condition, and the C2 false-flag
rate by true condition on clean cycles.

`python scripts/make_curves.py experiments/cpu/trace.jsonl.gz` draws `risk_coverage.png` (and
`risk_coverage.json`): selective risk vs. coverage when one confidence threshold is swept, for
confidence-only, conformal, gate, and gate + repair, on clean cycles and on held-out faults. It reads
only the decision trace, so no rerun is needed.

`python scripts/ablate_checks.py experiments/cpu` writes `check_ablation.json`: the gate re-applied with
every subset of C1, C2, and A3 (with and without repair), with false admission, coverage, miss rate, and
false-alarm rate per fault family (report Table 6). `python scripts/confusion_matrix.py experiments/cpu`
writes `confusion_matrix.json`: TP / TN / FP / FN for B0, B1, B1-SGR, B2, B3, the gate, and HydroGate,
where positive means the claim is blocked (report Table 7). `python scripts/breakdowns.py experiments/cpu`
writes `breakdowns.json`: the final route of every claim per fault family, false admission and coverage per
risk tier, and the two worked decisions (report Tables 4, 8, 9). All three read only the decision trace
(about 10 s each).

## Report and poster

- Final report: `docs/report/HydroGate_Final_Report_YilongPeng.pdf` (6 pages, references and reproducibility appendix included).
- Report source: `docs/report/source/` (`report.tex`, figures, and `make_numbers.py`). Every number and table in the
  report is generated from the run outputs: `python docs/report/source/make_numbers.py experiments docs/report/source/numbers.tex`,
  then compile `report.tex` with pdfLaTeX.
- Poster: `docs/poster/HydroGate_Poster_YilongPeng.pdf` (44 x 34 in) and the editable `.pptx`.
- Progress-gate demonstration (2026-12-01): `docs/progress/HydroGate_gate_demonstration.pdf`; progress review: `HydroGate_progress_review.pdf`.

## Layout

| Path | Contents |
|---|---|
| `config/` | `smoke.yaml` (fast end-to-end check), `cpu.yaml` (full CPU evaluation) |
| `data/` | UCI #447 archive (CC BY 4.0, unmodified; see `data/README.md`), `manifest.json` (SHA-256 of archive and files) |
| `src/` | `data`, `features` (A1), `model` (A2), `causal` (A3), `checkers` (C1, C2), `baselines` (SGR, anomaly), `gate`, `inject`, `pipeline`, `receipt` |
| `utilities/verification/` | course `schema.py` + `validate.py` (verbatim from the A2 release), `trace_audit.py` (ours) |
| `tests/` | exhaustive fail-closed gate test, checker, baseline, and manifest-tamper tests, bit-identical replay test |
| `experiments/` | receipts, audits, compute records, decision traces for `smoke` and `cpu` |
| `docs/` | final report (`report/`, with LaTeX source), poster (`poster/`), progress-gate demonstration (`progress/`), data-access confirmation, scale-up note (none requested) |

## Graduate-track requirements

- Two independent checkers: `src/checkers.py` (C1 per-sensor integrity, C2 physics relations).
- Invariant: no `act` without an executed PASS on every tier obligation. Enforced in `src/gate.py`,
  tested in `tests/test_gate.py`, re-checked from the trace by `utilities/verification/trace_audit.py`.
- Failure injection: `src/inject.py` (dropout, stuck, offset, gain, time shift, spikes, drift),
  two-sensor faults and the adversarial bias in `src/pipeline.py`, plus fabricated-claim injection.
- Repair: drop-one-sensor models in `src/pipeline.py`.
- Reproducibility appendix: in the final report.

Data: Helwig, Pignanelli & Schütze, *Condition monitoring of hydraulic systems* [Dataset], UCI, 2015,
https://doi.org/10.24432/C5CW21 (CC BY 4.0).
