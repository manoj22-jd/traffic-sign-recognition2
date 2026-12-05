# DECISIONS — Trust Lab (append-only)

Records decisions made during the loop protocol. AGENTS.md holds the rules/strategy;
this file holds project-specific decisions and their rationale.

## Loop 0 — State files initialized (2026-12-05)

- Restored `AGENTS.md` with full Trust Lab rules and milestones (was a pointer line).
- Recorded discovery findings in `STATUS.md` (environment, files, model, dataset,
  known inconsistencies). Environment claim later corrected in Loop 1.

## Loop 1 — M1 Eval core (2026-12-05)

- **D1 (approved):** Store accuracy as a 0-1 float (e.g. 0.9581) in `eval_metrics.json`.
  Implemented: `accuracy = 0.957641`.
- **D2 (approved):** Keep the leakage check inside `eval_m1.py` behind `--leakage-check`.
  Implemented: `leakage_check()` runs only when the flag is passed.
- **D3:** `MODEL_PATH`, `DATASET`, `RESULTS` resolved via `os.path.dirname(__file__)`
  (absolute paths) so the script runs from any cwd; `os.chdir(ROOT)` also done so the
  imported `predict` module's cwd-relative `MODEL_PATH` resolves.
- **D4:** Full evaluation uses batched `model.predict` (mirroring `evaluate.py`) rather
  than per-image `predict.predict_file`, for speed; the smoke test exercises
  `predict.predict_file` on 10 images to verify the predict path works.
- **D5:** Leakage detection uses MD5 of raw file bytes plus MD5 of the resized 32x32
  RGB array, plus filename/path overlap, internal test duplicates, and per-class counts.
  Result: 8 exact duplicates found (class 14 / Stop, track 00023). Hashing is a lower
  bound; temporal leakage is not ruled out (see BLOCKERS.md B3).
- **D6:** No changes to `app.py`, `predict.py`, or `evaluate.py` (per instruction).
- **D7:** `DECISIONS.md` was previously overwritten with a copy of `AGENTS.md` content
  (Loop 0 mistake). Replaced with this decisions log; no unique decisions were lost.
"""