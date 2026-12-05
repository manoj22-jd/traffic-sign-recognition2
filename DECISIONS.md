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

## Loop 2 — M2 Calibration + Abstention (2026-12-05)

- **D8 (approved):** Split `dataset/Train.csv` 80/20 (train/val) with seed 42,
  stratified by class, via numpy (scikit-learn not installed and no network).
  n_train=31,367, n_val=7,842.
- **D9:** No scipy/sklearn available; temperature fit via dependency-free
  golden-section search on T in [0.1, 10.0] minimizing NLL. Result T=0.4884.
- **D10:** Logits recovered from softmax output as log(clip(p,1e-12,1)) (shift
  invariant, so temperature scaling is equivalent to true temperature scaling).
- **D11:** ECE uses 15 equal-width confidence bins. ECE before=0.00720,
  after=0.00104 on the validation set.
- **D12:** Abstention threshold chosen on validation to maximize coverage subject
  to accepted accuracy >= 0.95. Result tau=0.2910, val coverage=1.0 (degenerate:
  the 95% target is trivially met by accept-all because val accuracy is 99.71%).
  Threshold is therefore the minimum validation confidence; on the test set this
  abstains ~0.01% of images. Documented as a limitation of the (training-derived)
  validation set.
- **D13:** Applied T and tau to the test set: coverage_on_test=0.99992,
  accuracy_on_test_at_threshold=0.95772, n_test=12,630. Results saved to
  `results/calibration.json`.
- **D14:** Did not modify `app.py`, `predict.py`, or `evaluate.py`.

## Loop 3 — M3 Corruption Engine + Curves (2026-12-05)

- **D15 (approved):** Abstention target changed from accuracy (>=0.95) to
  coverage (accept top 95 %, abstain bottom 5 %) on the validation set.
  Result tau=0.999018, val coverage=0.9500, val acc at tau=1.0, test
  coverage=0.8712, test acc at tau=0.9932. Fixes degenerate M2 threshold.
- **D16:** New script `corrupt_m3.py`. Six corruptions (fog, glare, blur, rain,
  occlusion, JPEG) at severity 0..5, applied to 32x32 model inputs. T=0.4884.
- **D17:** Determinism via fixed seeds; verified by `--test-determinism` flag
  (all 6 x 6 byte-identical).
- **D18:** Sample of 500 test images (seed 42, sorted indices). Results saved to
  `results/degradation_curves.json` with n_test_images, timestamp, data arrays.
- **D19:** Did not modify `app.py`, `predict.py`, or `evaluate.py`.

## Loop 5 — M5 Model Card + Docs (2026-12-05)

- **D20:** Rewrote `pages/2_Model_Information.py` to load accuracy from
  `results/eval_metrics.json` instead of hardcoding 95.76 %; macro/weighted F1 parsed
  from `results/classification_report.txt` rather than hardcoded.
- **D21:** Parameter count not claimed (not persisted as artifact); architecture summary
  taken from `train_model.py` and verified against loaded model input/output shapes.
- **D22:** Limitations list sourced from BLOCKERS.md (B3, B4) and loop reports; failure
  atlas marked not-yet-implemented (no artifact) rather than mocked.
- **D23:** README updated with Trust Lab scope, run instructions, eval-script commands,
  verified results table with sources, and limitations; unbacked "Validation accuracy
  99.29 %" claim qualified/removed.
- **D24:** Did not modify `app.py` (still hardcodes metrics) — out of scope for this slice.

## Loop 6 — M7 Final Polish: dynamic metrics in app.py (2026-12-05)

- **D25:** `app.py` now reads accuracy, n, n_correct, evaluated_at from
  `results/eval_metrics.json` and macro F1 from the `macro avg` row of
  `results/classification_report.txt` via a single `_load_metrics()` helper.
- **D26:** Hardcoded fallback values are "95.76 %" (accuracy), "0.940" (macro F1),
  "12,630" (n), "12,095" (n_correct). If either source file is missing/unreadable, a
  visible `st.warning(...)` is shown above the metric cards naming the failed file(s).
- **D27:** Two extra transparency metrics added: "Test images (n)" and "Correct
  predictions"; plus an "Evaluated at" caption from `evaluated_at`.
- **D28:** `app.py` compile-checked (`py_compile`, exit 0); no Streamlit runtime smoke
  run in this loop.
