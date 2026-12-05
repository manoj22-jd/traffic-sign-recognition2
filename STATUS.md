# STATUS — Verified Project State

Last updated: 2026-12-05. Everything below was read/observed directly from disk in this
session. Nothing here is copied from README claims unless it matches a file on disk.

## Phase

M3 CORRUPTION ENGINE COMPLETE (Loop 3) — `corrupt_m3.py` run; `results/degradation_curves.json`
generated; M2 abstention threshold fixed (coverage-targeted) and `results/calibration.json`
regenerated. Awaiting review before M4.

## Environment

- Project root: `C:\Users\manoj\TrafficSignRecognition_Final`
- Branch: `trust-lab`
- `git status`: clean (no modified/untracked files at audit time)
- Local venv is **Python 3.11.9** and is **working**: `venv/Scripts/python` imports
  `tensorflow 2.21.0`, `keras 3.15.1`, `numpy 2.4.6`, `opencv 5.1.0.95`, matching
  `requirements.txt` exactly. Model loads successfully. (The earlier "broken DLL"
  claim came from running a different interpreter; corrected in Loop 1.)
- Installed packages (venv) vs `requirements.txt` pins — they do **not** match:

  | Package | Installed | requirements.txt |
  | --- | --- | --- |
  | tensorflow | `2.21.0` | `tensorflow==2.21.0` |
  | keras | `3.15.1` | `keras==3.15.1` |
  | numpy | `2.4.6` | `numpy==2.4.6` |
  | opencv-python-headless | `5.1.0.95` | `5.1.0.95` |
  | pillow | `13.0.0` | `13.0.0` |
  | streamlit | `1.67.0` | `1.67.0` |

  Venv matches `requirements.txt` exactly; no DLL issue observed when using
  `venv/Scripts/python`. System `python` shim (Microsoft Store) is not usable.

## Files present

Root modules: `app.py`, `predict.py`, `evaluate.py`, `train_model.py`, `train_graphs.py`,
`sign_labels.py`, `test_class5.py`, `webcam_box.py`, `webcam_cnn.py`, `webcam_detect.py`,
`requirements.txt`, `requirement and sign_label.py`.

Pages (`pages/`): `1_Image_Recognition.py`, `2_Model_Information.py`, `3_About_Team.py`.

State/docs: `STATUS.md`, `TODO.md` (empty), `BLOCKERS.md`, `DECISIONS.md`,
`README.md`, `AGENTS.md`.

## Model files (verified)

- `model/traffic_sign_model.keras` — 3,879,512 bytes, dated 2026-11-27 11:18.
  **This is the file `predict.py`, `evaluate.py` and `eval_m1.py` load.** Loadability
  **verified in Loop 1**: loads under Keras 3.15.1; input shape `(None, 32, 32, 3)`,
  output `(None, 43)`. Evaluated on 12,630 test images.
- `model/traffic_sign_model_graphs.keras` — 3,879,512 bytes (identical size), dated
  2026-11-30 12:06. Written only by `train_graphs.py`. Nothing in the app reads it.

## Results artifacts (verified)

- `results/classification_report.txt` — 12,630 test images, test accuracy 95.76 %,
  macro F1 0.940, weighted F1 0.957. Dated 2026-11-28 18:43.
- `results/confusion_matrix.png` — dated 2026-11-28 18:43 (same evaluate.py run).
- `results/eval_metrics.json` — **new (Loop 1)**: accuracy 0.957641 (95.76 %), n=12,630,
  12,095 correct, 0 skipped; smoke test 10/10 passed.
- `results/leakage_report.json` — **new (Loop 1)**: 8 of 12,630 test images are byte-identical
  to train images (all class 14 / Stop, track 00023); no filename/path overlap; no internal
  test duplicates.
- `results/accuracy.png`, `results/loss.png` — dated 2026-11-30 12:06 (train_graphs.py).
- No JSON metrics file exists anywhere in `results/`. Metrics live only in the .txt report
  and are hardcoded as strings in `app.py` / `pages/2_Model_Information.py`.

## Dataset (verified)

- `dataset/Train/` — 43 class subfolders (`0` … `42`).
- `dataset/Train.csv` — columns `Width,Height,Roi.X1,Roi.Y1,Roi.X2,Roi.Y2,ClassId,Path`.
- `dataset/Test/` — 12,630 flat PNGs (`00000.png` …) with **no** per-class subfolders.
- `dataset/Test.csv` — same 8 columns incl. `ClassId`; 12,630 data rows. This is the
  label source used by `evaluate.py`.
- `dataset/Meta/` + `dataset/Meta.csv` — clean icon images used by the UI sample picker.

## Known inconsistencies (observed, not fixed)

1. **Metrics and graphs come from two different trained models.** The report and confusion
   matrix (Nov 28) were produced from `traffic_sign_model.keras`; the curves (Nov 30) come
   from `traffic_sign_model_graphs.keras`. The Model Information page presents them together
   as if from one training run.
2. **Both .keras files are byte-for-byte the same size** (3,879,512 bytes). This only
   proves the architecture/serialization is identical; the parameter count was *not*
   measured and the weights are not proven identical. Both were produced by separate runs
   of the same architecture (one per script), so treat them as different weight sets until
   compared.
3. **README "Validation accuracy 99.29 %"** has no artifact backing it on disk
   (`train_model.py` prints that number to stdout only; it was never saved).
4. `app.py` and `pages/2_Model_Information.py` hardcode 95.76 % / 0.940 / 0.957 rather
   than reading `results/classification_report.txt`. They agree with the report today but
   will silently drift if the model is retrained.
5. `requirements.txt` lists `opencv-python-headless==5.1.0.95`, which does not look like a
   real OpenCV release version (OpenCV 5.x is not released at this pin). Not verified by
   install; flagged for checking.
6. Stray/unwired files at root: `webcam_box.py`, `webcam_cnn.py`, `webcam_detect.py`,
   `test_class5.py`, `requirement and sign_label.py` (a duplicate mashup of
   requirements + labels). None are imported by the app.
7. **Environment claim corrected in Loop 1.** `venv/Scripts/python` provides TF 2.21.0 /
   Keras 3.15.1 / numpy 2.4.6, matching `requirements.txt`; the model loads and the test
   set evaluates (accuracy 0.957641, n=12,630). Metrics in `results/` are reproducible on
   this machine via `eval_m1.py`. (The earlier claim of a broken venv was based on a
   different interpreter.)
8. `pages/2_Model_Information.py` has no `sys.path` problem but `page 1` inserts the root
   dir via `sys.path.append`; `predict.py` resolves `MODEL_PATH` relative to the **current
   working directory**, not the file, so launching Streamlit from another directory breaks
   model loading.

## Honesty rules and milestones

`AGENTS.md` restored with full Trust Lab rules and milestones (Loop 0). Honesty rules
and milestone checklist are available and were followed for this loop.

## Loop 1 — M1 Eval core (2026-12-05)

**Built:** `eval_m1.py` — loads model via `MODEL_PATH`/`DATASET`/`RESULTS` resolved with
`os.path.dirname(__file__)`; smoke-tests `predict.predict_file` on 10 images; evaluates
the full GTSRB test set; writes `results/eval_metrics.json`. Leakage analysis behind
`--leakage-check` flag writes `results/leakage_report.json` (file-byte + 32x32 content
MD5 hashing, filename/path overlap, internal test duplicates, class counts).

**Measured (real, on this machine):**
- Model: `model/traffic_sign_model.keras` loads (Keras 3.15.1); input (None,32,32,3),
  output (None,43).
- Smoke test: 10/10 images predicted, all correct, confidences ~1.0, no errors.
- Held-out test accuracy: **0.957641** (95.76 %), n=12,630, 12,095 correct, 0 skipped.
  Reproduces the historical 95.76 % reported in `results/classification_report.txt`.
- Leakage: 8 of 12,630 test images are byte-identical to train images (all class 14 Stop,
  track 00023: Test/00666, 02291, 03546, 03594, 04548, 09384, 09575, 11906 vs
  Train/14/00014_00023_*.png). No filename overlap, no path overlap, no internal test
  duplicates. This is a real, small held-out violation (same recording appears in both
  splits) and means the test set is NOT fully held out. Accuracy may be slightly inflated.

**Verification:** script ran twice (plain + `--leakage-check`); both JSON files written
and parsed; exit code 0. `app.py`, `predict.py`, `evaluate.py` were not modified.

**Limitations:** hashing only catches exact/near-exact duplicates; temporal leakage
(same recording/track across splits) and augmented variants are NOT ruled out. The 8
leaked images are a lower bound on leakage. Held-out status of the test set remains
unproven.

## Loop 2 — M2 Calibration + Abstention (2026-12-05)

**Built:** `calibrate_m2.py` — dependency-free (no scipy/sklearn). Splits
`dataset/Train.csv` 80/20 (seed 42, stratified by class, numpy), runs model on
val to get probabilities, recovers logits via log(clip(p)), fits T via
golden-section search, computes ECE (15 bins) before/after, chooses abstention
threshold on val (maximize coverage, accepted accuracy >= 0.95), applies T +
threshold to the test set, writes `results/calibration.json`.

**Measured (real, on this machine):**
- n_train=31,367, n_val=7,842, n_test=12,630; 0 skipped/unreadable.
- Temperature T = 0.4884 (lower bound widened to 0.1; optimum is interior).
- ECE before = 0.00720, ECE after = 0.00104 (val set, 15 bins).
- Abstention threshold tau = 0.2910; val coverage = 1.0000 (degenerate — see
  note); val accuracy at tau = 0.9971.
- Test: coverage_on_test = 0.99992, accuracy_on_test_at_threshold = 0.95772.

**Verification:** script ran to completion (exit 0); `results/calibration.json`
written and parsed; JSON contains all required keys. Deterministic given seed 42.

**Limitations / honesty:**
- Validation split is derived from the training data, not an independent held-out
  set; model was trained on the complementary 80%, so val metrics are optimistic.
- 95% abstention target is trivially met by accept-all on this easy val set
  (val accuracy 99.71%), so tau collapses to the minimum val confidence and
  abstention is effectively inactive (coverage ~100%). A stricter target or a
  genuinely held-out validation set would be needed for meaningful abstention.
- Test set held-out status unproven (BLOCKERS B3: 8 byte-identical train/test
  duplicates); test metrics carry that caveat.
- scipy/sklearn absent → split not bit-identical to sklearn's
  `train_test_split`; documented in JSON (`split_method`).
- `app.py`, `predict.py`, `evaluate.py` not modified.

**Phase update:** M2 calibration artifacts generated; awaiting review before M3.

## Loop 3 — M3 Corruption Engine + Curves (2026-12-05)

**Built:** `corrupt_m3.py` — six deterministic corruptions (fog, glare, blur, rain,
occlusion, JPEG) at severity 0..5 applied to 32x32 model inputs; temperature
scaling T=0.4884; determinism check (`--test-determinism`) verifying
byte-identical output across repeated calls. Writes
`results/degradation_curves.json`. Also fixed M2 abstention in `calibrate_m2.py`
to a coverage target (accept top 95 %, abstain bottom 5 %).

**M2 fix measured (real):**
- tau = 0.999018 (was 0.2910, degenerate accept-all).
- val coverage = 0.9500 (was 1.0000); val accuracy at tau = 1.0000.
- test coverage = 0.8712; test accuracy at threshold = 0.9932 (n_test=12,630).

**M3 measured (real, n=500 sample, seed 42, T=0.4884):**
Baseline (severity 0) accuracy = 0.9600, mean conf = 0.9854 for all corruptions.

- fog:     acc 0.9580/0.9380/0.9080/0.8800/0.8160 (sev 1..5); conf 0.9758..0.8844
- glare:   acc 0.9000/0.8340/0.7780/0.6400/0.2820; conf 0.9723..0.6747
- blur:    acc 0.9460/0.9240/0.8680/0.8020/0.7000; conf 0.9757..0.8747
- rain:    acc 0.5720/0.6720/0.3560/0.5180/0.2480; conf 0.9517..0.9403
- occlusion: acc 0.5400/0.1380/0.0460/0.0640/0.0540; conf 0.9574..0.8354
- jpeg:    acc 0.9460/0.9380/0.9420/0.9220/0.9040; conf 0.9798..0.9630

**Verification:** determinism check passed for all 6 corruptions x 6 severities;
`results/degradation_curves.json` written and parsed; exit code 0. Rain accuracy is
non-monotonic across severities (random drop placement); reported as measured.

**Limitations / honesty:**
- Corruptions applied to 32x32 model inputs, not original-resolution images.
- Occlusion is a hand-placed black patch, not an adversarial attack.
- Test set held-out status unproven (B3); metrics carry that caveat.
- Accuracy/confidence are calibrated (T=0.4884) but validation split is
  training-derived, so abstention/calibration remain optimistic.

## Loop 4 — M4 Trust Lab UI (single-image page) (2026-12-05)

**Built:** rewrote `pages/1_Image_Recognition.py` as the Trust Lab single-image view:
- resolves project root (chdir + sys.path) so `model/` and `results/` load from any cwd;
- loads `results/calibration.json` (T, tau) and `results/degradation_curves.json` (read-only, with visible fallback warnings if missing);
- decodes uploaded/sample images to RGB and displays them;
- runs the model via `predict.get_model`/`prepare_image`, applies temperature scaling
  (logit recovery + divide by T + softmax), shows top-3 calibrated predictions;
- ACCEPT/ABSTAIN badge using tau (ACCEPT if top-1 calibrated conf >= tau else
  "ABSTAIN: Model is not confident");
- "Degradation Curves" section plotting accuracy vs. severity for all 6 corruptions
  via `st.line_chart` (pandas, already a Streamlit dependency);
- honesty caveats (validation-derived calibration, held-out status unproven,
  hand-placed occlusion patch, 32x32 inputs).

**Not changed:** `app.py`, `pages/2_Model_Information.py`, `pages/3_About_Team.py`,
`predict.py`, and all result artifacts.

**Verification:** `venv/Scripts/python -m py_compile pages/1_Image_Recognition.py` passed
(exit 0). Streamlit runtime / end-to-end prediction was NOT executed in this loop
(no browser run); model loading and chart rendering remain to be smoke-tested
when the app is launched.

**Limitations:** corruption controls (interactive corrupt → predict) are deferred to a
later M4 slice; only the precomputed curves are shown. Calibration/abstention
remain optimistic (validation split derived from training data).

## Loop 6 — M7 Final Polish: dynamic metrics in app.py (2026-12-05)

**Built:** replaced the two hardcoded `st.metric` values in `app.py` with dynamic reads.

- Added `_load_metrics()` helper (top of `app.py`): reads accuracy, n, n_correct,
  evaluated_at from `results/eval_metrics.json`; reads macro F1 from the `macro avg`
  row of `results/classification_report.txt`.
- Replaced `"95.76 %"` / `"0.940"` with values computed from the JSON/text at runtime.
- Fallback: if `eval_metrics.json` is missing/unreadable, use "95.76 %"; if
  `classification_report.txt` is missing/unreadable, use "0.940". If either source is
  missing, show a visible `st.warning(...)` directly above the metric cards naming which
  file(s) failed.
- Added two transparency metrics: "Test images (n)" (12,630) and "Correct predictions"
  (12,095), both from `eval_metrics.json`, with the same hardcoded fallback.
- Added a "Evaluated at" caption from `evaluated_at` when available.

**Measured / verified (real):**
- `_load_metrics()` returns accuracy=0.957641 (n=12630, n_correct=12095, evaluated_at=
  "2026-12-05T12:01:10.981132") and macro_f1=0.940 when both files are present.
- Displayed strings: Test accuracy = "95.76 %", Macro F1 = "0.940", Test images (n) =
  "12,630", Correct predictions = "12,095".
- Compile check: `venv/Scripts/python -m py_compile app.py` — exit 0.
- Any streamlit runtime smoke / browser launch NOT run in this loop.

**Verification:** compile check passed; logic traced against the two result files on disk.

**Limitations:** app.py edit not yet reviewed in a running Streamlit session. If the result
files are deleted or renamed, the warning appears but hardcoded values persist — that is
intentional and consistent with the honesty rules.

## Loop 5 — M5 Model Card + Docs (2026-12-05)

**Built:** rewrote `pages/2_Model_Information.py` as a true Model Card; updated `README.md`.

- Model Card loads real accuracy (0.957641) from `results/eval_metrics.json` (n=12,630,
  12,095 correct, 0 skipped); macro/weighted F1 parsed from `results/classification_report.txt`.
- Lists limitations from BLOCKERS (B3: 8 leaked images class 14/Stop track 00023; B4: two
  weight sets) plus calibration-on-training-derived-split, coverage-targeted abstention,
  32x32 inputs, hand-placed occlusion, unbacked 99.29 % validation accuracy, missing
  failure atlas.
- Shows ECE before (0.0072) and after (0.0010) from `results/calibration.json`, plus T,
  tau, coverage, and leakage summary table.
- Shows input shape (32,32,3) and architecture summary; parameter count explicitly NOT
  claimed (not persisted as artifact).
- README now documents Trust Lab scope, how to run the app, how to run eval_m1.py /
  calibrate_m2.py / corrupt_m3.py (with flags), verified results table with sources, and
  full limitations. Removed unbacked "Validation accuracy 99.29 %" claim (qualified instead).

**Verification:** `venv/Scripts/python -m py_compile pages/2_Model_Information.py` passed;
module imports cleanly under venv (only Streamlit bare-mode warnings). README not
executed. Streamlit runtime smoke not run.

**Limitations:** failure atlas (UMAP embeddings) not yet implemented; app.py still
hardcodes metrics (out of scope for this slice).
