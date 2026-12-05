# BLOCKERS

## B1 — AGENTS.md had no content (RESOLVED, Loop 0)

`AGENTS.md` was a single pointer line. It was restored with the full Trust Lab rules,
strategy, honesty rules, state-file protocol and milestones. Verified present on disk in
Loop 0/1. No longer blocking.

## B2 — TensorFlow import failure (RESOLVED / false alarm, Loop 1)

Earlier claim that `import tensorflow` fails with a DLL error was based on running a
different interpreter (the Microsoft Store `python` shim / a misidentified venv). Using
`venv/Scripts/python`:

- tensorflow 2.21.0, keras 3.15.1, numpy 2.4.6, opencv 5.1.0.95, pillow 13.0.0,
  streamlit 1.67.0 — all match `requirements.txt` exactly.
- `import tensorflow` succeeds; `load_model("model/traffic_sign_model.keras")` succeeds;
  input (None, 32, 32, 3), output (None, 43).
- Full test-set evaluation runs (accuracy 0.957641, n=12,630).

No environment work needed. The earlier "broken venv" entry in STATUS.md was corrected.

## B3 — Test set is NOT fully held out (OPEN, Loop 1)

`eval_m1.py --leakage-check` found 8 of 12,630 test images are byte-identical to train
images (all class 14 / Stop, recording track 00023). Hashing cannot rule out further
temporal leakage (same recording/track across splits) or augmented variants, so the
true overlap is a lower bound. Impact: reported held-out accuracy (0.957641) may be
slightly inflated; M1 accuracy should be reported with this caveat. Not fixable by
code alone — requires a documented, reproducible split policy (future milestone).

## B4 — Model provenance / two weight sets (OPEN, from discovery)

`traffic_sign_model.keras` and `traffic_sign_model_graphs.keras` are the same size
(3,879,512 bytes) but were produced by separate runs; weights are not proven identical.
Metrics in `results/` come from the first file; training curves from the second.
Not addressed in M1.
"""