\# AGENTS.md — Trust Lab: Traffic Sign Recognition



You are building on an existing Streamlit traffic sign recognition app.

This file is ground truth. Read it at the start of every loop. Update the

state files at the end of every loop. Never invent results.



\## 1. Project ground truth

A traffic sign recognition web app, currently Streamlit, already deployed.

Current UI: tabs "Image Recognition", "Model Information", "About Team".



\## 2. Unknowns — do not guess

\- Whether the test set is truly held out; possible leakage.

\- Hosting limits, team, audience, deadline, country focus.

\- Whether the model survives corruption. Assume it is NOT production-ready.



\## 3. Strategy: Trust Lab

Stop being "another sign classifier demo." Become "the app that honestly

shows where sign recognition breaks and refuses to guess."

\- Corruption engine: fog, glare, blur, rain, occlusion, JPEG; deterministic; severity 0–5.

\- Calibrated confidence: temperature scaling fit on a validation split.

\- ACCEPT/ABSTAIN badge: reject threshold chosen on validation.

\- Degradation curves: precomputed offline, cached as JSON.

\- Reliability diagram + ECE before and after calibration.

\- Failure atlas: embeddings → UMAP, precomputed.



\## 4. Honesty rules

\- Never fake accuracy numbers. No "accurate", "safe", or "production-ready" wording.

\- Label every simplification: "hand-placed occlusion patch, not an adversarial attack".

\- Mock data must show a visible MOCK badge until replaced.

\- Cut: voice output, LLM chat, theming, live webcam.



\## 5. State files at repo root

\- DECISIONS.md, STATUS.md, BLOCKERS.md, TODO.md



\## 6. Loop protocol

Plan → Build → Test → Measure → Fix → Record → Repeat.

Pick ONE milestone slice, make small commits, run tests, measure only real values, append a report to STATUS.md.



\## 7. Milestones

M1 Eval core: model loads; predict works on 10 images; eval script runs on test set and reports held-out accuracy with n; check leakage.

M2 Calibration + abstention: temperature fit; ECE before/after; threshold chosen.

M3 Corruption engine: 6 corruptions; determinism tests; curves cached with n and timestamp.

M4 Trust Lab UI: upload → corrupt → predict → calibrated top-3 → ACCEPT/ABSTAIN → charts.

M5 Model card + failure atlas: real metrics with n and source; limitations list.

