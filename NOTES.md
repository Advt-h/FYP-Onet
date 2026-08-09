# Project Notes

## Run Backend
```bash
# from project root, with venv activated
uvicorn backend.app.main:app --reload
```

## Run Frontend
```bash
# in a separate terminal, from project root
streamlit run frontend/streamlit_app.py
```

## Git Commands
```bash
git status
git add <file>
git commit -m "message"
git push origin main
git pull origin main
git log --oneline -10
```
Remote: `origin` -> https://github.com/Advt-h/onet-finalyear.git

## OTT Scoring Formula — tau (τ) and epsilon (ε)
Defined in [backend/app/ott/sinkhorn.py](backend/app/ott/sinkhorn.py) (`reg` = epsilon, entropic regularization) and used via defaults in [backend/app/services/recommender.py](backend/app/services/recommender.py).

- **tau (τ) = 1.0** — controls how strictly marginals (row/col sums) are enforced.
  - τ → ∞ recovers balanced OT (exponent → 1)
  - τ → 0 lets marginals drift freely (exponent → 0)
  - `exponent = tau / (tau + reg)`
- **epsilon/reg (ε) = 0.02** — entropic regularization strength on the cost matrix (`K = exp(-cost / reg)`).
  - Chosen after a sensitivity sweep: reg=0.1 over-diffused the transport plan; reg=0.02 restores meaningful spread (0.0186) with clean convergence.
- **num_iters = 1000** — Sinkhorn iteration cap (verified stable up to 2000 iters).

## Known Limitation — generic-word false positives in skill_extractor.py
The exact-match tier (`_FULL_PATTERNS`, [backend/app/services/skill_extractor.py](backend/app/services/skill_extractor.py) ~line 113) has no surrounding-context awareness. Some `FULL_VOCABULARY` entries are context-free generic English words that match ordinary sentence usage unrelated to their skill/technology meaning.

Confirmed examples from a real resume (Resume_Sisir_Elec.pdf, "Avionics Engineer" entry):
- `diameter` — exact_full match, score 100.0 (matched inside "propeller pitch/diameter")
- `reduce` — exact_full match, score 100.0 (matched inside "to reduce processing load")
- `testng` — genuine fuzzy match, score 92.31 (RapidFuzz matched a token like "testing" against the real testing-framework vocabulary entry "testng") — not part of this limitation, included for contrast.

Confirmed via a diagnostic comparing `extract_skills()` run on the full non-segmented EXPERIENCE blob vs. the Stage 2 segmented entry body in isolation — `diameter` and `reduce` appeared identically in both, ruling out Stage 2 section/entry segmentation as the cause. Pre-existing `skill_extractor.py` behavior.

Potential future fix: a stopword/generic-noun exclusion list for `FULL_VOCABULARY`, similar to the existing `STOPWORDS` set. Deferred until a validation pass across a broader resume sample scopes how many other generic-word vocabulary entries actually exist.
