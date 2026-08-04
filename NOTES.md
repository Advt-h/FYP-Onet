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
