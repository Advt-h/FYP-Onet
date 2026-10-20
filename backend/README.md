---
title: Career Growth API
sdk: docker
app_port: 7860
pinned: false
---

# Career Growth System — backend API

FastAPI backend for the Agentic AI-Based Integrated Career Growth System:
resume parsing, deterministic skill extraction (ALIAS_MAP tiers + SkillNER),
and importance-weighted unbalanced optimal-transport skill-to-role scoring.

The block above is Hugging Face Space configuration; this folder is deployed
as a Docker Space. See `DEPLOY.md` at the repository root.

Run locally:

```bash
cd backend
python -m uvicorn app.main:app --reload
```

Interactive API docs at `/docs`.
