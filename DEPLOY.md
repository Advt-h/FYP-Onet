# Deploying

Backend → Hugging Face Docker Space (free CPU tier, 16 GB RAM).
Frontend (`frontend-react/`) → Vercel (free).

Do the backend first: the frontend needs its URL.

## 0. Before you start

From `backend\`, with the venv active, everything should pass:

```
pytest
```

## 1. Backend on Hugging Face

**Create the Space.** On huggingface.co, go to **New Space**.

- Name: `career-growth-api`
- SDK: **Docker**, template **Blank**
- Hardware: **CPU basic** (free)
- Visibility: **Public**. The browser calls this API directly, and a private Space would require a Hugging Face login on every request.

A public Space means its files are public. The upload command below excludes
`.env`, every `*.db` file and `tests/`, which holds real resumes. Do not
remove those excludes.

**Add the settings.** In the Space, open **Settings → Variables and secrets**.

| Name | Type | Value |
|---|---|---|
| `SECRET_KEY` | Secret | A new random value. Generate one with `python -c "import secrets; print(secrets.token_urlsafe(48))"` and don't reuse your local one. |
| `GROQ_API_KEY` | Secret | Your Groq key |
| `GITHUB_TOKEN` | Secret | Optional. Raises the GitHub rate limit. |
| `CORS_ORIGINS` | Variable | `http://localhost:3000` for now. You'll set the real value in step 2. |

**Upload.** Create a **Write** token under huggingface.co → Settings → Access Tokens, then run:

```
cd backend
hf auth login
hf upload YOUR_HF_USERNAME/career-growth-api ..\requirements.txt requirements.txt --repo-type=space
hf upload YOUR_HF_USERNAME/career-growth-api . . --repo-type=space --exclude ".env" "*.db" "*.db.bak" "before_fix.json" "tests/*" "venv/*" "*__pycache__*" ".pytest_cache/*"
```

Upload `requirements.txt` first. Every upload triggers a rebuild, and the
Dockerfile needs that file.

If `hf` isn't recognised, use `huggingface-cli login` and `huggingface-cli upload` with the same arguments.

**Wait for the build.** Follow it under the Space's **Logs** tab. The first
build takes roughly 15–25 minutes: it installs torch, downloads CareerBERT and
pre-computes the skill-embedding cache (the `[warmup]` lines). It's ready when
the status reads **Running**.

**Check it.** Open these in a browser:

- `https://YOUR_HF_USERNAME-career-growth-api.hf.space/health` should show `{"status":"ok"}`
- `https://YOUR_HF_USERNAME-career-growth-api.hf.space/docs` should show the API docs

## 2. Frontend on Vercel

1. Push your current code to GitHub.
2. On vercel.com, go to **Add New → Project** and import the repository.
3. Set **Root Directory** to `frontend-react`. Vercel detects Next.js on its own.
4. Under **Environment Variables**, add `NEXT_PUBLIC_API_URL` = `https://YOUR_HF_USERNAME-career-growth-api.hf.space`
5. Click **Deploy**, then copy the production URL, for example `https://career-growth.vercel.app`.
6. Back in the Space, set the variable `CORS_ORIGINS` to that URL. To keep local development working as well, use a comma-separated list: `https://career-growth.vercel.app,http://localhost:3000`. The Space restarts on its own.

`NEXT_PUBLIC_API_URL` is compiled into the frontend at build time. If you change it, redeploy on Vercel.

## 3. Smoke test (on the Vercel URL)

Register, fill in Onboarding, upload a resume, pick a role, then click
**Generate recommendation**. The first run after a restart is slow (about
30–60 s) while spaCy and SkillNER load.

## Known limitations (worth stating in the report)

- **Accounts reset when the Space restarts.** SQLite lives on the container
  disk, which a redeploy, a settings change, or waking from sleep wipes. To
  keep data, point `DATABASE_URL` at a free Postgres (for example Neon) and
  add `psycopg2-binary` (already in `requirements.txt`). The code reads the URL
  from the environment, so no edits are needed, but the migrations have only
  been tested on SQLite. Try it before relying on it.
- **The Space sleeps after about 48 h without traffic.** The first request
  after that wakes it, which takes a few minutes.
- **Live job listings are often empty.** LinkedIn usually blocks scraping from
  cloud IP addresses.
- **No Ollama on the host.** If Groq is unavailable, the report falls back to
  the deterministic template.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| The browser console shows a CORS error | `CORS_ORIGINS` must match the Vercel URL exactly, including `https://`. |
| You're sent back to login right after logging in | `SECRET_KEY` changed or the Space restarted. Register again. |
| The build fails at `[warmup] downloading CareerBERT` | A temporary Hugging Face Hub problem. Click **Restart / Factory rebuild**. |
| The build fails while installing torch | Remove the CPU-index line in `backend/Dockerfile` and keep plain `pip install --user torch==2.13.0`. |
