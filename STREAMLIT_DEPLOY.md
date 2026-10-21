# Deploying on Streamlit Community Cloud (free)

The Streamlit app (`frontend/streamlit_app.py`) is deployed, and the FastAPI
backend runs **inside it**: with `EMBEDDED_BACKEND = "true"` the app starts the
backend in a background thread on the same machine. One app, one link, free.

## 1. Before you push

From `backend\` with the venv active:

```
pytest
```

Expect 90 passed.

Make sure GitHub has everything the app needs, and nothing it shouldn't:

```
git status
git ls-files backend/data
```

- `git ls-files backend/data` must list the O*NET CSVs, `curated_ai_ml_roles_skills.csv`, `skill_resources.csv`, `technical_skills.csv` and `backend/data/skillner/*.json`. If any are missing, `git add` them.
- `git status` must **not** show `.env`, any `.db` file, `before_fix.json` or `.streamlit/secrets.toml`.

Then commit and push to GitHub.

## 2. Create the app

1. Go to **share.streamlit.io** and sign in with GitHub.
2. Click **Create app**, then deploy an app from GitHub.
3. Repository: your repo. Branch: `main`. **Main file path: `frontend/streamlit_app.py`**
4. Open **Advanced settings**:
   - **Python version: 3.11.** Required: your pinned packages (for example `numpy==1.26.4`) don't install on the default 3.12.
   - **Secrets**: paste this, with your own values:

   ```toml
   EMBEDDED_BACKEND = "true"
   SECRET_KEY = "paste-a-long-random-string-here"
   GROQ_API_KEY = "your-groq-key"
   ACCESS_TOKEN_EXPIRE_MINUTES = "720"
   # GITHUB_TOKEN = "optional: raises the GitHub rate limit"
   ```

   Generate `SECRET_KEY` with `python -c "import secrets; print(secrets.token_urlsafe(48))"`.

5. Click **Deploy**.

## 3. What to expect

- **First build:** about 10–20 minutes. It installs everything in `requirements.txt`, including PyTorch.
- **First start:** the page shows "Starting the backend and loading the AI models…" for a few minutes. It downloads CareerBERT the very first time, then loads spaCy, SkillNER and the models. Later visits are instant until the app goes to sleep.
- **Sleep:** after 12 hours with no visitors, the app sleeps. Anyone opening the link can wake it ("Yes, get this app back up!"), and the models load again (a few minutes). **On presentation day, open the link about 30 minutes before.**

## 4. If something goes wrong

Open the app, then **Manage app → Logs** (bottom right).

| Symptom | Fix |
|---|---|
| "This app has gone over its resource limits" / it keeps restarting | Out of memory. Add `CERTIFICATION_MODEL = "off"` to Secrets and reboot. This turns off the certification model and saves several hundred MB. Skill scores are unaffected; only the certifications list comes back empty. |
| Build fails while installing packages | Check the Python version is 3.11 (Settings → General). Then send me the last 30 lines of the log. |
| "The backend did not start" | Send me the log lines that start with `ERROR` or `Traceback`. |
| Registered accounts disappeared | The app restarted (after sleep or a reboot). SQLite lives on the app's disk, which isn't guaranteed to persist. Register again. List this as a known limitation. |

## Running locally (unchanged)

Two terminals, as before:

```
cd backend
python -m uvicorn app.main:app --reload
```

```
streamlit run frontend/streamlit_app.py
```

Without `EMBEDDED_BACKEND` set, the app talks to the backend at
`http://127.0.0.1:8000` (override with a `BACKEND_URL` secret or environment
variable).

## Known limitations (for the report)

- Accounts can reset when the app restarts (SQLite on a non-persistent disk).
- The app sleeps after 12 hours without visitors; waking it reloads the models.
- Live job listings are often empty: LinkedIn usually blocks cloud servers.
- No Ollama on the host, so if Groq is unavailable the report uses the template.
- No email verification or password reset.
