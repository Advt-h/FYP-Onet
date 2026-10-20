# Career Growth Copilot — React frontend

A Next.js (App Router, TypeScript, Tailwind) frontend that replaces `frontend/streamlit_app.py`,
built from the Claude Design canvas redesign and wired to the existing FastAPI backend.

## Setup

```bash
cd frontend-react
npm install
npm run dev
```

Runs on http://localhost:3000. It expects the FastAPI backend at `http://127.0.0.1:8000`
(the default in `lib/api.ts`) — start it the same way as before:

```bash
cd backend
python -m uvicorn app.main:app --reload
```

To point at a different backend URL, create `frontend-react/.env.local`:

```
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
```

**Note:** the backend only accepts browser requests from the origins in its `CORS_ORIGINS`
setting (default `http://localhost:3000`). When the frontend is deployed, set `CORS_ORIGINS` on
the backend to the frontend's URL — see `DEPLOY.md` at the repository root.

## Structure

- `app/login` — auth (register/login), same OAuth2-form contract as the old Streamlit login.
- `app/onboarding` — profile form (all 7 fields, unchanged), resume upload, skills, target role picker.
- `app/recommendation` — pipeline run (Generate / Resync GitHub), best-fit score, missing skills,
  courses/certs, live jobs, AI report, GitHub-enrichment panel, before/after diff.
- `lib/api.ts` — typed fetch client for every endpoint the old frontend used.
- `lib/auth-context.tsx` — bearer token stored in `localStorage`.
- `lib/target-role.ts` — target-role selection, also in `localStorage` so it survives navigating
  between Onboarding and Recommendation (the old app kept this in Streamlit `session_state`).

## Known gaps vs. the old Streamlit app

- The "experimental agentic orchestration" toggle (`/agent/run-pipeline-react`) isn't wired up yet —
  only the standard `/agent/run-pipeline-cached` path is. Say if you want that added.
- The cache-debug expander and the resume-bytes re-attach-on-resync behavior aren't ported; the
  cached-skills path (`file: null`) is used for every Recommendation run, matching how the old app
  behaved once a resume was already uploaded.
- Certifications/education display section (already commented out in the old app) isn't included.
