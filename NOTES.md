# Project Notes

## Run Backend
`PYTHONHASHSEED=0` is REQUIRED (not optional) before starting this process -- see the
comment at the top of `backend/app/main.py`, which will refuse to start without it.
SkillNER (`backend/app/services/skillner_matcher.py`) has internal set()-based
tie-breaking that is otherwise non-deterministic across process restarts (confirmed:
the same resume's SKILLS section produced different SkillNER matches -- e.g.
`"microsoft visual studio"` vs. `"visual studio online"` vs. `"visual studio
extensibility"` -- across separate `python` invocations with the default random hash
seed, and was perfectly stable across repeated runs once `PYTHONHASHSEED=0` was set).
Its output feeds the merged skill profile that reaches OTT scoring, which must stay
deterministic end to end -- this is not cosmetic.

This CANNOT be set via `.env`/`load_dotenv()` like `GROQ_API_KEY`/`SECRET_KEY` are --
Python fixes its hash seed at interpreter startup, before any application code
(including `load_dotenv()`) runs, so a `.env` entry would silently do nothing. It must
be set in the shell, before the `uvicorn`/`python` command itself:

```powershell
# PowerShell
$env:PYTHONHASHSEED = "0"
uvicorn backend.app.main:app --reload
```

```bash
# bash / git-bash, from project root, with venv activated
export PYTHONHASHSEED=0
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
  - Chosen after a sensitivity sweep: reg=0.1 over-diffused the transport plan; reg=0.02 restores meaningful spread with clean convergence. The 0.0186 spread figure from that original sweep is stale — it predates the CS/IT-only filter (38→30 O*NET occupations) and the 12 curated AI/ML roles added later (30→42 total), and is not comparable to spreads measured on the current catalog. Confirmed 0.0635 at reg=0.02/num_iters=1000 on the current 42-role catalog, cross-checked against the numpy 2.4.4→1.26.4 downgrade (Step 2, cert extraction) via [backend/tests/test_recommender_ott_standalone.py](backend/tests/test_recommender_ott_standalone.py)'s own documented group-gap reference (0.0145, matched exactly pre/post) — the difference from 0.0186 is catalog growth, not numpy or any other drift. See [backend/app/services/recommender.py](backend/app/services/recommender.py)'s `evaluate_roles_ott()` for the full explanation.
- **num_iters = 1000** — Sinkhorn iteration cap (verified stable up to 2000 iters).

## Known Limitation — generic-word false positives in skill_extractor.py
The exact-match tier (`_FULL_PATTERNS`, [backend/app/services/skill_extractor.py](backend/app/services/skill_extractor.py) ~line 113) has no surrounding-context awareness. Some `FULL_VOCABULARY` entries are context-free generic English words that match ordinary sentence usage unrelated to their skill/technology meaning.

Confirmed examples from a real resume (Resume_Sisir_Elec.pdf, "Avionics Engineer" entry):
- `diameter` — exact_full match, score 100.0 (matched inside "propeller pitch/diameter")
- `reduce` — exact_full match, score 100.0 (matched inside "to reduce processing load")
- `testng` — genuine fuzzy match, score 92.31 (RapidFuzz matched a token like "testing" against the real testing-framework vocabulary entry "testng") — not part of this limitation, included for contrast.

Confirmed via a diagnostic comparing `extract_skills()` run on the full non-segmented EXPERIENCE blob vs. the Stage 2 segmented entry body in isolation — `diameter` and `reduce` appeared identically in both, ruling out Stage 2 section/entry segmentation as the cause. Pre-existing `skill_extractor.py` behavior.

Potential future fix: a stopword/generic-noun exclusion list for `FULL_VOCABULARY`, similar to the existing `STOPWORDS` set. Deferred until a validation pass across a broader resume sample scopes how many other generic-word vocabulary entries actually exist.

## Known issues / deferred items (Step 1, Aug 2026)

- **Stale OTT report narration**: The fallback report template and Groq/Ollama prompts in `recommender.py`/`pipeline.py` still use comparative language ("ranking ahead of the other roles evaluated for you") left over from multi-role scoring. Needs rewriting to reflect single-role skill-gap framing. Belongs with Step 7/8 (recommendation layer), not Step 1 cleanup — left untouched deliberately.

- **Orphaned `/recommend/ott-report` route**: Not called anywhere in the live frontend flow, which gets its report via `/agent/run-pipeline-cached` → `synthesize_report()` in `pipeline.py` instead. Not broken, just unreached — predates that consolidation. Decide fate (delete vs. repurpose) later, possibly during Step 6/7 OTT split work.

- **F1 baseline as a future comparison endpoint**: `backend/research/f1_baseline.py` (moved here in Step 1) is intact and callable but not wired to any route. Future idea: expose it via a hidden/internal endpoint (not in product UI) for live OTT-vs-F1 comparison, or alternatively just call it from a standalone script for generating paper benchmark figures/tables — decide which when the need arises. Candidate for Step 6 (OTT split) or its own small step. Not yet scheduled.

## Known issues / deferred items (Step 2 — certification extraction, Aug 2026)

- **Line-swallowing on issuer/date-appended certifications**: `certification_extractor.py` (en_cv_info_extr NER) — when issuer/date is comma-appended on the same line as the cert name (e.g. `"Certified ScrumMaster (CSM), Scrum Alliance, 2022"`), the model returns the whole line as one string rather than isolating just the cert name. Also confirmed: misses well-known cert names like `"AWS Certified Solutions Architect"` in list context, and can truncate closing parens (e.g. `"(PMP"` instead of `"(PMP)"`). All consistent with the real ~0.53 F1 for this label (see `certification_extractor.py`'s docstring). Not fixed — decide whether post-processing (e.g. splitting on the first comma) is worth adding once a real fixture confirms this pattern matters in practice; likely a Step 7/8 concern (recommendation layer), not Step 2. Originally confirmed via `backend/tests/test_certification_extractor_standalone.py`'s synthetic cases; reconfirmed against a real cert-bearing fixture (`fixture_resume_certifications.pdf`) below.

- **Real-fixture spot-check results (`fixture_resume_certifications.pdf`)**: recall on a realistic multi-certification resume was ~60% (3 of 5 distinct certs cleanly captured when accounting for the redundant standalone AWS line the fixture happened to include — a normal resume without that redundancy would likely land here too), well below the ~0.53 F1 headline once list-heavy formatting is factored in. Precision was 100% — zero hallucinated matches across every synthetic and real test case run to date (the three deliberate near-miss lines: a Coursera course completion, an AWS re:Invent conference mention, and an IEEE membership line — none appeared in the output). Accepted per the original design: certifications don't feed OTT scoring, so this is "useful supplementary data with visible limitations," not production-grade precision.

- **NEW — extraction is context-sensitive, not purely a function of a line's own formatting**: the exact text `"Certified ScrumMaster (CSM), Scrum Alliance, 2022"` was extracted correctly in the isolated 3-line synthetic multi-line-block test, but was missed entirely when the identical line appeared inside the full realistic fixture (same formatting, more surrounding document content). This means the isolated synthetic tests likely *understate* the real miss rate — a line's own shape isn't the only factor, surrounding document content matters too. Not fixed, just documented; worth keeping in mind if synthetic-only test results are ever used to justify a confidence level on their own.

- **AWS list-position vs. standalone confirms the miss is list-density-related, not name-specific**: `"AWS Certified Solutions Architect - Associate"` was extracted correctly and completely when on its own line, but missed entirely when comma-listed alongside other certs on the same line (identical text, two different outcomes). Same underlying finding as the line-swallowing issue above — certifications competing for attention on a shared line is the common failure mode, not any specific cert name.

- **For whenever certification display gets built (Step 7/8)**: given ~60% real-world recall, frame this to end users as *"certifications we found"* (best-effort, partial) — never *"your certifications"*, which implies completeness the extractor can't currently back up.

## Known issues / deferred items (Step 2 — SkillNER integration, Aug 2026)

- **`react`/`react.js` near-duplicate not caught by the merge's collision fix**: `extract_skills_with_skillner()` (`backend/app/services/skill_extractor.py`) strips a trailing EMSI-style parenthetical qualifier before comparing names (e.g. `"python (programming language)"` → `"python"`), but this pattern has no parens at all — ALIAS_MAP's `extract_skills()` finds `"react"` while SkillNER independently contributes `"react.js"` as a seemingly-new skill, confirmed on a real fixture (`1CR23CS018_ADVAITHARISH_RESUME.pdf`'s SKILLS section). Known, visible-duplicate risk for a future collision-detection pass — not fixed now, since it's outside the parenthetical-suffix pattern that fix specifically targets.

- **Abbreviation-in-parens naming gap**: EMSI's `skill_name` convention isn't consistent — sometimes the trailing parenthetical is a category qualifier (`"python (programming language)"`, correctly stripped to `"python"` by the current fix), but sometimes it's the abbreviation itself (`"hypertext markup language (html)"`, `"cascading style sheets (css)"`, `"object-oriented programming (oop)"` — all confirmed on real fixtures). Stripping the suffix in that second case produces the wrong canonical form (`"hypertext markup language"` instead of `"html"`), so it would fail to collide-detect against an ALIAS_MAP match on the abbreviation if one existed. Didn't cause a visible duplicate in the current 3-fixture sample only because none of them independently matched bare `"html"`/`"css"`/`"oop"` — latent risk, not yet triggered. Same future collision-detection pass as the `react`/`react.js` item above.
