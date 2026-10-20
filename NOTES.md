# Project Notes

## Project Setup
- **venv**: a `venv/` already exists at the project root (Python 3.11). Activate it
  before anything else: `venv\Scripts\activate` (cmd/PowerShell) or
  `source venv/Scripts/activate` (git-bash). All deps in the root `requirements.txt`
  are already installed into it, including the two model wheels
  (`en_core_web_sm`, `en_cv_info_extr`) pinned as direct URLs -- no separate
  `python -m spacy download` step needed.
- **Env file location**: `backend/.env`, not a root-level `.env` -- read by both
  `app/core/config.py`'s `Settings` (pydantic-settings, `env_file=` points two
  parents up from `config.py`, i.e. `backend/.env`) and `main.py`'s explicit
  `load_dotenv(Path(__file__).resolve().parents[1] / ".env")`.
- **Required keys** (`backend/.env`):
  - `SECRET_KEY` -- required, `Settings` has no default and raises at import time
    if missing (JWT signing, see `app/core/security.py`).
  - `GROQ_API_KEY` -- required for report narration and the ReAct tool-calling
    loop (`pipeline.py`'s two `os.getenv("GROQ_API_KEY")` call sites); Mistral via
    local Ollama is the narration fallback if this is absent, but the ReAct path
    has no fallback.
  - `GITHUB_TOKEN` -- optional. Unauthenticated GitHub API calls are capped at
    60/hour; a personal access token raises that to 5,000/hour. Works fine
    unauthenticated for low-volume/test use. Read in `github_client.py`.
  - Note: `backend/.env.example` is currently an empty file -- it does not
    actually list these keys as a template.

## Run Backend
Two hard requirements, both easy to get wrong:

1. **Must run with `backend/` as the working directory**, not the project root.
   `backend/app/main.py` (and every module it imports) does top-level `from app.*`
   imports (e.g. `from app.api.agent import ...`), which only resolve when `backend/`
   itself is on `sys.path` -- i.e. when it's the process's cwd. Running
   `uvicorn backend.app.main:app` from the project root fails with
   `ModuleNotFoundError: No module named 'app'`, even though that's what an older
   version of this file (and `docs/archive/COMPREHENSIVE_PROJECT_SUMMARY.md`)
   documented -- confirmed broken by actually running it. `backend/Procfile`
   (`uvicorn app.main:app`) already assumed `backend/` as the app root; this doc was
   just out of sync with it.

   Side effect of getting this wrong: `Settings.DATABASE_URL` defaults to
   `sqlite:///./career_growth.db`, a path relative to cwd. Running from the wrong
   directory silently creates/uses a second, separate `career_growth.db` at the
   project root instead of the real one at `backend/career_growth.db`. A stale
   root-level `career_growth.db` already exists in this repo from exactly that
   mistake -- `backend/career_growth.db` is the one actually in use; the root one
   is a leftover artifact, not a second real database.

2. **`PYTHONHASHSEED` is no longer needed** (it used to be mandatory, and
   `main.py` refused to start without `PYTHONHASHSEED=0`). The cause was SkillNER
   breaking score ties in `set()`-iteration order: string hashing is randomised
   per process, so the same text gave different skills in different processes
   (measured over 8 hash seeds: "jenkins" vs "jenkins 2", "jira" vs "jira
   studio", "git flow" vs "git (version control system)"). Pinning the seed only
   froze one arbitrary order, couldn't be set from `.env`, and would have crashed
   the server on any host that didn't export it (the Procfile doesn't).

   Now the tie-break is explicit -- shortest skill first, then name, then id
   (`backend/app/services/skillner_determinism.py`) -- and
   `skill_extractor.py` iterates its sets in sorted order. `EXTRACTOR_VERSION`
   went 4 -> 5 so cached extractions made under the old order are redone.
   Checked by `tests/test_extraction_determinism.py` and, in more depth, by
   `python scripts/investigations/measure_hash_seed_sensitivity.py`.

   The working directory must still be `backend/`:

```cmd
:: cmd.exe, from project root, with venv activated
cd backend
python -m uvicorn app.main:app --reload
```

```bash
# bash / git-bash / PowerShell, from project root, with venv activated
cd backend
python -m uvicorn app.main:app --reload
```

Serves the API at `http://127.0.0.1:8000`; interactive docs at `/docs`.

## Run Frontend
```bash
# in a separate terminal, from project root (no cwd requirement --
# streamlit_app.py doesn't import the `app` package, and resolves paths via
# Path(__file__), not cwd)
streamlit run frontend/streamlit_app.py
```
Expects the backend already running at `http://127.0.0.1:8000` (hardcoded
`BACKEND_URL` in `frontend/streamlit_app.py`) -- start the backend first.

## Run Standalone Test/Investigation Scripts
`backend/tests/*_standalone.py` are plain scripts, not a pytest suite -- no test
framework, no raised assertions, `if __name__ == "__main__":` + print()-based
reporting (see `compare_matching_methods_standalone.py`'s module docstring for the
convention). Same cwd requirement as the backend server (top-level `from app.*`
imports). No `PYTHONHASHSEED` needed any more (see Run Backend, item 2):

```bash
cd backend
python tests/test_recommender_ott_standalone.py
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

## Known issues / deferred items (Step 3 — education extraction, Aug 2026)

- **en_cv_info_extr rejected for EDUCATION, and `EducationEntry` kept deliberately narrow — same principle applied twice**: "a wrong, confident field is worse than a missing one." First seen in en_cv_info_extr's own `EDUCATION` label: on a real multi-entry fixture (`Resume_Sisir_Elec.pdf`), the model didn't just miss the primary (bachelor's) entry, it actively mislabeled it as `EXPERIENCE` — likely triggered by `"2023 - Present"`-style ongoing-degree phrasing pattern-matching the model's EXPERIENCE training data, a very common real pattern for current students. That ruled out en_cv_info_extr in favor of a deterministic approach (`_segment_entries()`, already used for EXPERIENCE/PROJECTS, extended with a bare-single-year date pattern — see `section_extractor.py`'s `_EDUCATION_DATE_PATTERNS`/`_SINGLE_YEAR`).

  The same principle then applied to the deterministic approach's own results: testing `_segment_entries()` against all 4 real fixtures showed the *count* and *date boundaries* of education entries come out correctly on all 4, but the `title`-resolution heuristic (borrowed unchanged from EXPERIENCE/PROJECTS, which only ever checks the anchor's own line or one line back) produces a wrong value — not a missing one — on 2 of 4: a GPA fragment (`"8.67,"`) instead of the degree name on `1CR23CS018_ADVAITHARISH_RESUME.pdf` (whose convention is degree-line / institution-line / GPA+year-line, three separate lines, with the real title sitting two lines back from the date anchor), and the institution name instead of the degree name on `AdvaithNambiar_Resume.pdf`. Both fixtures' real degree text is silently absent from any field. Given that, `EducationEntry` was deliberately kept to `{date_start, date_end, raw_text}` — no separate `institution` or `degree` field — rather than ship a `degree` field that's wrong on roughly half of real resumes tested. `raw_text` still contains the full entry text (degree name included), just not claimed as a cleanly machine-parsed field.

- **Future improvement, not pursued now**: teach `_extract_title_for_anchor()` (`section_extractor.py`) to look back further than one line when the immediate candidate looks numeric/score-like (e.g. matches a bare percentage or `\d+\.\d+` GPA pattern), and/or to prefer a line that looks like a degree name over one that looks like an institution name when both are available. Not implemented — it's its own new heuristic with its own fragility (inferring "does this line look like a degree name" is itself an unreliable judgment call), and hasn't been validated against enough real fixtures to trust. Revisit if/when `degree`/`institution` as structured fields become worth the investment (e.g. once there's an actual product consumer for them, not just the raw text — plausibly a Step 7/8 concern).

- **`_SINGLE_YEAR` can over-split on a bare year mentioned inside ordinary prose**: confirmed via a synthetic test (`test_education_extractor_standalone.py`) — text like `"Completed an online SQL certification course in 2021"` inside the EDUCATION section creates its own spurious entry, since `_SINGLE_YEAR` matches a year anywhere on a line, not just whole-line year mentions. Not a hallucinated credential and no data is lost (the sentence text survives in that entry's own title/raw_text), but it's presented as if it were a separate education entry rather than folded into the real degree entry above it. Same class of fragility as the deferred title-resolution improvement above; not fixed now for the same reason — a stricter pattern (e.g. only match when the year is most of the line's content) is its own new heuristic that needs real-fixture validation before it's trustworthy, and no real fixture has hit this case yet (only the synthetic one).

- **For whenever education display gets built (Step 7/8)**: `UserMetadata.extracted_education` (resume-derived, possibly multiple entries) will coexist with `UserMetadata.education` (a manually-typed single string from the profile form, mirrored into `UserProfile.education` too — see `save_profile_fields()`/`POST /profile`). Same coexistence the certification-extraction section above already flags for `extracted_certifications` vs. nothing — except here there's an *existing* single-value manual field a user may have already filled in, so the UX needs to distinguish "what you told us" from "what we found in your resume," not just avoid overclaiming completeness. Not designed here — flagging for whoever builds that screen.

## Known issues / deferred items (Step 4 — GitHub integration, Aug 2026)

- **Correction for the record**: GitHub integration was NOT "reinstated" at Step 4 — confirmed via search, no scaffolding for user-profile GitHub scraping existed anywhere in the codebase beforehand. `github` did appear in `docs/roadmap.md` and two archived docs, but all three describe a completely different, never-built idea (scraping public *topic* repos to build a skill-to-*project*-recommendation dataset, still just a `# TODO` in `backend/research/f1_baseline.py`). Step 4 is a genuine blank slate, not a resumption of prior work.

- **README markdown-cleaning, empirically verified (not assumed) — and the first hypothesis needed correcting twice**: pulled `psf/requests`'s real README and ran it through `extract_skills_with_skillner()` unmodified first. The tokenizer handled ordinary markdown punctuation (headers, links, badges, bold/italic) fine on its own, as hypothesized. But code produced real noise: `r`/`c` (from `r = requests.get(...)` and a `-c` git flag in example code) matched real O*NET skill abbreviations (R, C), and `` `300M downloads` `` (inline code) matched an obscure "M (programming language)" entry. Stripping only fenced (```` ``` ````) code blocks removed `r` but left `c` and the "M" match in place — both came from *inline* single-backtick code, not fenced blocks, correcting the first attempt's diagnosis. The second attempt's inline-code regex (`` `[^`\n]+` ``, excluding newlines) still left `c` in place — traced to the `-c` flag's backtick span being word-wrapped across a line break in the raw source, which the newline-excluding pattern couldn't close. Fixed by dropping the `\n` exclusion (`` `[^`]+` ``, which is newline-inclusive by default in Python regex character classes — `.` needs `DOTALL` for that, character classes don't). Final approach (strip fenced blocks, then inline spans with the corrected pattern) confirmed via a second live run to remove all three; remaining noise after that (`cloning (biology)`, `library for www in perl`, etc.) is SkillNER's own already-accepted tier-4 domain-mismatch tendency, not a markdown-specific problem — same risk profile already documented for SkillNER generally (Step 2's SkillNER section above), reconfirmed again in the live octocat integration test.

- **Design decisions made during implementation, not separately re-confirmed with the user**: (1) uses only the primary `language` field already included free in the repos-list response, not the separate per-repo `/languages` byte-breakdown endpoint — halves API cost (no extra per-repo call) for a byte-weighted breakdown that wasn't needed here. (2) Repos capped to the 20 most-recently-pushed (`sort=pushed&direction=desc`) — bounds pipeline latency (one HTTP round-trip per README), not rate-limit fear; the PAT-authenticated 5,000/hour budget has ample headroom even without a cap. (3) `extracted_github_skills` is cached in its own `UserMetadata` column, separate from `extracted_skills` (resume-only, Step 2/3's hash-based invalidation untouched) — the two are merged into one unified profile at pipeline read time via `_merge_skill_sources()`, satisfying "one profile, not a parallel store" for consumers (OTT scoring) while keeping each source's independent invalidation trigger (resume hash vs. GitHub TTL) from being entangled.

- **Not built this pass** (Step 4): a dedicated API route/UI button for an explicit "refresh my GitHub data now" action. The underlying support exists (`needs_github_refetch(..., force=True)` bypasses the 24h TTL), but nothing currently calls it with `force=True` — today, a stale cache only refreshes automatically after the TTL expires. Wiring an explicit refresh control is a reasonable, small follow-up, not core to this pass. **Resolved in Step 12**: `force_github_refresh` now threads `run_pipeline_cached()` -> `needs_github_refetch()`, exposed on `/agent/run-pipeline-cached` and a "Resync GitHub & Regenerate" button. See the Step 12 section below.

- **`GITHUB_TOKEN` env var**: optional but strongly recommended for real usage — unauthenticated requests are capped at 60/hour (a user with more than ~59 non-fork repos would exhaust it in a single fetch), a personal access token raises that to 5,000/hour. Set the same way `GROQ_API_KEY` already is (`.env` + `load_dotenv()`, read via `os.getenv()` in `github_client.py`) -- unlike `PYTHONHASHSEED` (see "Run Backend" above), this one genuinely works via `.env`, since it's read well after `load_dotenv()` has already populated `os.environ`, not at interpreter startup. Runs fine unauthenticated too (confirmed via the live `octocat` integration test) for low-volume/test use.

## Architecture decision — OTT paper/product split (Step 6, Aug 2026) — LOCKED/DONE

The "shared kernel + two thin wrappers vs. independent files" question flagged as open since Step 1 is now settled: **shared kernel + two thin wrappers**, implemented as follows.

- **Shared kernel — `score_skills_against_role()`** (`backend/app/ott/role_fit.py`, new). Pure catalog-agnostic math: takes `(role_label, required_skills, importance_weights, user_skill_names, reg, tau, num_iters, timing_accumulator)` and runs the same embeddings -> cost-matrix -> `sinkhorn_unbalanced()` -> `compute_skill_gaps()` -> readiness-score pipeline every OTT result has always used. `importance_weights=None` falls back to uniform 1.0 weights (only reachable from the product wrapper -- the paper path always resolves real weights first). `_cosine_distance_matrix()` moved here from `recommender.py` (pure math, zero catalog dependency); `recommender.py` re-imports it, so its other two call sites (`get_ott_missing_skills_for_role`, `count_genuine_skill_matches`) and the two investigation scripts that import it directly from `app.services.recommender` all still resolve unchanged.
- **Paper wrapper — `evaluate_roles_ott()` / `_evaluate_role_ott()`** (`backend/app/services/recommender.py`) -- **locked, behavior byte-identical**. `evaluate_roles_ott()` itself is untouched line-for-line (still handles both catalog-wide `target_role=None` ranking and a single named role, per `test_recommender_ott_standalone.py`'s existing consistency check, which exercises the `target_role=...` branch directly). `_evaluate_role_ott()` is now a thin delegator: resolves `(required_skills, importance_weights)` via the new `get_role_skills_and_weights(role, soc_code)` helper (a verbatim, line-for-line extraction of what used to be inline at its top -- not a rewrite), then calls the shared kernel. `_evaluate_role_ott` is private with exactly one call site, so this refactor carries no external-surface risk.
- **Product wrapper — `score_role_for_user()`** (`backend/app/services/role_scoring.py`, new). Thin pass-through to the shared kernel with the same validated defaults (`reg=0.02, tau=1.0, num_iters=1000`). Imports only `app.ott.role_fit` -- no `curated_roles`, no `onet_loader`, no CSV reads -- so "no catalog dependency" is structural, not just documented. Callers (today: `pipeline.py`'s `_score_catalog_role()`) resolve `required_skills`/`importance_weights` themselves via `get_role_skills_and_weights()`, the same catalog-sourcing step the paper path uses -- this decouples the *scoring engine* from the catalog, not "any use of catalog data anywhere": a catalog role's skill list still has to come from the catalog CSVs today (the only implemented source, see Step 5's deferred manual-add stub), but the engine itself never iterates the 42-role catalog or reads a CSV.
- **`pipeline.py`'s two single-role call sites relocated**: `analyze_gaps_and_rank_roles_tool()` and `_analyze_gaps_and_rank_roles_cached_tool()` no longer call `evaluate_roles_ott(target_role=...)` for their `target_role`-set branch -- both now call the new `_score_catalog_role()` helper, which mirrors `evaluate_roles_ott(target_role=...)`'s own `is_curated_role()`/`resolve_soc_code()` resolution exactly before calling `score_role_for_user()`. `evaluate_roles_ott()` is called by pipeline.py only for the catalog-wide `target_role=None` case now (paper/full-ranking use only).
- **Verified bit-identical**: `test_recommender_ott_standalone.py` gained a new "product-path consistency check" (mirrors the existing paper single-role-vs-all-roles check) asserting `score_role_for_user()`'s `readiness_score`/`skill_gaps`/`transport_diagnostics` match `evaluate_roles_ott(target_role=...)`'s exactly for `TARGET_ROLE`. Both this and the pre-existing paper consistency check passed after the refactor, alongside the full 11-script standalone regression suite (all exit 0, same top-10 ranking/group-gap numbers as before) and an import sanity check on the two investigation scripts that reference `_cosine_distance_matrix`/`evaluate_roles_ott` directly.
- **Timing instrumentation preserved**: `verbose_timing`/`timing_accumulator` still thread through both wrappers into the same dict -- `_evaluate_role_ott()` records `"skills_lookup"` locally (catalog-resolution time) before delegating, and the shared kernel records `"embeddings"`/`"sinkhorn"`/`"gaps_and_score"` into the same accumulator the caller passed in, so `evaluate_roles_ott(verbose_timing=True)`'s stage-breakdown printout (used by the diagnostic scripts) is unaffected.

## Architecture decision — orchestration (Step 11, Aug 2026) — LOCKED/DONE

**Single-agent orchestration is the final decision**, not just the leading candidate. `run_pipeline_cached()` (the fixed, hardcoded five-stage sequence) is the only route the live frontend calls. `run_pipeline_react()` (`backend/app/pipeline/pipeline.py`) is a genuine, working ReAct-style orchestration loop -- Groq tool-calling over 5 zero-parameter tools, 8-iteration safety cap, OTT-opacity enforced -- kept as an additive, opt-in secondary path, not a replacement. Original reasoning (OTT already deterministic, sub-tasks share context, multi-agent would cost 3-6x more for no clear accuracy benefit) still holds after everything built in Steps 1-9: every one of those steps solved its problem with deterministic Python (catalog resolution, skill merging, resource lookup, staleness diffing), using an LLM only for prose narration layered on top of already-computed data, never for a decision that affects correctness. More agents would only mean more LLM-driven decisions in more places -- more surface area for exactly the class of bug found and fixed below. `app/api/agent.py` is **not renamed** -- the name already accurately describes what's inside (routes for the AI-driven backend, hardcoded and ReAct alike), and there's exactly one import site (`main.py`) so a rename would be low-risk but purely cosmetic; the architecture decision is documented here instead of spent as engineering time this late in the project.

**Correction for the record**: the ReAct loop's tool-selection model is **Groq** (`openai/gpt-oss-20b`), not Mistral. Mistral only appears elsewhere in this codebase as the local-Ollama fallback for report *narration* (`generate_career_readiness_report()` in `recommender.py`) -- a separate code path, separate purpose, separate model. Any external write-up (including the paper) describing the agentic orchestration loop as "Mistral-driven" is factually wrong and should cite Groq instead.

**A live, reproducible crash was found and fixed, not just staleness.** Investigating this step live (not just reading code) surfaced that `check_cache_status` is genuinely read-only and never populates pipeline state. A model that reasonably trusts its "cache is valid, no reparse needed" message and calls `compute_readiness` directly -- exactly the second most common real scenario, regenerating against an unchanged resume -- crashed with `AxisError: axis 1 is out of bounds for array of dimension 1`: an empty skill list reaching `score_skills_against_role()`, since `np.array([])` from zero user skills is 1-D, not the 2-D shape `_cosine_distance_matrix()`'s `axis=1` calls expect. This also explained why manually-added skills (Step 9) never reached ReAct scoring at all: `enrich_with_manual_skills_tool()` was only ever called inside `_react_reparse_resume`, the one tool a cache-hit run is designed to skip.

Fixed structurally, not just patched at the crash site:
- New `_ensure_skills_loaded()` (`pipeline.py`) -- called defensively at the top of `_react_compute_readiness()`. A no-op if skills are already populated (the model called `reparse_resume` first, the normal case); otherwise loads from `UserMetadata` cache (or parses fresh from `state["resume_pdf_bytes"]`, always present since `run_pipeline_react()` requires an uploaded file) and merges GitHub + manual skills, mirroring `run_pipeline_cached()`'s own cache-hit branch. State population no longer lives exclusively inside the one tool a cache-hit run skips.
- `_react_reparse_resume()` now also calls `enrich_with_manual_skills_tool()` (previously missing), closing the same gap for the explicit-reparse path.
- `score_skills_against_role()` (`app/ott/role_fit.py`) also gained a defensive guard: empty `user_skill_names` now returns the same zero-score dict empty `required_skills` already did, instead of crashing -- a pure safety net (the paper path's test fixture always has 5 real user skills, so this never fires there) that closes the crash class even if some other future control-flow bug lets an empty skill list through again.
- Two stale tool descriptions tightened: `compute_readiness` no longer says "rank catalog roles" (a Step-1-era, pre-mandatory-`target_role` framing) -- it now correctly describes scoring the one fixed target role. `fetch_market_data` now mentions the certifications/courses it produces (Step 8), not just job listings.
- **Verified live**, not assumed: the exact two-request crash scenario (fresh upload, then same-resume regenerate) re-run post-fix with no crash and a real score both times; a manual-skill-add scenario run through ReAct specifically (mirroring Step 9's flagship verification) confirmed reflected even on a cache-trusting run; the 8-iteration safety cap re-confirmed via a deterministic forced-`max_iterations=1` test (no crash, no infinite loop, always returns a `final_report`); OTT-opacity re-confirmed -- every real tool call in the live trace logged `args='{}'`, matching the zero-parameter schemas.

**Frontend integration**: wired as an explicit opt-in checkbox ("Try the experimental agentic orchestration mode") on the Recommendation page in `streamlit_app.py`, calling `/agent/run-pipeline-react` instead of `/agent/run-pipeline-cached` only when checked (and only offered when a resume is attached this session, since the ReAct route requires a file). `run_pipeline_cached()` remains the default every user sees unless they deliberately opt in -- justified given the control path just demonstrated it could silently degrade on the most common real scenario before this fix, against nine steps of hardening behind the deterministic default.

## Bug fix — GitHub enrichment failed silently (Step 12, Sept 2026) — DONE

**Symptom**: GitHub skill enrichment contributed nothing even with a valid username set, and nothing in the pipeline response said why. Two compounding causes, both fixed:

1. **`github_client.py` swallowed every real failure.** `fetch_user_repos()`/`fetch_repo_readme()` caught *all* `requests.RequestException` (403 rate limit, 404 bad username, 401 bad token, timeout, network) and returned `[]`/`""`, logging only a WARNING on a `propagate=False` logger. That empty return was one layer *below* `@stage`'s exception capture, so `state["stage_errors"]` stayed clean -- a rate-limited fetch looked identical to "user genuinely has no GitHub skills." **Fix**: new `GitHubFetchError(message, kind)` (`kind` ∈ `rate_limit|auth|not_found|timeout|network|http_error`), raised by both functions on a real failure via `_classify_request_exception()`. `fetch_repo_readme()` still returns `""` for a 404 specifically (no README is normal). `enrich_with_github_skills_tool()` catches `GitHubFetchError`, writes a human-readable `state["stage_errors"]["enrich_with_github_skills"]` (`"GitHub fetch failed for 'foo': ... rate limit ..."`), and persists `github_fetch_status="failed"`.

2. **A failed fetch poisoned the cache for 24h.** `needs_github_refetch()` treated `extracted_github_skills is not None` as "fresh," so a failure that saved `[]` was served as valid until the TTL expired, with no way to force a retry (`force_github_refresh` was hardcoded `False` at every call site). **Fix**: new `UserMetadata.github_fetch_status` column (`"success"|"failed"|NULL`; idempotent `ALTER TABLE` in `init_db.py`, auto-applied on startup like every prior column). `needs_github_refetch()` now requires `github_fetch_status == "success"` for a cache hit -- `"failed"` or `NULL` (pre-Step-12 rows) always retry regardless of TTL. `save_github_skills()` takes `fetch_status="success"` by default.

**Also in this pass**:
- **Username sanitization**: `normalize_github_username()` (`github_client.py`) strips a pasted `https://github.com/`, `@`, and any trailing `/repo?query#frag` -> bare login. Applied authoritatively via a `field_validator` on `ProfileCreate.github_username` (backend), and mirrored in `streamlit_app.py` for immediate feedback ("GitHub username stored as: …").
- **`GITHUB_TOKEN` wiring confirmed correct**: `main.py`'s `load_dotenv()` runs before any `app.*` import, and `github_client._headers()` reads `os.getenv("GITHUB_TOKEN")` at call time and attaches `Authorization: Bearer …` on every request. `fetch_github_skill_text()` now logs `auth=token|none` per fetch so a missing token is visible in logs. New `github_auth_mode()` helper.
- **Force-refresh path**: `force_github_refresh` threads `run_pipeline_cached()` -> `enrich_with_github_skills_tool()` -> `needs_github_refetch(force=…)`. Exposed as `force_github_refresh: bool = Form(False)` on `/agent/run-pipeline-cached`, and a **"Resync GitHub & Regenerate"** button on the Recommendation page (always uses the non-agentic path -- the ReAct route doesn't take the flag). The run's GitHub outcome is surfaced in the UI via the "Skills from GitHub" section below (`_github_enrichment_snapshot()` / `_render_github_skills_section()`).
- **Observability**: `/debug/cache-state` now returns `github_username` / `github_fetch_status` / `github_data_fetched_at` / `github_skills_count`, so this failure class is diagnosable without opening the DB.
- **"Skills from GitHub" UI section** (`streamlit_app.py`): a secondary `st.expander` on the Recommendation page, rendered right after the Generate/Resync buttons. Lists the merged skills tagged `source == "github"` (what GitHub *won the confidence tie for* -- a skill the resume also matched more strongly stays `source == "resume"` after `_merge_skill_sources()`, so this is genuinely "what enrichment added"). No backend tagging change was needed -- `_flatten_profile_skills()` already tags `source: "resume"` and `_extract_github_skills()` tags `source: "github"`, and `_to_response()` already returns `extracted_skills` (with `source`) + `stage_errors`. When the contributed set is empty the section explains why from a per-run snapshot (`st.session_state.github_enrichment`, holding the `source=="github"` names + `stage_errors["enrich_with_github_skills"]`) and, only when that can't tell the whole story, one `/debug/cache-state` call: distinguishes fetch-failed (shows the real error), no-username-synced, never-synced, and "succeeded but nothing new beyond the resume" (a real outcome, said so plainly). Auto-expands right after a Resync; collapsed otherwise.
- **Tests**: `test_github_client_standalone.py` -- `test_fetch_failure_raises_typed_error` (replaces the old "returns empty" test) covers all 5 `kind`s + README-404-is-not-an-error + README-rate-limit-is; `test_normalize_github_username` covers the URL/`@`/path cases. `test_user_metadata_standalone.py` section 4 gained the failed-fetch-always-retries + clean-recovery checks. New `test_github_enrichment_failure_standalone.py` is the automated form of the manual test: fetch raises -> `stage_errors` populated + `github_fetch_status="failed"` + resume skills untouched; then a successful run recovers (error gone, skill merged, status `"success"`) with no TTL wait. All pass.

## UI polish — drop per-skill fulfillment ratios from the report (Sept 2026) — DONE

The synthesis report's "## Skill gap analysis" section was rendering missing skills as e.g. `**kubernetes** – fulfillment ratio 0.759` -- a raw internal embedding-transport coverage number the user shouldn't see. This was **LLM-authored prose in `final_report`**, not a frontend render loop (the deterministic "Missing Skills" pills in `display_recommendation()` already show a bucketed label, no number). Two changes, both keeping `state["missing_skills"]` / the API response / debug views / the pills' sort order untouched:

- **Backend (origin fix)**: `_build_synthesis_payload()` (`pipeline.py`) now passes `missing_skills` to the LLM as a plain list of skill-name strings (still worst-covered first -- `state["missing_skills"]` is pre-sorted), not `{skill, fulfillment_ratio}` dicts -- the model can't verbalize a number it was never given. `SYNTHESIS_SYSTEM_PROMPT` also gained an explicit rule: in "Skill gap analysis", name missing skills only, never attach a ratio/score/percentage/coverage value to an individual skill. The Ollama/template fallback path was already unaffected (it builds its own name-only list from `state["missing_skills"]`).
- **Frontend (belt-and-suspenders)**: `_strip_per_skill_ratios()` (`streamlit_app.py`) regex-scrubs a trailing `– fulfil(l)ment/coverage ratio/score N[.N][%]` suffix from `final_report` just before it's rendered, for older cached reports or stray phrasing. Conservative -- only fires right after the words "fulfil(l)ment"/"coverage"; leaves the best-fit percentage and other prose numbers alone.
