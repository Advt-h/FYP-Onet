import csv
import os
import re
import sys
import threading
import time
from pathlib import Path

import requests
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
TECHNICAL_SKILLS_PATH = BACKEND_DIR / "data" / "processed" / "technical_skills.csv"


def _setting(name, default=None):
    """A value from Streamlit secrets (.streamlit/secrets.toml locally, the
    app's Secrets box on Community Cloud), else the environment, else default."""
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass  # no secrets file at all -- normal when running locally
    return os.environ.get(name, default)


# EMBEDDED_BACKEND=true runs the FastAPI backend inside this Streamlit process
# (a background thread on localhost). That is how the app is deployed on
# Streamlit Community Cloud, which only serves one Streamlit app. Locally,
# leave it unset and run the backend separately as usual.
EMBEDDED_BACKEND = _setting("EMBEDDED_BACKEND", "false").strip().lower() in ("1", "true", "yes")
EMBEDDED_BACKEND_PORT = 8000
BACKEND_URL = (
    f"http://127.0.0.1:{EMBEDDED_BACKEND_PORT}"
    if EMBEDDED_BACKEND
    else _setting("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
)


st.set_page_config(
    page_title="AI Career Guidance System",
    layout="wide",
)


def _export_secrets_to_environment():
    """The backend reads its settings (SECRET_KEY, GROQ_API_KEY, ...) from
    environment variables. Streamlit documents root-level secrets as also
    available in os.environ but not when that happens, so copy them across
    explicitly before the backend is imported."""
    try:
        for key, value in st.secrets.items():
            if not isinstance(value, dict):
                os.environ.setdefault(key, str(value))
    except Exception:
        pass


@st.cache_resource
def _start_embedded_backend():
    """Start the backend once per process (Streamlit reruns this script on
    every interaction; cache_resource makes this run only the first time)."""
    _export_secrets_to_environment()
    # The CareerBERT model isn't pre-downloaded on Community Cloud, so the
    # first load must be allowed to fetch it (careerbert_loader only sets
    # HF_HUB_OFFLINE=1 as a default).
    os.environ.setdefault("HF_HUB_OFFLINE", "0")
    # Load every model before the backend starts answering, so the first
    # upload or recommendation doesn't hit this app's request timeouts.
    os.environ.setdefault("PRELOAD_MODELS", "true")
    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))

    def serve():
        import uvicorn

        from app.main import app as backend_app

        uvicorn.Server(
            uvicorn.Config(backend_app, host="127.0.0.1", port=EMBEDDED_BACKEND_PORT, log_level="info")
        ).run()

    threading.Thread(target=serve, name="embedded-backend", daemon=True).start()
    return True


def _backend_is_up():
    try:
        return requests.get(f"{BACKEND_URL}/health", timeout=2).status_code == 200
    except requests.exceptions.RequestException:
        return False


def _ensure_embedded_backend():
    """Until the backend answers, show a waiting message and re-check every few
    seconds. Each script run ends quickly instead of blocking for minutes while
    the models load: Community Cloud health-checks the app by running this
    script, and a run that never finishes counts as a failure."""
    if not EMBEDDED_BACKEND:
        return
    _start_embedded_backend()
    if _backend_is_up():
        return
    st.info(
        "Starting the backend and loading the AI models. After the app wakes up "
        "this takes a few minutes (longer the very first time). This page "
        "refreshes by itself."
    )
    time.sleep(5)
    st.rerun()


_ensure_embedded_backend()
st.title("AI Career Guidance System")
st.subheader("Personalized Career Recommendation Platform")
st.divider()
st.sidebar.title("Navigation")
st.sidebar.caption("AI Career Guidance System")


if "access_token" not in st.session_state:
    st.session_state.access_token = None

if "is_logged_in" not in st.session_state:
    st.session_state.is_logged_in = False

if "recommendation_result" not in st.session_state:
    st.session_state.recommendation_result = None

if "recommendation_diff" not in st.session_state:
    st.session_state.recommendation_diff = None

if "recommendation_react_trace" not in st.session_state:
    st.session_state.recommendation_react_trace = None

# Which orchestration produced the current recommendation: {"mode": "agent"
# | "standard_fallback", "reason": str | None}, or None before any run.
if "recommendation_orchestration" not in st.session_state:
    st.session_state.recommendation_orchestration = None

# Compact snapshot of the last pipeline run's GitHub-enrichment outcome
# (which skills GitHub contributed, plus any swallowed-then-surfaced fetch
# error), so the "Skills from GitHub" diagnostic section survives reruns
# without re-calling the pipeline. See _github_enrichment_snapshot().
if "github_enrichment" not in st.session_state:
    st.session_state.github_enrichment = None

if "selected_page" not in st.session_state:
    st.session_state.selected_page = "Onboarding"

if "resume_bytes" not in st.session_state:
    st.session_state.resume_bytes = None

if "resume_filename" not in st.session_state:
    st.session_state.resume_filename = None

if "target_role_selection" not in st.session_state:
    st.session_state.target_role_selection = None

if "target_role_is_catalog" not in st.session_state:
    st.session_state.target_role_is_catalog = False


def get_auth_headers():
    if not st.session_state.access_token:
        return {}

    return {"Authorization": f"Bearer {st.session_state.access_token}"}


def get_error_message(response, fallback_message):
    try:
        data = response.json()
    except requests.exceptions.JSONDecodeError:
        return fallback_message

    if isinstance(data, dict):
        detail = data.get("detail")
        if isinstance(detail, list):
            return "; ".join(str(item.get("msg", item)) for item in detail)
        if detail:
            return str(detail)

    return fallback_message


def normalize_skill_name(value):
    return " ".join(str(value or "").strip().lower().split())


_GITHUB_URL_PREFIXES = (
    "https://github.com/",
    "http://github.com/",
    "https://www.github.com/",
    "http://www.github.com/",
    "www.github.com/",
    "github.com/",
)


def normalize_github_username(value):
    """Mirror of backend app.services.github_client.normalize_github_username --
    strips a pasted profile URL / '@' / trailing path so the user sees the
    bare login that actually gets stored. The backend re-normalizes on save,
    so this is just immediate feedback, not the authoritative guard."""
    if not value:
        return ""
    cleaned = str(value).strip()
    lowered = cleaned.lower()
    for prefix in _GITHUB_URL_PREFIXES:
        if lowered.startswith(prefix):
            cleaned = cleaned[len(prefix):]
            break
    cleaned = cleaned.strip().lstrip("@").strip("/")
    for separator in ("/", "?", "#", " "):
        if separator in cleaned:
            cleaned = cleaned.split(separator, 1)[0]
    return cleaned.strip()


@st.cache_data
def load_recognized_technical_skills():
    if not TECHNICAL_SKILLS_PATH.exists():
        return set()

    with TECHNICAL_SKILLS_PATH.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or "skill" not in reader.fieldnames:
            return set()

        return {
            normalized_skill
            for row in reader
            if (normalized_skill := normalize_skill_name(row.get("skill")))
        }


def is_recognized_technical_skill(skill):
    return normalize_skill_name(skill.get("skill_name")) in load_recognized_technical_skills()


def format_skill_source(source):
    return normalize_skill_name(source).replace("_", " ")


def api_request(method, path, spinner_text="Contacting backend...", **kwargs):
    try:
        with st.spinner(spinner_text):
            return requests.request(
                method,
                f"{BACKEND_URL}{path}",
                timeout=kwargs.pop("timeout", 10),
                **kwargs,
            )
    except requests.exceptions.RequestException as error:
        st.error(f"Backend request failed: {error}")
        return None


def require_login():
    if not st.session_state.is_logged_in or not st.session_state.access_token:
        st.warning("Please log in before using this feature.")
        return False

    return True


def save_token(token_data):
    st.session_state.access_token = token_data["access_token"]
    st.session_state.is_logged_in = True


def login_user(email, password):
    response = api_request(
        "POST",
        "/auth/login",
        data={"username": email, "password": password},
        spinner_text="Logging in...",
    )

    if response is not None and response.status_code == 200:
        save_token(response.json())
        return True, "Logged in successfully"

    if response is None:
        return False, "Backend is not reachable"

    return False, get_error_message(response, "Login failed")


def register_user(email, password):
    response = api_request(
        "POST",
        "/auth/register",
        json={"email": email, "password": password},
        spinner_text="Creating account...",
    )

    if response is not None and response.status_code == 201:
        return login_user(email, password)

    if response is None:
        return False, "Backend is not reachable"

    return False, get_error_message(response, "Registration failed")


def logout_user():
    st.session_state.access_token = None
    st.session_state.is_logged_in = False
    st.rerun()


def clear_profile_session_data():
    keys_to_clear = [
        "cached_profile",
        "cached_skills",
        "cached_recommendation",
        "cached_recommendations",
        "recommendation",
        "recommendations",
        "recommendation_result",
        "recommendation_diff",
        "recommendation_react_trace",
        "recommendation_orchestration",
        "extracted_skills",
        "resume_bytes",
        "resume_filename",
        "target_role_selection",
        "target_role_is_catalog",
        "target_role_mode",
    ]

    for key in keys_to_clear:
        if key in st.session_state:
            del st.session_state[key]


def reset_profile_data():
    if not require_login():
        return

    response = api_request(
        "DELETE",
        "/profile/reset",
        headers=get_auth_headers(),
        spinner_text="Resetting profile data...",
    )

    if response is not None and response.status_code == 200:
        clear_profile_session_data()
        st.session_state.reset_success_message = response.json().get(
            "message",
            "Profile data reset successfully",
        )
        st.rerun()

    if response is not None:
        st.error(get_error_message(response, "Could not reset profile data"))


def test_backend_connection():
    response = api_request(
        "GET",
        "/health",
        spinner_text="Checking backend connection...",
    )

    if response is not None and response.status_code == 200:
        st.success("Backend connection is working.")
    elif response is not None:
        st.error(get_error_message(response, "Backend connection failed."))


def show_backend_connection_button():
    with st.sidebar:
        if st.button("Test Backend Connection"):
            test_backend_connection()


def show_login_register_page():
    tab_login, tab_register = st.tabs(["Login", "Register"])

    with tab_login:
        with st.form("login_form"):
            email = st.text_input("Email", key="login_email")
            password = st.text_input("Password", type="password", key="login_password")
            submitted = st.form_submit_button("Login")

        if submitted:
            success, message = login_user(email, password)
            if success:
                st.success(message)
                st.rerun()
            else:
                st.error(message)

    with tab_register:
        with st.form("register_form"):
            email = st.text_input("Email", key="register_email")
            password = st.text_input(
                "Password",
                type="password",
                key="register_password",
                help="At least 8 characters.",
            )
            submitted = st.form_submit_button("Register")

        if submitted:
            success, message = register_user(email, password)
            if success:
                st.success("Registered and logged in successfully")
                st.rerun()
            else:
                st.error(message)


def load_available_roles():
    response = api_request(
        "GET",
        "/recommend/roles",
        headers=get_auth_headers(),
        spinner_text="Loading role list...",
    )

    if response is not None and response.status_code == 200:
        return response.json()

    if response is not None:
        st.error(get_error_message(response, "Could not load role list"))

    return []


def _render_skill_management_section():
    st.subheader("Extracted & Stored Skills")
    st.info("Resume extracted skills appear automatically here.")
    st.caption("Only recognized technical skills are displayed.")

    response = api_request(
        "GET",
        "/profile/skills",
        headers=get_auth_headers(),
        spinner_text="Loading skills...",
    )

    skills = []
    if response is not None and response.status_code == 200:
        skills = response.json()
    elif response is not None:
        st.error(get_error_message(response, "Could not load skills"))

    displayed_skills = [skill for skill in skills if is_recognized_technical_skill(skill)]

    if displayed_skills:
        skill_pills = []
        for skill in displayed_skills:
            skill_name = skill.get("skill_name", "")
            source = format_skill_source(skill.get("source"))
            display_text = f"{skill_name} ({source})" if source else skill_name
            pill_html = f'<span style="background-color: #1e2a3a; border: 2px solid #00bcd4; border-radius: 12px; padding: 4px 12px; display: inline-block; margin: 4px 4px 4px 0; font-size: 14px;">{display_text}</span>'
            skill_pills.append(pill_html)
        st.markdown(" ".join(skill_pills), unsafe_allow_html=True)
    else:
        st.write("No recognized technical skills to display yet.")

    st.subheader("Add Manual Skills")

    with st.form("manual_skills_form"):
        skills_text = st.text_input("Skills", placeholder="Python, SQL, TensorFlow")
        submitted = st.form_submit_button("Add Skills")

    if submitted:
        skill_names = [
            skill.strip()
            for skill in skills_text.split(",")
            if skill.strip()
        ]

        if not skill_names:
            st.warning("Enter at least one skill.")
            return

        added_count = 0
        for skill_name in skill_names:
            skill_data = {
                "skill_name": skill_name,
                "source": "manual_input",
                "confidence": 1.0,
            }
            response = api_request(
                "POST",
                "/profile/skills",
                json=skill_data,
                headers=get_auth_headers(),
                spinner_text=f"Adding {skill_name}...",
            )

            if response is not None and response.status_code == 200:
                added_count += 1
            elif response is not None:
                st.error(
                    get_error_message(
                        response,
                        f"Could not add skill: {skill_name}",
                    )
                )

        if added_count:
            st.success(f"Added {added_count} skill(s) successfully.")
            st.rerun()


def _render_certifications_education_section():
    st.subheader("Certifications & Education We Found")
    st.caption(
        "Best-effort extraction from your resume -- may be incomplete or "
        "miss entries, especially for certifications. Not a confirmed record."
    )

    cert_response = api_request(
        "GET",
        "/profile/certifications",
        headers=get_auth_headers(),
        spinner_text="Loading certifications...",
    )
    certifications = []
    if cert_response is not None and cert_response.status_code == 200:
        certifications = cert_response.json().get("certifications", [])
    elif cert_response is not None:
        st.error(get_error_message(cert_response, "Could not load certifications"))

    st.markdown("**Certifications we found**")
    if certifications:
        pills = []
        for cert in certifications:
            pill_html = (
                f'<span style="background-color: #1e2a3a; border: 2px solid #00bcd4; '
                f'border-radius: 12px; padding: 4px 12px; display: inline-block; '
                f'margin: 4px 4px 4px 0; font-size: 14px;">{cert}</span>'
            )
            pills.append(pill_html)
        st.markdown(" ".join(pills), unsafe_allow_html=True)
    else:
        st.write("No certifications found in your resume yet.")

    edu_response = api_request(
        "GET",
        "/profile/education",
        headers=get_auth_headers(),
        spinner_text="Loading education...",
    )
    education_entries = []
    if edu_response is not None and edu_response.status_code == 200:
        education_entries = edu_response.json().get("education", [])
    elif edu_response is not None:
        st.error(get_error_message(edu_response, "Could not load education"))

    st.markdown("**Education we found**")
    if education_entries:
        for entry in education_entries:
            date_start = entry.get("date_start") or "?"
            date_end = entry.get("date_end") or "?"
            raw_text = entry.get("raw_text", "")
            st.write(f"- ({date_start} – {date_end}) {raw_text}")
    else:
        st.write("No education entries found in your resume yet.")


def show_onboarding():
    st.header("Onboarding")
    st.divider()

    if not require_login():
        return

    profile = {}
    response = api_request(
        "GET",
        "/profile/me",
        headers=get_auth_headers(),
        spinner_text="Loading profile...",
    )

    if response is not None and response.status_code == 200:
        profile = response.json()
    elif response is not None and response.status_code != 404:
        st.warning(get_error_message(response, "Could not load your profile"))

    preferred_roles = profile.get("preferred_roles") or []

    with st.form("profile_form"):
        name = st.text_input("Name", value=profile.get("name", ""))
        education = st.text_input("Education", value=profile.get("education") or "")
        experience_years = st.number_input(
            "Experience years",
            min_value=0.0,
            step=0.5,
            value=float(profile.get("experience_years") or 0.0),
        )
        career_goal = st.text_area(
            "Career goal",
            value=profile.get("career_goal") or "",
        )
        preferred_roles_text = st.text_input(
            "Preferred roles",
            value=", ".join(preferred_roles),
        )
        preferred_location = st.text_input(
            "Preferred location",
            value=profile.get("preferred_location") or "",
        )
        github_username = st.text_input(
            "GitHub username (optional)",
            value=profile.get("github_username") or "",
            help="Just the username (e.g. octocat) -- a pasted profile URL is "
                 "cleaned automatically. Public repos, languages, and README "
                 "content are used to supplement skills found in your resume.",
        )
        submitted = st.form_submit_button("Save Profile")

    if submitted:
        roles = [
            role.strip()
            for role in preferred_roles_text.split(",")
            if role.strip()
        ]
        clean_github_username = normalize_github_username(github_username)
        profile_data = {
            "name": name,
            "education": education or None,
            "experience_years": experience_years,
            "career_goal": career_goal or None,
            "preferred_roles": roles,
            "preferred_location": preferred_location or None,
            "github_username": clean_github_username or None,
        }

        response = api_request(
            "POST",
            "/profile",
            json=profile_data,
            headers=get_auth_headers(),
            spinner_text="Saving profile...",
        )

        if response is not None and response.status_code == 200:
            st.success("Profile saved successfully.")
            if clean_github_username and clean_github_username != github_username.strip():
                st.caption(f"GitHub username stored as: {clean_github_username}")
        elif response is not None:
            st.error(get_error_message(response, "Could not save profile"))

    st.divider()
    st.subheader("Upload Resume")
    resume_file = st.file_uploader("Upload PDF resume", type=["pdf"])

    if resume_file is not None:
        if st.button("Upload Resume"):
            file_bytes = resume_file.getvalue()
            files = {"file": (resume_file.name, file_bytes, "application/pdf")}
            response = api_request(
                "POST",
                "/resume/upload",
                files=files,
                headers=get_auth_headers(),
                spinner_text="Uploading resume and extracting skills...",
                timeout=120,
            )

            if response is not None and response.status_code == 200:
                extracted_skills = response.json().get("extracted_skills", [])
                st.success("Resume uploaded successfully.")

                if extracted_skills:
                    st.write("Extracted skills:")
                    st.write(", ".join(item["skill"] for item in extracted_skills))
                else:
                    st.info("No skills were extracted from this resume.")

                st.info("Extracted skills are saved automatically and reviewable below.")

                # Cached for the Recommendation page, so the pipeline can be
                # re-run (e.g. after changing the target role) without
                # re-uploading -- server-side hash caching still decides
                # whether it actually needs to re-extract skills.
                st.session_state.resume_bytes = file_bytes
                st.session_state.resume_filename = resume_file.name
            elif response is not None:
                st.error(get_error_message(response, "Could not upload resume"))

    if st.session_state.resume_bytes:
        st.caption(f"Resume ready for recommendations: {st.session_state.resume_filename}")

    st.divider()
    _render_skill_management_section()

    # Hidden for 2026-09-02 review -- education/cert entries have a known
    # segmentation-quality issue (garbled raw_text, missing date_start, cert
    # headers with a trailing colon not detected); see NOTES.md. Re-enable by
    # uncommenting the divider + call below. _render_certifications_education_section()
    # and all backend extraction/storage are untouched.
    # st.divider()
    # _render_certifications_education_section()

    st.divider()
    st.subheader("Target Role")
    st.caption("Choose the role to evaluate your skills against on the Recommendation page.")
    role_categories = load_available_roles()

    # The "My role isn't listed" (free-text role) option is hidden: only
    # catalog roles can be scored, so a typed role could never be used.
    # To bring it back, restore the st.radio below and its two options:
    #   mode = st.radio("Role source", ["Pick from catalog", "My role isn't listed"],
    #                   key="target_role_mode", horizontal=True)
    mode = "Pick from catalog"

    if mode == "Pick from catalog":
        current_selection = st.session_state.get("target_role_selection")
        default_index = role_categories.index(current_selection) if current_selection in role_categories else None
        selected = st.selectbox(
            "Target role",
            role_categories,
            index=default_index,
            placeholder="Select a role...",
        )
        st.session_state.target_role_selection = selected
        st.session_state.target_role_is_catalog = selected is not None
    else:
        manual_default = (
            st.session_state.get("target_role_selection") or ""
            if not st.session_state.get("target_role_is_catalog")
            else ""
        )
        manual_role = st.text_input(
            "Type your target role",
            value=manual_default,
            key="target_role_manual_text",
            placeholder="e.g. Site Reliability Engineer",
        )
        typed_role = manual_role.strip() or None
        st.session_state.target_role_selection = typed_role
        st.session_state.target_role_is_catalog = False
        if typed_role:
            st.warning(
                "This role isn't in our curated catalog, so best-fit scoring "
                "isn't available for it yet. It will be saved here, but "
                "'Generate Recommendation' stays disabled until catalog "
                "coverage expands to include it."
            )

    # Cache debug panel: developer-only. Off unless SHOW_CACHE_DEBUG=true is set
    # in .streamlit/secrets.toml or the environment, so the deployed app hides it.
    if _setting("SHOW_CACHE_DEBUG", "false").strip().lower() == "true":
        st.divider()
        _render_cache_debug_section()


def _render_cache_debug_section():
    with st.expander("Cache debug", expanded=False):
        if st.button("Refresh", key="cache_debug_refresh"):
            st.rerun()

        response = api_request(
            "GET",
            "/debug/cache-state",
            headers=get_auth_headers(),
            spinner_text="Loading cache state...",
        )

        if response is None:
            return
        if response.status_code != 200:
            st.warning(get_error_message(response, "Could not load cache state"))
            return

        state = response.json()

        skills_note = (
            "Skills will be re-extracted on next upload"
            if state["would_reextract_skills"]
            else "Skills are cached, will reuse"
        )
        ott_note = (
            "OTT results will be recomputed on next request"
            if state["would_recompute_ott"]
            else "OTT results are cached, will reuse"
        )

        rows = [
            ("resume_hash", state["resume_hash"], ""),
            ("extractor_version", state["extractor_version"], ""),
            ("skills_extracted_at", state["skills_extracted_at"], ""),
            ("extracted_skills_populated", state["extracted_skills_populated"], ""),
            ("extracted_skills_count", state["extracted_skills_count"], ""),
            ("would_reextract_skills", state["would_reextract_skills"], skills_note),
            ("ott_results_populated", state["ott_results_populated"], ""),
            ("ott_results_size_bytes", state["ott_results_size_bytes"], ""),
            ("ott_computed_at", state["ott_computed_at"], ""),
            ("ott_reg", state["ott_reg"], ""),
            ("ott_tau", state["ott_tau"], ""),
            ("ott_num_iters", state["ott_num_iters"], ""),
            ("would_recompute_ott", state["would_recompute_ott"], ott_note),
        ]
        st.table(
            {
                "field": [r[0] for r in rows],
                "value": [_normalize_cache_debug_value(r[1]) for r in rows],
                "note": [r[2] for r in rows],
            }
        )


def show_list_items(items, empty_message):
    if items:
        for item in items:
            st.write(f"- {item}")
    else:
        st.write(empty_message)


def format_match_score(match_score):
    if match_score is None:
        return None

    score = float(match_score)
    if 0 <= score <= 1:
        score = score * 100

    return round(score, 3)


# Matches a per-skill coverage suffix the synthesis model sometimes appends to
# a missing skill, e.g. "kubernetes – fulfillment ratio 0.759",
# "terraform (fulfilment ratio: 0.76)", "docker — coverage 0.7". The backend
# no longer passes fulfillment_ratio into the synthesis prompt (see
# _build_synthesis_payload in pipeline.py), so this is a display-side
# belt-and-suspenders scrub for older cached reports or stray phrasing. The
# best-fit percentage ("95.735%") and other prose numbers are left untouched --
# this only fires right after the words "fulfil(l)ment"/"coverage".
_PER_SKILL_RATIO_SUFFIX_RE = re.compile(
    r"\s*[–—:(\-]*\s*"
    r"(?:fulfil?lment|coverage)\s*(?:ratio|score|level)?"
    r"(?:\s+(?:of|is|at))?"
    r"\s*[:=]?\s*"
    r"\d+(?:\.\d+)?%?"
    r"\s*\)?",
    re.IGNORECASE,
)


def _strip_per_skill_ratios(text):
    if not text:
        return text
    return _PER_SKILL_RATIO_SUFFIX_RE.sub("", text)


def _normalize_cache_debug_value(value):
    if value is None:
        return "None"
    if isinstance(value, (bool, int, float)):
        return str(value)
    return str(value)


def get_recommendation_track(recommendation):
    return recommendation.get("role_category") or recommendation.get("role") or "Not available"


# How many top-priority missing skills the "Learn Next" panel shows.
LEARN_NEXT_COUNT = 3


def _coverage_label(fulfillment_ratio):
    """Two bands, not a raw percentage -- fulfillment_ratio is an
    embedding-transport coverage signal, not a literal "percent of this skill
    you have," so a bucketed label is more honest than implying that level of
    precision."""
    if fulfillment_ratio is not None and fulfillment_ratio >= 0.5:
        return "partially covered"
    return "largely missing"


def display_recommendation(recommendation):
    role_category = get_recommendation_track(recommendation)
    match_score = format_match_score(recommendation.get("match_score"))
    missing_skills = recommendation.get("missing_skills", [])
    recommended_courses = recommendation.get("recommended_courses", [])
    recommended_projects = recommendation.get("recommended_projects", [])
    recommended_certifications = recommendation.get("recommended_certifications", [])
    no_catalog_skill_data = recommendation.get("_no_catalog_skill_data", False)

    career_readiness_report = recommendation.get("career_readiness_report", "")
    if career_readiness_report:
        with st.container(border=True):
            st.subheader("AI Career Readiness Report")
            st.info(career_readiness_report)
        st.divider()

    is_ott = recommendation.get("_is_ott", False)

    with st.container(border=True):
        st.header("Recommended Career Track")
        st.success(role_category)

        st.divider()

        if no_catalog_skill_data:
            st.warning(
                "This role doesn't have enough skill data in our catalog yet "
                "to generate a best-fit score or skill-gap breakdown."
            )
        else:
            st.subheader("Best Fit Score" if is_ott else "Match Score")
            if match_score is None:
                st.write("Not available")
            else:
                st.progress(match_score / 100)
                st.metric(
                    label="Best Fit Score" if is_ott else "Match Score",
                    value=f"{match_score:.3f}%",
                )
                if is_ott:
                    st.caption(
                        "Optimal-transport fit score for this role, counting only the "
                        "required skills one of your skills genuinely matches -- not an "
                        "absolute readiness percentage."
                    )
                    raw_score = format_match_score(recommendation.get("raw_match_score"))
                    if raw_score is not None and raw_score != match_score:
                        st.caption(f"{raw_score:.3f}% before the genuine-match filter.")
                    matched = recommendation.get("_ott_matched_count")
                    required = recommendation.get("_ott_required_count")
                    if matched is not None and required is not None:
                        st.write(f"**{matched} of {required}** required skills directly matched")

    has_priority = any(gap.get("estimated_gain") is not None for gap in missing_skills)

    # "Learn next": the top missing skills by estimated gain to the fit score.
    # The list is already priority-ordered by the backend, so this is just the
    # head of it, each paired with a matched course/cert if one exists.
    if not no_catalog_skill_data and missing_skills and has_priority:
        resources_by_skill = {}
        for resource in recommended_certifications + recommended_courses:
            resources_by_skill.setdefault(resource.get("skill"), resource)

        st.divider()
        with st.container(border=True):
            st.subheader("Learn Next")
            st.caption(
                "Your highest-priority missing skills: the ones this role weights most, so "
                "closing them would raise your fit score the most. Gains are estimates."
            )
            for rank, gap in enumerate(missing_skills[:LEARN_NEXT_COUNT], start=1):
                gain_points = (gap.get("estimated_gain") or 0) * 100
                coverage = _coverage_label(gap.get("fulfillment_ratio"))
                st.markdown(f"**{rank}. {gap.get('skill', '')}** — ≈ +{gain_points:.1f} pts fit score · {coverage}")
                resource = resources_by_skill.get(gap.get("skill"))
                if resource:
                    kind = "Certification" if resource.get("resource_type") == "certification" else "Course"
                    st.caption(f"{kind}: {resource.get('resource_name', '')} ({resource.get('provider', '')})")

    st.divider()
    with st.container(border=True):
        st.subheader("Missing Skills")
        if no_catalog_skill_data:
            st.info("No skill-gap data available for this role yet.")
        elif missing_skills:
            st.caption(
                "Sorted by learning priority: skills this role weights most come first."
                if has_priority
                else "Sorted with the least-covered skills first."
            )
            skill_pills = []
            for gap in missing_skills:
                skill = gap.get("skill", "")
                label = _coverage_label(gap.get("fulfillment_ratio"))
                color = "#4a3a00" if label == "partially covered" else "#3a1414"
                if gap.get("estimated_gain") is not None:
                    label = f"{label} · ≈ +{gap['estimated_gain'] * 100:.1f} pts"
                pill_html = (
                    f'<span style="background-color: {color}; border: 1px solid #00bcd4; '
                    f'border-radius: 8px; padding: 6px 12px; display: inline-block; '
                    f'margin: 4px 4px 4px 0; color: white; font-size: 14px;">{skill} '
                    f'<span style="opacity: 0.75; font-size: 12px;">({label})</span></span>'
                )
                skill_pills.append(pill_html)
            st.markdown(" ".join(skill_pills), unsafe_allow_html=True)
        else:
            st.info("No missing skills found.")

    # Recommended Certifications & Courses -- deterministic skill_resources.py
    # lookups driven off missing_skills (Step 8), not a live search. Omitted
    # entirely (no section shown) if nothing matched, rather than an empty
    # "no results" box for a section the user never asked about explicitly.
    if recommended_certifications or recommended_courses:
        st.divider()
        with st.container(border=True):
            st.subheader("Recommended Certifications & Courses")
            st.caption(
                "Based on your top missing skills for this role -- not a "
                "live search, and not every missing skill has a matched "
                "resource yet."
            )
            for resource in recommended_certifications + recommended_courses:
                kind = "Certification" if resource.get("resource_type") == "certification" else "Course"
                resource_card_html = f"""
                <div style="margin-bottom: 12px; padding: 12px; background-color: #0f1419; border-radius: 8px;">
                    <div style="color: white; font-weight: bold; font-size: 15px;">{resource.get('resource_name', '')}</div>
                    <div style="color: #8b949e; font-size: 13px; margin-top: 4px;">{kind} • {resource.get('provider', '')} • for {resource.get('skill', '')}</div>
                </div>
                """
                st.markdown(resource_card_html, unsafe_allow_html=True)

    # Live Job Listings -- rendered from the same recommended_jobs data the
    # pipeline scraped once and fed into the AI report, not a fresh scrape.
    # This keeps the two sections from ever disagreeing (see job_scraper.py:
    # scrape_jobs() is uncached/non-deterministic, so two separate calls
    # routinely returned different results before this fix).
    jobs = recommendation.get("recommended_jobs") or []
    st.divider()
    with st.container(border=True):
        st.subheader("Live Job Listings")
        if jobs:
            for job in jobs:
                job_card_html = f"""
                <div style="margin-bottom: 16px; padding: 12px; background-color: #0f1419; border-radius: 8px;">
                    <div style="color: white; font-weight: bold; font-size: 16px; margin-bottom: 8px;">{job['title']}</div>
                    <div style="color: #8b949e; font-size: 14px; margin-bottom: 8px;">{job['company']} • {job['location']}</div>
                    <a href="{job['link']}" target="_blank" style="color: #00bcd4; text-decoration: none; font-size: 14px;">View Job →</a>
                </div>
                """
                st.markdown(job_card_html, unsafe_allow_html=True)
        else:
            st.info("No live job listings were found for this role.")


def agent_pipeline_response_to_recommendation(data):
    ranked_roles = data.get("ranked_roles") or []
    top = ranked_roles[0] if ranked_roles else {}
    raw_skill_gaps = data.get("_raw_skill_gaps") or []
    # Kept as {skill, fulfillment_ratio} pairs (not just skill names) so the
    # Missing Skills display can show real gradation -- get_ott_missing_skills_for_role()
    # already sorts worst-first, this just stops throwing the ratio away.
    missing_skills = [
        {
            "skill": gap["skill"],
            "fulfillment_ratio": gap.get("fulfillment_ratio"),
            # Learning priority from the backend (prioritize_missing_skills):
            # estimated gain to the fit score if this skill is closed, 0-1.
            "estimated_gain": gap.get("estimated_gain"),
        }
        for gap in (data.get("missing_skills") or [])[:10]
    ]
    required_count = len(raw_skill_gaps) or None

    return {
        "role": top.get("role"),
        # The genuine-match score (only required skills one of the user's
        # skills genuinely matches earn credit) -- the same number the report
        # quotes. The raw transport score is kept for comparison.
        "match_score": data.get("genuine_fit_score", top.get("readiness_score")),
        "raw_match_score": top.get("readiness_score"),
        "missing_skills": missing_skills,
        # Deterministic skill_resources.py lookups (Step 8) -- not stubs
        # anymore, read straight from the backend response.
        "recommended_courses": data.get("recommended_courses") or [],
        "recommended_projects": [],
        "recommended_certifications": data.get("recommended_certifications") or [],
        "recommended_jobs": data.get("recommended_jobs") or [],
        "_is_ott": True,
        "_ott_matched_count": data.get("genuine_match_count"),
        "_ott_required_count": required_count,
        # True when a role was ranked but has zero catalog-required skills to
        # score against (e.g. "Computer Occupations, All Other") -- distinct
        # from ranked_roles being empty entirely (unresolvable role, handled
        # separately in show_recommendation()). skill_gaps is populated for
        # every other role regardless of match quality, so an empty
        # _raw_skill_gaps here specifically means "no catalog skill data,"
        # not "user matched nothing." Lets the UI show an honest message
        # instead of a contradictory 0.000%-plus-no-missing-skills combo.
        "_no_catalog_skill_data": bool(ranked_roles) and not raw_skill_gaps,
        # Step 9: skill-name snapshot at generation time, for staleness
        # detection in show_recommendation() -- compared against a fresh
        # GET /profile/skills read on later renders.
        "_skill_names_snapshot": data.get("user_profile", {}).get("skill_names", []),
        "final_report": data.get("final_report", ""),
        "report_source": data.get("report_source", ""),
    }


def has_valid_backend_cache():
    """Checks the backend/DB directly (via /debug/cache-state) for whether
    this user already has valid cached skills -- independent of
    st.session_state, which resets on every server restart even though the
    DB cache does not."""
    response = api_request(
        "GET",
        "/debug/cache-state",
        headers=get_auth_headers(),
        spinner_text="Checking for cached resume data...",
    )
    if response is None or response.status_code != 200:
        return False

    cache_state = response.json()
    return bool(cache_state.get("extracted_skills_populated") and cache_state.get("resume_hash"))


def _current_skill_names_signature():
    """Best-effort current skill-name list, for staleness comparison against
    a generated recommendation's _skill_names_snapshot. Reads GET
    /profile/skills, which covers resume-derived and manually-added skills
    (both write to the UserSkill table -- see /resume/upload and
    POST /profile/skills) but NOT GitHub-derived skills, which live only in
    UserMetadata.extracted_github_skills and are never written to UserSkill.
    A GitHub-only change (e.g. new repos since the last 24h sync) won't
    trigger the staleness banner below -- a known, disclosed gap rather than
    a silent claim of full coverage. Returns None on a request failure, so
    callers can skip the comparison rather than false-flag staleness."""
    response = api_request(
        "GET",
        "/profile/skills",
        headers=get_auth_headers(),
        spinner_text="Checking for skill changes...",
    )
    if response is None or response.status_code != 200:
        return None
    return [skill.get("skill_name", "") for skill in response.json()]


def _build_recommendation_diff(previous, new):
    """Session-level before/after comparison -- no persistence, just diffs
    the outgoing recommendation_result (still in session_state right before
    being overwritten) against the freshly generated one. Only meaningful
    when both are for the same role; a role switch is a different question,
    not "progress," so no diff is shown across a role change. Returns None
    if there's nothing to compare or nothing actually changed."""
    if not previous or not new:
        return None
    if previous.get("role") != new.get("role"):
        return None

    previous_score = previous.get("match_score")
    new_score = new.get("match_score")
    score_delta = None
    if previous_score is not None and new_score is not None:
        score_delta = (new_score - previous_score) * 100

    previous_missing = {gap["skill"] for gap in (previous.get("missing_skills") or [])}
    new_missing = {gap["skill"] for gap in (new.get("missing_skills") or [])}
    resolved = sorted(previous_missing - new_missing)
    newly_missing = sorted(new_missing - previous_missing)

    nothing_changed = (
        (score_delta is None or abs(score_delta) < 0.001)
        and not resolved
        and not newly_missing
    )
    if nothing_changed:
        return None

    return {
        "score_delta": score_delta,
        "missing_before": len(previous_missing),
        "missing_after": len(new_missing),
        "resolved": resolved,
        "newly_missing": newly_missing,
    }


def _render_recommendation_diff(diff):
    with st.container(border=True):
        st.subheader("What Changed Since Your Last Recommendation")
        parts = []
        if diff["score_delta"] is not None:
            if diff["score_delta"] > 0:
                parts.append(f"Best fit score up {abs(diff['score_delta']):.3f} points")
            elif diff["score_delta"] < 0:
                parts.append(f"Best fit score down {abs(diff['score_delta']):.3f} points")
        parts.append(f"Missing skills: {diff['missing_before']} → {diff['missing_after']}")
        st.write(" · ".join(parts))
        if diff["resolved"]:
            st.success(f"Resolved: {', '.join(diff['resolved'])}")
        if diff["newly_missing"]:
            st.info(f"Newly showing as missing: {', '.join(diff['newly_missing'])}")


def _github_enrichment_snapshot(payload, from_resync):
    """Distil a pipeline response down to what the 'Skills from GitHub' section
    needs, so it can be stashed in session_state and re-rendered on later
    reruns without re-calling the pipeline.

    skill_names = every merged skill tagged source == "github" -- i.e. the
    skills GitHub *won* the confidence tie for, which is exactly "what
    enrichment added beyond the resume" (a skill the resume also matched more
    confidently stays source == "resume" after _merge_skill_sources()).
    error = the backend's now-surfaced fetch-failure reason (rate limit / bad
    username / network), or None if the fetch didn't fail."""
    extracted_skills = payload.get("extracted_skills") or []
    stage_errors = payload.get("stage_errors") or {}
    return {
        "skill_names": sorted(
            skill.get("skill", "")
            for skill in extracted_skills
            if skill.get("source") == "github"
        ),
        "total_skills": len(extracted_skills),
        "error": stage_errors.get("enrich_with_github_skills"),
        "from_resync": bool(from_resync),
        # Only the agentic endpoint sends github_enriched; False there means
        # the agent decided not to merge GitHub this run (or had no username).
        # Absent (None) on the standard path, which always merges GitHub.
        "skipped_by_agent": payload.get("github_enriched") is False,
    }


def _render_github_skills_section():
    """Secondary, expandable diagnostic: did GitHub enrichment actually
    contribute skills, and if not, why. Prefers the last pipeline run's
    snapshot (immediate before/after feedback right after a run); falls
    back to /debug/cache-state for fetch-status / username-set / raw count
    when there's no fresh run this session or the contributed set is empty."""
    snapshot = st.session_state.get("github_enrichment")
    github_skill_names = list((snapshot or {}).get("skill_names") or [])

    # Agentic run where the agent didn't merge GitHub: that's its decision,
    # not a failed or empty sync, so don't fall through to the cache-state
    # explanations below (they'd misdescribe it).
    if snapshot and snapshot.get("skipped_by_agent") and not snapshot.get("error"):
        with st.expander("Skills from GitHub (not used this run)", expanded=False):
            st.info(
                "In agentic mode the agent decided not to pull in GitHub skills for "
                "this run (it judged your resume coverage sufficient, or no GitHub "
                "username is set). See the agent trace for its reasoning."
            )
        return

    # Only spend a round trip when the snapshot alone can't tell the whole
    # story: no run yet this session, or a run that added nothing and didn't
    # error (need fetch_status / username to say *why* it was empty).
    cache_state = None
    if not github_skill_names and not (snapshot and snapshot.get("error")):
        response = api_request(
            "GET",
            "/debug/cache-state",
            headers=get_auth_headers(),
            spinner_text="Checking GitHub enrichment status...",
        )
        if response is not None and response.status_code == 200:
            cache_state = response.json()

    if snapshot is None and cache_state is None:
        return  # nothing to report at all

    error = snapshot.get("error") if snapshot else None
    fetch_status = cache_state.get("github_fetch_status") if cache_state else None
    fetched_username = cache_state.get("github_fetched_username") if cache_state else None
    raw_github_count = cache_state.get("github_skills_count") if cache_state else None

    header = (
        f"Skills from GitHub ({len(github_skill_names)})"
        if snapshot
        else "Skills from GitHub"
    )
    expanded = bool(snapshot and snapshot.get("from_resync"))
    with st.expander(header, expanded=expanded):
        if github_skill_names:
            st.caption(
                "Skills GitHub added to your profile beyond what your resume "
                "already covered — extracted from your public repo names, "
                "primary languages, and README text."
            )
            st.write(", ".join(github_skill_names))
            return

        # Contributed set is empty -- say why, using the fields the earlier
        # silent-failure fix added (snapshot["error"] on a fresh run, plus
        # /debug/cache-state's github_fetch_status / github_fetched_username otherwise).
        if error:
            st.warning(f"GitHub sync failed: {error}")
            st.caption(
                "Resolve the cause (or wait out a rate limit), then generate again "
                "-- a failed sync is always retried."
            )
        elif fetch_status == "failed":
            st.warning(
                "The last GitHub sync failed. A failed sync is never cached, so "
                "it is retried on your next recommendation."
            )
        elif cache_state is not None and not fetched_username:
            st.info(
                "No GitHub username has been synced. Add one on the Onboarding "
                "page, then generate a recommendation -- the agent will pull in "
                "skills from your public repos if they're useful for your target role."
            )
        elif cache_state is not None and fetch_status is None:
            st.info(
                "GitHub hasn't been synced for the current profile yet. Generate a "
                "recommendation -- the agent fetches it if it's useful for your target role."
            )
        elif raw_github_count and snapshot is not None:
            # snapshot present => merged github-sourced count is genuinely 0,
            # so the raw skills GitHub read were all already in the resume.
            st.info(
                f"GitHub sync succeeded and read {raw_github_count} skill(s) from "
                "your repos, but they were all already covered by your resume — "
                "nothing new to add. That's a normal outcome."
            )
        elif raw_github_count:
            st.info(
                f"GitHub sync succeeded — {raw_github_count} skill(s) read from "
                "your repos. Generate a recommendation to see which were merged "
                "into your profile."
            )
        else:
            st.info(
                "GitHub sync found no additional skills beyond your resume. "
                "That's a real outcome, not a failure."
            )
        if snapshot is None:
            st.caption("Run a recommendation to see which skills GitHub contributes.")


def _run_recommendation_pipeline(
    target_role,
    has_resume_this_session,
    previous_recommendation,
):
    """Runs the agent (/agent/run-pipeline-react) -- the default and only
    recommendation path. The backend falls back to the fixed pipeline on its
    own if the agent's LLM is unavailable, and says so in `orchestration`.
    GitHub re-syncing is the agent's job (check_github_freshness ->
    refresh_github), which is why there is no manual 'Resync GitHub' button.
    Returns the recommendation to render (new one, the previous one on a
    transport/HTTP failure, or None when the run produced no ranked roles)."""
    request_kwargs = {
        "headers": get_auth_headers(),
        "data": {"target_role": target_role},
        "spinner_text": (
            "The agent is analysing your profile and deciding which steps to run "
            "(first run may take a bit longer while the embedding model loads)..."
        ),
        "timeout": 300,
    }
    if has_resume_this_session:
        request_kwargs["files"] = {
            "file": (
                st.session_state.resume_filename or "resume.pdf",
                st.session_state.resume_bytes,
                "application/pdf",
            )
        }
    # else: omit "files" entirely -- the agent works from the resume skills
    # cached on the backend from the last upload.

    response = api_request("POST", "/agent/run-pipeline-react", **request_kwargs)

    if response is None:
        return previous_recommendation
    if response.status_code != 200:
        st.error(get_error_message(response, "Could not generate recommendation"))
        return previous_recommendation

    payload = response.json()
    st.session_state.recommendation_orchestration = {
        "mode": payload.get("orchestration"),
        "reason": payload.get("fallback_reason"),
    }
    # Stash the GitHub-enrichment outcome before the ranked-roles early return
    # -- the "Skills from GitHub" section should report a failed/empty sync
    # even when no role could be ranked.
    st.session_state.github_enrichment = _github_enrichment_snapshot(payload, from_resync=False)

    if not payload.get("ranked_roles"):
        st.session_state.recommendation_result = None
        st.session_state.recommendation_diff = None
        st.session_state.recommendation_react_trace = None
        st.info("No recommendations found for that role selection.")
        return None

    recommendation = agent_pipeline_response_to_recommendation(payload)
    st.session_state.recommendation_result = recommendation
    st.session_state.recommendation_diff = _build_recommendation_diff(
        previous_recommendation, recommendation
    )
    st.session_state.recommendation_react_trace = payload.get("react_trace") or None
    return recommendation


def show_recommendation():
    st.header("Recommendation")
    st.divider()

    if not require_login():
        return

    has_resume_this_session = bool(st.session_state.resume_bytes)
    # Only hit the backend when there's nothing in this session already --
    # avoids an extra round trip on every rerun once a resume is uploaded.
    can_use_cached_skills = has_resume_this_session or has_valid_backend_cache()

    if not can_use_cached_skills:
        st.warning("Upload your resume on the Onboarding page first.")
        return

    target_role = st.session_state.get("target_role_selection")
    if not target_role:
        st.warning("Choose a target role on the Onboarding page first.")
        return

    is_catalog_role = st.session_state.get("target_role_is_catalog", False)

    resume_caption = (
        st.session_state.resume_filename
        if has_resume_this_session
        else "using cached skills from a previous session"
    )
    st.caption(f"Evaluating: {target_role}  •  Resume: {resume_caption}")

    if not is_catalog_role:
        st.warning(
            "Best-fit scoring is only available for roles in our curated "
            "catalog right now. Go back to Onboarding and pick a catalog "
            "role to generate a recommendation."
        )

    recommendation = st.session_state.recommendation_result

    # Step 9: staleness detection. Role mismatch is free (already have both
    # values); skill-set mismatch costs one extra /profile/skills call, so
    # only make it when there's an actual recommendation to compare against.
    if recommendation:
        role_changed = recommendation.get("role") != target_role
        skills_changed = False
        if not role_changed:
            current_skills = _current_skill_names_signature()
            snapshot = recommendation.get("_skill_names_snapshot")
            if current_skills is not None and snapshot is not None:
                skills_changed = set(current_skills) != set(snapshot)

        if role_changed:
            st.warning(
                f"This recommendation is for **{recommendation.get('role')}**, but "
                f"**{target_role}** is now selected. Click 'Generate Recommendation' "
                "below to refresh it."
            )
        elif skills_changed:
            st.warning(
                "Your skills have changed since this recommendation was generated. "
                "Click 'Generate Recommendation' below to refresh it."
            )

    # The agent is the default path (no opt-in checkbox) and decides on its
    # own whether GitHub evidence is worth gathering and whether cached GitHub
    # data needs a re-sync -- so there is no separate 'Resync GitHub' button.
    generate_clicked = st.button(
        "Generate Recommendation",
        disabled=not is_catalog_role,
        help=(
            "An AI agent decides which steps to run for your profile: re-parsing "
            "your resume if needed, scoring you against the role, whether your "
            "GitHub is worth pulling in (and whether it needs a fresh sync), "
            "and finding jobs and learning resources. Its reasoning is shown "
            "in the trace below the results."
        ),
    )

    if generate_clicked:
        recommendation = _run_recommendation_pipeline(
            target_role,
            has_resume_this_session,
            previous_recommendation=st.session_state.recommendation_result,
        )

    # Diagnostic/confidence signal, kept visually secondary to the skill-gap
    # results below -- shows what GitHub enrichment contributed (or why it
    # didn't), using the run that the buttons above just fired.
    _render_github_skills_section()

    if recommendation:
        diff = st.session_state.get("recommendation_diff")
        if diff:
            st.divider()
            _render_recommendation_diff(diff)

        orchestration = st.session_state.get("recommendation_orchestration") or {}
        if orchestration.get("mode") == "standard_fallback":
            st.info(
                "The AI agent was unavailable for this run "
                f"({orchestration.get('reason') or 'unknown reason'}), so the standard "
                "fixed pipeline produced these results instead."
            )

        react_trace = st.session_state.get("recommendation_react_trace")
        if react_trace:
            st.divider()
            with st.expander("Agent trace (steps the agent chose, and why)", expanded=True):
                for step in react_trace:
                    forced_tag = " _(forced by the safety cap)_" if step.get("forced") else ""
                    st.write(f"**{step['iteration']}. {step['tool_name']}**{forced_tag}")
                    if step.get("reasoning"):
                        why = " ".join(step["reasoning"].split())
                        st.markdown(f"> _Why:_ {why}")
                    st.caption(step.get("result_summary", ""))

        recommendation["career_readiness_report"] = ""
        st.divider()
        display_recommendation(recommendation)

        st.divider()
        with st.container(border=True):
            is_ai_generated = recommendation.get("report_source") in ("groq", "ollama")
            if is_ai_generated:
                st.subheader("AI Career Readiness Report")
            else:
                st.subheader("Career Readiness Report")
                st.caption("Generated from computed data (AI summary unavailable)")

            # Plain st.markdown, not Markdown wrapped in an HTML <div> with
            # unsafe_allow_html: inside an HTML block the report's ## headings
            # and - bullets are not rendered, and raw HTML from scraped job
            # titles would be. The bordered container provides the framing.
            report_body = _strip_per_skill_ratios(recommendation.get("final_report", ""))
            st.markdown(report_body)


show_backend_connection_button()

if not st.session_state.is_logged_in:
    st.warning("Please log in to access profile, skills, and recommendations.")
    show_login_register_page()
else:
    if "reset_success_message" in st.session_state:
        st.success(st.session_state.reset_success_message)
        del st.session_state.reset_success_message

    with st.sidebar:
        page = st.radio(
            "Go to",
            [
                "Onboarding",
                "Recommendation",
            ],
            key="selected_page",
        )

        st.divider()
        reset_confirmed = st.checkbox(
            "I understand this will clear my profile data but keep my account."
        )
        if st.button("Reset Profile Data", disabled=not reset_confirmed):
            reset_profile_data()
        st.sidebar.warning(
            "Reset removes profile data but keeps account"
        )

        st.divider()
        if st.button("Logout"):
            logout_user()

    if page == "Onboarding":
        show_onboarding()
    elif page == "Recommendation":
        show_recommendation()
