import csv
import sys
from pathlib import Path

import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.app.services.job_scraper import scrape_jobs


BACKEND_URL = "http://127.0.0.1:8000"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TECHNICAL_SKILLS_PATH = PROJECT_ROOT / "backend" / "data" / "processed" / "technical_skills.csv"


st.set_page_config(
    page_title="AI Career Guidance System",
    layout="wide",
)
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

if "selected_page" not in st.session_state:
    st.session_state.selected_page = "Profile & Resume Setup"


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
        "extracted_skills",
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
            )
            submitted = st.form_submit_button("Register")

        if submitted:
            success, message = register_user(email, password)
            if success:
                st.success("Registered and logged in successfully")
                st.rerun()
            else:
                st.error(message)


def show_profile_resume_setup():
    st.header("Profile & Resume Setup")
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
        submitted = st.form_submit_button("Save Profile")

    if submitted:
        roles = [
            role.strip()
            for role in preferred_roles_text.split(",")
            if role.strip()
        ]
        profile_data = {
            "name": name,
            "education": education or None,
            "experience_years": experience_years,
            "career_goal": career_goal or None,
            "preferred_roles": roles,
            "preferred_location": preferred_location or None,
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
        elif response is not None:
            st.error(get_error_message(response, "Could not save profile"))

    st.subheader("Upload Resume")
    resume_file = st.file_uploader("Upload PDF resume", type=["pdf"])

    if resume_file is not None:
        if st.button("Upload Resume"):
            files = {
                "file": (
                    resume_file.name,
                    resume_file.getvalue(),
                    "application/pdf",
                )
            }
            response = api_request(
                "POST",
                "/resume/upload",
                files=files,
                headers=get_auth_headers(),
                spinner_text="Uploading resume...",
                timeout=30,
            )

            if response is not None and response.status_code == 200:
                extracted_skills = response.json().get("extracted_skills", [])
                st.success("Resume uploaded successfully.")

                if extracted_skills:
                    st.write("Extracted skills:")
                    st.write(", ".join(item["skill"] for item in extracted_skills))
                else:
                    st.info("No skills were extracted from this resume.")

                st.info(
                    "Extracted skills are saved automatically and can be reviewed "
                    "in the Skill Management page."
                )
            elif response is not None:
                st.error(get_error_message(response, "Could not upload resume"))


def show_skill_management():
    st.header("Skill Management")
    st.divider()

    if not require_login():
        return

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

    return int(score)


def get_recommendation_track(recommendation):
    return recommendation.get("role_category") or recommendation.get("role") or "Not available"


def display_recommendation(recommendation):
    role_category = get_recommendation_track(recommendation)
    match_score = format_match_score(recommendation.get("match_score"))
    specific_roles = recommendation.get("specific_roles", [])[:3]
    missing_skills = recommendation.get("missing_skills", [])
    recommended_courses = recommendation.get("recommended_courses", [])
    recommended_projects = recommendation.get("recommended_projects", [])
    recommended_certifications = recommendation.get("recommended_certifications", [])

    career_readiness_report = recommendation.get("career_readiness_report", "")
    if career_readiness_report:
        with st.container(border=True):
            st.subheader("AI Career Readiness Report")
            st.info(career_readiness_report)
        st.divider()

    with st.container(border=True):
        st.header("Recommended Career Track")
        st.success(role_category)

        st.divider()

        st.subheader("Match Score")
        if match_score is None:
            st.write("Not available")
        else:
            st.progress(match_score / 100)
            st.metric(
                label="Match Score",
                value=f"{match_score}%",
            )

    st.divider()
    with st.container(border=True):
        st.subheader("Top Suggested Roles")
        if specific_roles:
            for role in specific_roles:
                st.write(f"• {role}")
        else:
            st.info("No suggested roles found.")

    st.divider()
    with st.container(border=True):
        st.subheader("Missing Skills")
        if missing_skills:
            skill_pills = []
            for skill in missing_skills:
                pill_html = f'<span style="background-color: #1a1a2e; border: 1px solid #00bcd4; border-radius: 8px; padding: 6px 12px; display: inline-block; margin: 4px 4px 4px 0; color: white; font-size: 14px;">{skill}</span>'
                skill_pills.append(pill_html)
            st.markdown(" ".join(skill_pills), unsafe_allow_html=True)
        else:
            st.info("No missing skills found.")

    st.divider()
    with st.container(border=True):
        st.subheader("Recommended Certifications")
        if recommended_certifications:
            for cert in recommended_certifications:
                st.write(f"• {cert}")
        else:
            st.info("No certifications found.")

    # Live Job Listings
    try:
        jobs = scrape_jobs(role_category)
        if jobs:
            st.divider()
            with st.container(border=True):
                st.subheader("Live Job Listings")
                for job in jobs:
                    job_card_html = f"""
                    <div style="margin-bottom: 16px; padding: 12px; background-color: #0f1419; border-radius: 8px;">
                        <div style="color: white; font-weight: bold; font-size: 16px; margin-bottom: 8px;">{job['title']}</div>
                        <div style="color: #8b949e; font-size: 14px; margin-bottom: 8px;">{job['company']} • {job['location']}</div>
                        <a href="{job['link']}" target="_blank" style="color: #00bcd4; text-decoration: none; font-size: 14px;">View Job →</a>
                    </div>
                    """
                    st.markdown(job_card_html, unsafe_allow_html=True)
    except Exception:
        pass


def user_has_stored_skills():
    response = api_request(
        "GET",
        "/profile/skills",
        headers=get_auth_headers(),
        spinner_text="Checking stored skills...",
    )

    if response is not None and response.status_code == 200:
        return len(response.json()) > 0

    if response is not None:
        st.error(get_error_message(response, "Could not check stored skills"))

    return False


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


def show_recommendation_dashboard():
    st.header("Recommendation Dashboard")
    st.divider()

    if not require_login():
        return

    mode = st.radio(
        "Recommendation mode",
        ["Automatic Recommendation", "User-selected Target Role"],
        horizontal=True,
    )

    recommendation = st.session_state.recommendation_result

    if mode == "Automatic Recommendation":
        if st.button("Generate Recommendation"):
            if not user_has_stored_skills():
                st.warning("Add or upload skills before requesting a recommendation.")
                return

            response = api_request(
                "GET",
                "/recommend/jobs",
                headers=get_auth_headers(),
                spinner_text="Generating recommendation...",
                timeout=120,
            )

            if response is not None and response.status_code == 200:
                recommendations = response.json().get("recommended_roles", [])
                if recommendations:
                    recommendation = recommendations[0]
                    st.session_state.recommendation_result = recommendation
                else:
                    st.session_state.recommendation_result = None
                    st.info("No recommendations found yet.")
            elif response is not None:
                st.error(get_error_message(response, "Could not generate recommendation"))
    else:
        role_categories = load_available_roles()
        if not role_categories:
            st.warning("Could not load the list of available roles.")
            return

        selected_role_category = st.selectbox("Target role category", role_categories)

        if st.button("Generate Recommendation"):
            if not user_has_stored_skills():
                st.warning("Add or upload skills before requesting a recommendation.")
                return

            response = api_request(
                "POST",
                "/recommend/custom-role",
                json={"role_category": selected_role_category},
                headers=get_auth_headers(),
                spinner_text="Generating recommendation...",
                timeout=120,
            )

            if response is not None and response.status_code == 200:
                recommendation = response.json()
                st.session_state.recommendation_result = recommendation
            elif response is not None:
                st.error(get_error_message(response, "Could not generate recommendation"))

    if recommendation:
        recommendation["career_readiness_report"] = ""
        st.divider()
        display_recommendation(recommendation)
        
        st.divider()
        with st.container(border=True):
            st.subheader("AI Career Readiness Report")
            placeholder = st.empty()
            
            with st.spinner("Generating your AI career report..."):
                role = recommendation.get("role_category") or recommendation.get("role")
                response = api_request(
                    "GET",
                    "/recommend/report",
                    headers=get_auth_headers(),
                    params={"role": role},
                    timeout=120,
                    spinner_text="",
                )
                
                if response is not None and response.status_code == 200:
                    career_readiness_report = response.json().get("career_readiness_report", "")
                    with placeholder.container():
                        report_html = f"""
                        <div style="border-left: 4px solid #00bcd4; padding-left: 16px; color: #e0e0e0;">
                            {career_readiness_report}
                        </div>
                        """
                        st.markdown(report_html, unsafe_allow_html=True)
                else:
                    with placeholder.container():
                        st.info("AI report unavailable")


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
                "Profile & Resume Setup",
                "Skill Management",
                "Recommendation Dashboard",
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

    if page == "Profile & Resume Setup":
        show_profile_resume_setup()
    elif page == "Skill Management":
        show_skill_management()
    elif page == "Recommendation Dashboard":
        show_recommendation_dashboard()
