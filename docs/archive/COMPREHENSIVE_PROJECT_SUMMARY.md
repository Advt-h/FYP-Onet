# Career Growth System — Comprehensive Project Summary

> **ARCHIVED** — describes a pre-O*NET-migration version of this project (TF-IDF/LogReg era). Superseded by [../](../). Kept for historical reference only.

## 1. Project Name & Purpose

**Project Name:** AI Career Guidance System / Career Growth System

**Purpose:**  
An intelligent, AI-powered platform that provides personalized career recommendations to users based on their skills, experience, and goals. The system analyzes user profiles and resumes to identify skill gaps, predict suitable career roles, and recommend learning resources (courses, projects, certifications) to help users advance their careers.

**Core Value Proposition:**
- **Automated Resume Parsing:** Extracts text and skills from PDF resumes
- **Intelligent Role Recommendation:** Uses ML (Logistic Regression + TF-IDF) to predict suitable career roles
- **Skill Gap Analysis:** Identifies missing competencies for target roles
- **Personalized Learning Paths:** Recommends courses and projects for skill development
- **Multi-Source Skill Tracking:** Combines resume-extracted vs. manually entered skills
- **User Profile Memory:** Stores interaction history and context for better recommendations over time

---

## 2. Full Tech Stack

### Backend
- **Framework:** FastAPI 0.136.1 (Python web framework)
- **Server:** Uvicorn (ASGI server)
- **Database:** SQLAlchemy ORM with SQLite (development) / PostgreSQL (production via psycopg2-binary)
- **Authentication:** JWT tokens (python-jose 3.5.0, bcrypt 4.0.1, passlib 1.7.4)
- **API Security:** OAuth2PasswordRequestForm, bearer token authentication

### Frontend
- **Framework:** Streamlit (Python UI framework for rapid prototyping)
- **Data Visualization:** Altair 6.1.0, PyArrow 24.0.0, PyDeck 0.9.2
- **Styling:** Streamlit native components

### Machine Learning & Data Processing
- **ML Framework:** scikit-learn (Logistic Regression classifier)
- **NLP/Vectorization:** TF-IDF vectorizer from scikit-learn
- **Data Processing:** pandas 3.0.2, numpy 2.4.4
- **Model Serialization:** joblib 1.5.3
- **PDF Processing:** PyMuPDF 1.27.2.3, pdfplumber 0.11.9, pdfminer.six 20251230, pypdfium2 5.7.1
- **Skill Extraction:** Custom text processing with domain-aware normalization

### Data & Utilities
- **Data Formats:** CSV (role-skill datasets, technical skills taxonomy)
- **Configuration:** pydantic 2.13.3, pydantic-settings 2.14.0, python-dotenv 1.2.2
- **HTTP Client:** requests (for external API calls)
- **Utilities:** GitPython 3.1.47, cryptography 47.0.0, tenacity (retry logic)
- **Additional:** Jinja2 3.1.6, Click 8.3.3, Colorama 0.4.6 (CLI & logging support)

### DevOps & Deployment
- **Container:** Procfile and runtime.txt configured for Heroku deployment
- **Package Management:** pip (via requirements.txt)
- **Python Version:** Specified in runtime.txt

---

## 3. Folder Structure & Component Descriptions

```
career-growth-system/
├── backend/                                    # FastAPI backend application
│   ├── app/
│   │   ├── main.py                             # FastAPI app initialization, route registration, lifespan management
│   │   ├── api/                                # API endpoint modules (routers)
│   │   │   ├── auth.py                         # POST /auth/register, /auth/login
│   │   │   ├── profile.py                      # Profile & skills management endpoints
│   │   │   ├── recommend.py                    # GET /recommend/jobs, POST /recommend/custom-role
│   │   │   └── resume.py                       # POST /resume/upload for resume skill extraction
│   │   ├── core/
│   │   │   ├── config.py                       # Pydantic Settings (DATABASE_URL, SECRET_KEY, model paths)
│   │   │   └── security.py                     # JWT creation, password hashing, current user retrieval
│   │   ├── db/
│   │   │   ├── database.py                     # SQLAlchemy session factory, DB connection setup
│   │   │   └── init_db.py                      # Table creation on startup
│   │   ├── ml/
│   │   │   ├── inference.py                    # Role prediction from user skills (TF-IDF + Logistic Regression)
│   │   │   └── train_model.py                  # Model training pipeline
│   │   ├── models/
│   │   │   └── models.py                       # SQLAlchemy ORM models (see Database Schema section)
│   │   ├── schemas/
│   │   │   └── schemas.py                      # Pydantic request/response schemas
│   │   └── services/
│   │       ├── recommender.py                  # Core recommendation logic, skill matching, role categorization
│   │       ├── resume_parser.py                # PDF text extraction (PyMuPDF)
│   │       ├── skill_extractor.py              # Technical skill extraction from text with domain mapping
│   │       └── job_scraper.py                  # Job data scraping (if external job sources used)
│   ├── data/
│   │   ├── artifacts/models/                   # Trained ML models
│   │   │   ├── role_model.pkl                  # Serialized Logistic Regression model
│   │   │   └── vectorizer.pkl                  # Serialized TF-IDF vectorizer
│   │   ├── processed/                          # Cleaned & processed datasets
│   │   │   ├── courses.csv                     # Learning resource recommendations (id, title, duration, level, skills)
│   │   │   ├── projects.csv                    # Project recommendations (id, title, description, skills)
│   │   │   ├── roles_skills.csv                # Raw role-skill mappings
│   │   │   ├── roles_skills_clean.csv          # Cleaned version with domain categorization
│   │   │   ├── roles_skills_train.csv          # ML training dataset (roles + skills)
│   │   │   └── technical_skills.csv            # Taxonomy of recognized technical skills
│   │   └── raw/                                # Source data (not yet populated)
│   ├── docs/
│   │   ├── roadmap.md                          # Phase 2+ planned features & enhancements
│   │   ├── architecture_modules_algorithms_explained.md  # Detailed system architecture & ML pipeline
│   │   ├── datasets_explained.md               # Dataset descriptions, structure, preprocessing steps
│   │   ├── ml_algorithms_explained.md          # ML model details (feature engineering, training approach)
│   │   ├── apis_and_database_explained.md      # API endpoints, database schema, request/response examples
│   │   └── processed_datasets_reference.md     # Reference guide for CSV formats
│   ├── scripts/
│   │   ├── clean_roles_dataset.py              # Data cleaning & normalization utilities
│   │   └── create_role_categories.py           # Role categorization logic
│   ├── tests/                                  # Unit & integration tests (if populated)
│   ├── Procfile                                # Heroku deployment configuration (gunicorn/uvicorn entry)
│   ├── runtime.txt                             # Python version specification
│   └── README.md                               # Backend documentation (currently empty)
├── frontend/
│   └── streamlit_app.py                        # Main Streamlit UI application
├── docs/                                       # Project-level documentation
│   ├── apis_and_database_explained.md
│   ├── architecture_modules_algorithms_explained.md
│   ├── datasets_explained.md
│   ├── ml_algorithms_explained.md
│   └── processed_datasets_reference.md
├── augmented_rows.csv                          # Data augmentation file (purpose: TBD)
├── requirements.txt                            # Python dependencies (all packages pinned to versions)
└── PROJECT_CONTEXT_SUMMARY.md                  # Original project context summary
```

---

## 4. Core Features Already Implemented

### 4.1 Authentication & Authorization
- ✅ User registration endpoint (`POST /auth/register`)
- ✅ User login with JWT token generation (`POST /auth/login`)
- ✅ Bearer token authentication for protected routes
- ✅ Secure password hashing (bcrypt)

### 4.2 User Profile Management
- ✅ Create/update user profile (`POST /profile`)
- ✅ Retrieve user profile (`GET /profile/me`)
- ✅ Store profile data: name, education, experience years, career goals, preferred roles, location
- ✅ User profile memory system for tracking interactions

### 4.3 Resume Processing & Skill Extraction
- ✅ Resume upload endpoint (`POST /resume/upload`)
- ✅ PDF text extraction using PyMuPDF
- ✅ Automatic skill extraction from resume text
- ✅ Skill normalization and domain mapping
- ✅ Storage of extracted skills in database with confidence scores

### 4.4 Skill Management
- ✅ Add manual skills (`POST /profile/skills`)
- ✅ List user skills (`GET /profile/skills`)
- ✅ Track skill source (resume-extracted vs. manually entered)
- ✅ Store confidence levels for each skill
- ✅ Support for JSON storage of multi-value skill data

### 4.5 Machine Learning & Recommendations
- ✅ Trained Logistic Regression model for role classification
- ✅ TF-IDF vectorizer for skill text conversion
- ✅ Role prediction from user skills (`/recommend/jobs`)
- ✅ Custom role recommendation with missing skills analysis
- ✅ Top 3 role recommendations with confidence scores
- ✅ Skill gap identification for target roles
- ✅ Role categorization (Backend, Frontend, Full Stack, Data Analyst, Data Scientist, ML Engineer, DevOps, Cloud, Security, DBA, etc.)

### 4.6 Project Management
- ✅ Add user projects (`POST /profile/projects`)
- ✅ Store project details: title, description, skills used
- ✅ Retrieve user project history

### 4.7 Recommendation History
- ✅ Track recommendation history per user
- ✅ Store: recommended role, match score, missing skills, recommended courses/projects/certifications
- ✅ Enable recommendation trending over time

### 4.8 Database
- ✅ Fully normalized relational schema (SQLAlchemy ORM)
- ✅ User, UserProfile, UserSkill, UserProject, RecommendationHistory, UserProfileMemory tables
- ✅ Cascading deletes for data integrity
- ✅ Support for both SQLite and PostgreSQL
- ✅ Automatic table creation on startup

### 4.9 Streamlit Frontend
- ✅ Login/registration interface
- ✅ Profile setup page
- ✅ Resume upload interface
- ✅ Skills display and management
- ✅ Recommendation results page
- ✅ User session state management
- ✅ Navigation sidebar

### 4.10 API Health Check
- ✅ Health check endpoint (`GET /health`)

---

## 5. APIs, Integrations & External Services

### 5.1 Internal APIs Implemented
| Method | Endpoint | Purpose |
|--------|----------|---------|
| POST | `/auth/register` | User registration |
| POST | `/auth/login` | User login, returns JWT token |
| POST | `/profile` | Create/update user profile |
| GET | `/profile/me` | Get current user profile |
| POST | `/profile/skills` | Add skill to user |
| GET | `/profile/skills` | List all user skills |
| DELETE | `/profile/skills/{skill_id}` | Remove user skill |
| POST | `/profile/projects` | Add user project |
| GET | `/profile/projects` | List user projects |
| POST | `/resume/upload` | Upload & process resume PDF |
| GET | `/recommend/jobs` | Get job role recommendations |
| POST | `/recommend/custom-role` | Get recommendation for specific role |
| GET | `/health` | API health check |

### 5.2 External Integrations (Planned/Partial)
- **Coursera:** Course dataset integration (planned in Phase 2)
- **Udemy:** Dataset integration (optional)
- **GitHub:** Repository data for project recommendations (planned)
- **Job Scraping:** Job board integration (partially implemented)

### 5.3 Third-Party Libraries & Services
- **PyMuPDF (fitz):** PDF parsing
- **scikit-learn:** Machine learning models
- **SQLAlchemy:** ORM for database access
- **FastAPI:** Web framework with automatic OpenAPI documentation at `/docs`

---

## 6. What Appears to be Incomplete or In-Progress

### 6.1 Missing Components
- ❌ **Coursera Integration:** Course dataset not integrated yet
- ❌ **Project Recommendation Engine:** Project dataset exists but recommendation logic incomplete
- ❌ **Certification Tracking:** Field exists in schema but not fully implemented
- ❌ **Frontend Styling:** Basic Streamlit UI without custom CSS/theming
- ❌ **Testing:** `tests/` folder exists but appears empty

### 6.2 Partially Implemented Features
- ⚠️ **Job Scraper:** `job_scraper.py` exists but integration unclear
- ⚠️ **Model Training:** `train_model.py` exists but may not be fully connected to pipeline
- ⚠️ **Frontend Pages:** Streamlit app references multiple pages but navigation state management is basic
- ⚠️ **User Profile Memory:** Database model exists but RAG/retrieval logic not fully implemented

### 6.3 Documentation Gaps
- ❌ Backend README.md is empty
- ⚠️ Inline code documentation sparse in some modules
- ⚠️ API endpoint examples not in main documentation

### 6.4 Possible Bugs/Issues
- ⚠️ `resume_parser.py` uses PyMuPDF but also imports pdfplumber/pdfminer dependencies (redundant?)
- ⚠️ `augmented_rows.csv` in root directory (purpose unclear)
- ⚠️ Model artifacts require manual training and placement in `data/artifacts/models/`

### 6.5 Deployment & Infrastructure
- ⚠️ Heroku deployment configured but not verified
- ⚠️ PostgreSQL connection not tested in production
- ⚠️ Environment variables configuration incomplete (`.env` file not present)

---

## 7. Obvious Next Steps Based on Code Analysis

### Immediate (High Priority)
1. **Complete Testing Suite**
   - Add unit tests for service layer (recommender, skill extraction, resume parsing)
   - Add integration tests for API endpoints
   - Add ML model validation tests

2. **Fill Documentation Gaps**
   - Populate `backend/README.md` with setup instructions
   - Add inline docstrings to all functions
   - Create API endpoint reference guide with curl/Python examples

3. **Resolve Redundancies**
   - Consolidate PDF parsing libraries (choose: PyMuPDF or pdfplumber)
   - Clarify purpose of `augmented_rows.csv`
   - Remove unused imports/modules

4. **Finalize Frontend Pages**
   - Complete all page navigation flows in Streamlit
   - Add error handling and loading states
   - Implement recommendation results visualization

### Phase 2 (Medium Priority)
1. **Integrate Learning Resources**
   - Integrate Coursera course dataset
   - Build skill-to-course mapping engine
   - Add course filtering and ranking logic

2. **Complete Project Recommendation**
   - Build GitHub project dataset or use existing `projects.csv`
   - Implement skill-to-project matching algorithm
   - Add project difficulty levels and prerequisites

3. **Enhanced Skill Taxonomy**
   - Expand `technical_skills.csv` with more skills
   - Add domain-level grouping and hierarchies
   - Implement skill versioning and deprecation

4. **User Experience Improvements**
   - Add Optimal Transport Alignment for better learning paths
   - Implement Career Readiness Score dashboard
   - Add skill gap reduction visualization over time

### Phase 3 (Lower Priority)
1. **RAG Integration**
   - Implement retrieval from UserProfileMemory
   - Add skill trend analysis
   - Integrate market demand awareness

2. **Advanced Analytics**
   - User progress tracking dashboard
   - Recommendation accuracy metrics
   - Skill adoption trends

3. **Production Hardening**
   - Add request validation and rate limiting
   - Implement caching strategies
   - Add comprehensive error logging
   - Set up monitoring and alerting

### Development Best Practices to Implement
1. Add pre-commit hooks (black, flake8, isort)
2. Implement CI/CD pipeline (GitHub Actions, etc.)
3. Add Docker support for consistent development environment
4. Set up database migration tool (Alembic)
5. Add comprehensive logging throughout application
6. Implement API versioning strategy

---

## 8. Database Schema Overview

### Users Table
- `id` (PK), `email` (unique), `hashed_password`, `created_at`

### UserProfile Table
- `id` (PK), `user_id` (FK), `name`, `education`, `experience_years`, `career_goal`, `preferred_roles` (JSON), `preferred_location`, `created_at`, `updated_at`

### UserSkill Table
- `id` (PK), `user_id` (FK), `skill_name`, `source`, `confidence`, `created_at`

### UserProject Table
- `id` (PK), `user_id` (FK), `project_title`, `description`, `skills_used` (JSON), `created_at`

### RecommendationHistory Table
- `id` (PK), `user_id` (FK), `recommended_role`, `match_score`, `missing_skills` (JSON), `recommended_courses` (JSON), `recommended_projects` (JSON), `recommended_certifications` (JSON), `created_at`

### UserProfileMemory Table
- `id` (PK), `user_id` (FK), `memory_type`, `content`, `source`, `metadata_json`, `created_at`

---

## 9. Key Configuration & Environment Variables

(From `core/config.py`)
- `DATABASE_URL`: SQLAlchemy connection string
- `SECRET_KEY`: JWT signing key
- `MODEL_PATH`: Path to trained role classification model
- `VECTORIZER_PATH`: Path to TF-IDF vectorizer
- `ALGORITHM`: JWT encoding algorithm
- `ACCESS_TOKEN_EXPIRE_MINUTES`: Token expiration time

---

## 10. Development Environment Setup

### Prerequisites
- Python 3.8+
- pip (Python package manager)

### Setup Steps
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment variables
# Create a .env file with:
# DATABASE_URL=sqlite:///./test.db
# SECRET_KEY=your-secret-key-here
# MODEL_PATH=data/artifacts/models/role_model.pkl
# VECTORIZER_PATH=data/artifacts/models/vectorizer.pkl

# 3. Initialize database
cd backend && python -c "from app.db.init_db import create_tables; create_tables()"

# 4. Train ML model (if not pre-trained)
python backend/app/ml/train_model.py

# 5. Run backend (from project root)
uvicorn backend.app.main:app --reload

# 6. Run frontend (in new terminal)
streamlit run frontend/streamlit_app.py
```

---

## 11. Summary of Current State

| Aspect | Status | Notes |
|--------|--------|-------|
| Core Architecture | ✅ Complete | FastAPI + SQLAlchemy + Streamlit |
| Authentication | ✅ Complete | JWT-based with password hashing |
| User Management | ✅ Complete | Profile, skills, projects tracking |
| Resume Processing | ✅ Complete | PDF parsing and skill extraction |
| ML Model | ✅ Complete | Logistic Regression + TF-IDF trained |
| Role Recommendations | ✅ Complete | Top 3 recommendations with scores |
| Learning Recommendations | ⚠️ Partial | Courses/projects datasets exist but integration incomplete |
| Frontend | ⚠️ Partial | Basic Streamlit UI, needs refinement |
| Testing | ❌ Missing | No automated tests |
| Deployment | ⚠️ Partial | Heroku config present, not tested |
| Documentation | ⚠️ Partial | Good architecture docs, sparse code docs |

---

## 12. Project Stats

- **Total Python Files:** 30+
- **API Endpoints:** 13+
- **Database Tables:** 6
- **CSV Datasets:** 6
- **Dependencies:** 60+ packages
- **Model Artifacts:** 2 (model + vectorizer)

---

*Generated: 2026-06-12*
*This document provides a comprehensive overview of the Career Growth System codebase for onboarding, handoff, or development planning.*
