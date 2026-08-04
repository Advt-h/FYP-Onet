# Career Growth System - Project Context Summary

> **ARCHIVED** — describes a pre-O*NET-migration version of this project (TF-IDF/LogReg era). Superseded by [../](../). Kept for historical reference only.

## 1. Project Name & Purpose

**Project Name:** AI Career Guidance System / Career Growth System

**Purpose:**  
An intelligent, AI-powered platform that provides personalized career recommendations to users based on their skills, experience, and goals. The system analyzes user profiles and resumes to identify skill gaps, predict suitable career roles, and recommend learning resources (courses, projects, certifications) to help users advance their careers.

**Core Value Proposition:**
- Automated resume parsing and skill extraction
- Intelligent role recommendation using machine learning
- Skill gap analysis and identification of missing competencies
- Personalized learning path recommendations
- Multi-source skill tracking (resume-extracted vs. manually entered)

---

## 2. Full Tech Stack

### Backend
- **Framework:** FastAPI (Python web framework)
- **Server:** Uvicorn (ASGI server)
- **Database:** SQLAlchemy ORM with SQLite (default) / PostgreSQL (production via psycopg2)
- **Authentication:** JWT tokens (python-jose, bcrypt, passlib)
- **API Security:** OAuth2PasswordRequestForm, bearer token authentication

### Frontend
- **Framework:** Streamlit (Python UI framework for rapid prototyping)
- **Styling & UI Components:** Streamlit native components

### Machine Learning & Data Processing
- **ML Framework:** scikit-learn (Logistic Regression classifier)
- **NLP/Vectorization:** TF-IDF vectorizer from scikit-learn
- **Data Processing:** pandas, numpy
- **Model Serialization:** joblib
- **PDF Processing:** PyMuPDF (fitz), pdfplumber, pdfminer.six, pypdfium2
- **Skill Extraction:** Custom text processing (no external NLP library visible)

### Data & Utilities
- **Data Formats:** CSV (for role-skill datasets, technical skills taxonomy)
- **Configuration:** pydantic, pydantic-settings, python-dotenv
- **HTTP Client:** requests
- **Utilities:** GitPython, cryptography, tenacity

### DevOps & Deployment
- **Container:** Procfile and runtime.txt suggest Heroku deployment readiness
- **Package Management:** pip (via requirements.txt)

---

## 3. Folder Structure & Component Descriptions

```
career-growth-system/
├── backend/                          # FastAPI backend application
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                   # FastAPI app initialization, route registration
│   │   ├── api/                      # API endpoint modules (routers)
│   │   │   ├── auth.py               # POST /auth/register, /auth/login
│   │   │   ├── profile.py            # Profile & skills management endpoints
│   │   │   ├── recommend.py          # Recommendation endpoints (/recommend/jobs, /recommend/custom-role)
│   │   │   └── resume.py             # Resume upload & skill extraction (/resume/upload)
│   │   ├── core/
│   │   │   ├── config.py             # Pydantic Settings (DATABASE_URL, SECRET_KEY, model paths)
│   │   │   └── security.py           # JWT creation, password hashing, current user retrieval
│   │   ├── db/
│   │   │   ├── database.py           # SQLAlchemy session factory & DB connection
│   │   │   └── init_db.py            # Table creation on startup
│   │   ├── ml/
│   │   │   ├── inference.py          # Role prediction from user skills (TF-IDF + Logistic Regression)
│   │   │   └── train_model.py        # Model training pipeline (not fully analyzed)
│   │   ├── models/
│   │   │   └── models.py             # SQLAlchemy ORM models (User, UserProfile, UserSkill, UserProject, RecommendationHistory, UserProfileMemory)
│   │   ├── schemas/
│   │   │   └── schemas.py            # Pydantic request/response schemas
│   │   └── services/
│   │       ├── recommender.py        # Core recommendation logic & skill matching
│   │       ├── resume_parser.py      # PDF text extraction (PyMuPDF)
│   │       └── skill_extractor.py    # Technical skill extraction from text
│   ├── data/
│   │   ├── artifacts/models/         # Trained ML models (role_model.pkl, vectorizer.pkl)
│   │   ├── processed/                # Cleaned & processed datasets
│   │   │   ├── courses.csv           # Learning resource recommendations
│   │   │   ├── projects.csv          # Project recommendations
│   │   │   ├── roles_skills.csv      # Raw role-skill mappings
│   │   │   ├── roles_skills_clean.csv # Cleaned version
│   │   │   ├── roles_skills_train.csv # ML training dataset
│   │   │   └── technical_skills.csv  # Taxonomy of recognized technical skills
│   │   └── raw/                      # Source data (not yet populated)
│   ├── docs/
│   │   ├── roadmap.md                # Project development roadmap
│   │   ├── architecture_modules_algorithms_explained.md  # System architecture & ML pipeline
│   │   ├── datasets_explained.md     # Dataset descriptions & preprocessing
│   │   ├── ml_algorithms_explained.md # ML model details
│   │   ├── apis_and_database_explained.md # API & database schema docs
│   │   └── processed_datasets_reference.md
│   ├── scripts/
│   │   ├── clean_roles_dataset.py    # Data cleaning utilities
│   │   └── create_role_categories.py # Role categorization script
│   ├── tests/                        # Test directory (currently empty)
│   ├── Procfile                      # Heroku deployment configuration
│   ├── runtime.txt                   # Python version specification
│   └── README.md                     # Empty (needs documentation)
├── frontend/
│   └── streamlit_app.py              # Streamlit UI (authentication, profile setup, recommendations)
├── docs/                             # Project-level documentation
│   ├── apis_and_database_explained.md
│   ├── architecture_modules_algorithms_explained.md
│   ├── datasets_explained.md
│   ├── ml_algorithms_explained.md
│   └── processed_datasets_reference.md
└── requirements.txt                  # Python dependencies
```

---

## 4. Core Features Already Implemented

### ✅ Authentication & User Management
- **User Registration** - Email/password-based account creation with bcrypt hashing
- **User Login** - JWT token generation and session management
- **User Profile Management** - Store and update user profile (name, education, experience, career goals, location)
- **Skill Management** - Add/remove individual skills with source tracking (resume vs. manual)
- **Project Tracking** - Store user projects with skills used

### ✅ Resume Processing
- **Resume Upload** - PDF file upload endpoint with validation
- **Text Extraction** - Automated text extraction from PDF using PyMuPDF
- **Skill Extraction** - Automatic identification of technical skills from resume text
- **Skill Source Tracking** - Distinguish between resume-extracted and manually-entered skills with confidence scores

### ✅ Machine Learning Pipeline
- **Skill-to-Role Prediction** - TF-IDF vectorization + Logistic Regression classification
- **Role Categorization** - 11 broad role categories (Backend, Frontend, Full Stack, Data Analyst, Data Scientist, ML Engineer, DevOps, Cloud, Security, Database Admin, Software Engineer)
- **Role-Specific Skill Mapping** - Match user skills against role requirements
- **Skill Normalization** - Consistent skill name normalization (lowercase, parenthesis removal, filtering generic words)
- **Confidence Scoring** - ML model returns confidence scores for predictions

### ✅ Recommendation Engine
- **Automatic Recommendations** - Suggest top 3 roles based on user skills and ML predictions
- **Custom Role Recommendations** - Allow users to manually select a target role category and get recommendations for that specific role
- **Skill Gap Analysis** - Identify missing skills for each recommended role
- **Matched Skills Display** - Show which user skills match each role requirement

### ✅ Recommendation History
- **Track Recommendations** - Store all recommendations with match scores, missing skills, and learning resources
- **Historical Records** - Query recommendation history per user
- **Memory Storage** - Store AI-generated memories of user profile updates and resume uploads

### ✅ User Interface (Streamlit)
- **Authentication Pages** - Login/registration flows with session state management
- **Profile Setup** - User profile form (name, education, experience, goals, preferences)
- **Resume Upload** - Interactive resume upload with skill extraction display
- **Manual Skill Entry** - Form to add skills with recognized skill validation
- **Recommendation Display** - Show recommended roles with match scores and missing skills
- **Navigation** - Multi-page Streamlit app with sidebar navigation
- **Error Handling** - User-friendly error messages and backend connectivity checks

### ✅ API Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/health` | GET | Backend health check |
| `/auth/register` | POST | User registration |
| `/auth/login` | POST | User login (returns JWT) |
| `/profile` | POST | Create/update user profile |
| `/profile/me` | GET | Retrieve current user profile |
| `/profile/skills` | POST | Add skills to user profile |
| `/profile/projects` | POST | Add projects to user profile |
| `/resume/upload` | POST | Upload resume & extract skills |
| `/recommend/jobs` | GET | Get AI-recommended roles |
| `/recommend/custom-role` | POST | Get recommendations for a specific target role |

---

## 5. APIs, Integrations & External Services

### Backend APIs
- **FastAPI REST API** - Primary interface for all backend operations
- **OAuth2 Security** - Bearer token authentication on protected endpoints
- **CORS** - Not explicitly configured (may need setup for production)

### External Services/Integrations
- **No external API integrations currently visible** (e.g., no LinkedIn, GitHub, course platform APIs)
- **Local ML models** - Trained models stored as serialized pickle files

### Database
- **SQLite** (development default) or **PostgreSQL** (production-ready via psycopg2)
- **ORM:** SQLAlchemy with 6 main tables:
  - `users` - User accounts
  - `user_profiles` - User profile details
  - `user_skills` - Skill inventory
  - `user_projects` - Project portfolio
  - `recommendation_history` - Recommendation records
  - `user_profile_memory` - AI memory of user interactions

---

## 6. What Appears Incomplete or In-Progress

### 🟡 ML Model Files
- **Status:** Model artifacts referenced but not committed to repo
  - `data/artifacts/models/role_model.pkl` - Main classifier
  - `data/artifacts/models/vectorizer.pkl` - TF-IDF vectorizer
- **Impact:** Inference endpoint will return error if models are missing
- **Next Step:** Either train models or provide pre-trained artifacts

### 🟡 Training Pipeline
- **Status:** `backend/app/ml/train_model.py` exists but not fully analyzed
- **Likely:** Needs to load `roles_skills_train.csv` and train/save models

### 🟡 Recommendation Content
- **Status:** CSV files referenced but data completeness unclear
  - `courses.csv` - Course recommendations (referenced but not used in endpoints yet)
  - `projects.csv` - Project recommendations (referenced but not used in endpoints yet)
  - `certifications` - Mentioned in schema but data source unclear
- **Missing:** API endpoints to return these recommendations (only skill gaps returned currently)

### 🟡 Test Coverage
- **Status:** `backend/tests/` directory exists but is empty
- **Missing:** Unit tests, integration tests, API tests

### 🟡 Frontend Features
- **Status:** Streamlit app has basic authentication and profile setup
- **Incomplete:**
  - Recommendation results display (structure exists, not fully wired)
  - Project portfolio visualization
  - Skills vs. role requirements comparison charts
  - Learning path visualization

### 🟡 Documentation
- **Status:** Comprehensive docs exist for architecture and datasets
- **Incomplete:**
  - `backend/README.md` is empty
  - No deployment/setup instructions
  - No API documentation (Swagger/OpenAPI not explicitly configured)
  - No development environment setup guide

### 🟡 DevOps & Deployment
- **Status:** Procfile and runtime.txt present (Heroku-ready)
- **Missing:**
  - `.env.example` - Environment variable template
  - Docker configuration (Dockerfile, docker-compose.yml)
  - CI/CD pipeline configuration
  - Deployment instructions

### 🟡 Advanced Recommendation Features
- **Not Yet Implemented:**
  - Learning resource rankings or sorting
  - Skill progression tracking
  - Career path visualization
  - Skill difficulty/timeline estimation
  - Market trend data integration (mentioned as future in docs)
  - Retrieval-Augmented Generation (RAG) for personalized recommendations
  - Optimal Transport readiness scoring (mentioned as future)

---

## 7. Obvious Next Steps

### High Priority (Foundation)
1. **Train and Export ML Models**
   - Run `backend/app/ml/train_model.py` to generate `role_model.pkl` and `vectorizer.pkl`
   - Verify `data/artifacts/models/` directory structure

2. **Complete Recommendation Data**
   - Populate or verify `courses.csv`, `projects.csv` data completeness
   - Create endpoints to return courses/projects recommendations (not just skill gaps)
   - Consider adding difficulty levels and estimated time to completion

3. **Environment & Setup Documentation**
   - Write `backend/README.md` with:
     - Setup instructions (Python version, venv creation, dependencies)
     - Environment variables required (`.env.example`)
     - How to train models
     - How to run tests
   - Add root-level `README.md` with project overview and quick start

4. **Fix Swagger/API Docs**
   - FastAPI auto-generates `/docs` endpoint; verify it's accessible
   - Add detailed docstrings to API endpoints for better API documentation

### Medium Priority (Quality & Completeness)
5. **Implement Test Suite**
   - Write unit tests for services (recommender, resume_parser, skill_extractor)
   - Write API integration tests
   - Add fixtures for test data

6. **Complete Frontend UI**
   - Implement recommendation results display with skills visualization
   - Add project portfolio section
   - Create role vs. skills comparison view
   - Add learning resource recommendation display

7. **Error Handling & Validation**
   - Add more comprehensive error handling in services
   - Validate all user inputs
   - Add logging throughout the application

8. **Database Migrations**
   - Consider using Alembic for database schema versioning
   - Create migration scripts for future schema changes

### Lower Priority (Advanced Features)
9. **Deployment Preparation**
   - Create Dockerfile and docker-compose.yml
   - Set up CI/CD pipeline (GitHub Actions or similar)
   - Configure CORS for production
   - Add rate limiting and security headers

10. **Advanced Recommendations**
    - Integrate with external course/certification APIs (Coursera, Udemy, etc.)
    - Add skill similarity matching (semantic embeddings)
    - Implement RAG for personalized learning path generation
    - Add career progression timeline visualization

11. **Analytics & Insights**
    - Track skill gap trends over time
    - Measure recommendation-to-career-change success rates
    - Add user analytics dashboard

---

## Key Technical Insights

### Architecture Strengths
- **Clean Separation of Concerns** - API routers, services, models, schemas clearly separated
- **Database Abstraction** - SQLAlchemy ORM provides flexibility (SQLite → PostgreSQL migration ready)
- **Modular ML Pipeline** - Easy to retrain and swap ML models
- **User-Centric Design** - Tracks skill sources and maintains user memory for personalization

### Potential Improvements
- **Logging** - No structured logging visible; add logging for debugging/monitoring
- **Configuration Management** - Consider environment-specific configs (dev, staging, prod)
- **Caching** - Add Redis for session/model caching to improve performance
- **API Versioning** - Consider API versioning for future backward compatibility
- **Type Hints** - Codebase uses type hints well; maintain this standard

### Performance Considerations
- **Model Loading** - `@lru_cache` in inference.py prevents repeated model loading (good)
- **Database Queries** - Consider adding pagination for large skill/project lists
- **Vectorization** - TF-IDF vectorization is fast but could be pre-computed for large skill sets

---

## Summary

The Career Growth System is a **well-architected prototype** with a solid foundation for an AI-powered career recommendation platform. The core ML pipeline and backend infrastructure are in place, with a functional frontend UI for user interaction. 

**Current State:** MVP-ready with user authentication, resume processing, and basic role recommendations working.

**Blockers:** Missing trained ML models and incomplete recommendation data/endpoints.

**Priority:** Get the ML pipeline running, complete the recommendation feature set, and document the project thoroughly. Then focus on frontend polish and test coverage.

