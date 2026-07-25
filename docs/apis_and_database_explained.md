# APIs and Database Explained
## Purpose
This document explains the backend APIs, authentication flow, and database structure used in the **Agentic AI-Based Integrated Career Growth System**.
Backend stack: FastAPI, SQLite, JWT authentication, and SQLAlchemy ORM.
## 1. Backend Architecture Overview
The project follows a frontend-backend architecture.
The Streamlit frontend handles user screens, forms, and result display.
The FastAPI backend handles authentication, database operations, resume processing, ML prediction, and recommendation responses.
SQLite stores user accounts, profiles, skills, recommendation history, and memory records.
SQLAlchemy ORM maps Python model classes to database tables.
General flow:
```text
Streamlit frontend -> FastAPI route -> JWT validation -> SQLite query -> ML/recommender service -> JSON response
```
The ML prediction pipeline receives user skills, predicts a role category when needed, performs skill-gap detection, and returns recommended roles, missing skills, match scores, and certifications.
Recommendation output workflow:
```text
manual/resume skills -> database storage -> recommender service -> role prediction -> skill-gap detection -> response
```
## 2. Authentication System (JWT)
The backend uses JWT, or JSON Web Token, authentication.
A JWT is a signed token that proves the user has logged in.
The user logs in once and receives an access token.
Protected routes require the token in this format:
```text
Authorization: Bearer <access_token>
```
Register endpoint:
```text
POST /auth/register
```
This endpoint creates a new user account, checks duplicate emails, hashes the password, and stores the user in the `users` table.
Login endpoint:
```text
POST /auth/login
```
This endpoint uses OAuth2 password form data, verifies the email and password, and returns:
```text
access_token
token_type: bearer
```
Token generation stores the user id in the token `sub` field and adds an expiry time.
The token is signed using the configured secret key and algorithm.
Token validation is handled by `get_current_user`.
It decodes the token, checks validity, reads `sub`, loads the user from the database, and rejects invalid requests with `401 Unauthorized`.
Protected routes include profile, resume, skill, and recommendation endpoints.
Authentication workflow:
```text
register -> hashed password stored -> login -> JWT returned -> frontend sends bearer token -> backend validates token -> route runs
```
## 3. User Table
Table name:
```text
users
```
The `User` table stores account-level information and links to profile, skills, projects, history, and memories.
Fields:
- `id`: primary key and user identifier.
- `email`: unique email used for login.
- `hashed_password`: bcrypt-hashed password.
- `created_at`: account creation timestamp.
Password hashing uses Passlib with bcrypt.
The raw password is hashed during registration.
During login, the submitted password is checked against the stored hash.
The plain password is never stored.
## 4. UserProfile Table
Table name:
```text
user_profiles
```
The `UserProfile` table stores career profile information.
Each user has at most one profile because `user_id` is unique.
Fields:
- `name`: user display name.
- `education`: education background.
- `experience_years`: work experience as a number.
- `career_goal`: career objective.
- `preferred_roles`: JSON list of preferred roles.
- `preferred_location`: preferred work location.
Purpose:
The profile gives context beyond skills.
It helps future recommendations consider education, experience, goals, role preferences, and location.
## 5. UserSkill Table
Table name:
```text
user_skills
```
The `UserSkill` table stores skills linked to a user.
Fields:
- `skill_name`: skill name, such as `python` or `sql`.
- `source`: where the skill came from, such as `manual` or `resume`.
- `confidence`: optional confidence value.
- `user_id`: foreign key linking the skill to the user.
Manual skills are entered directly by the user and are usually high-confidence.
Resume skills are extracted automatically from uploaded resume text.
In the current resume upload flow, extracted skills are stored with:
```text
source: resume
confidence: 1.0
```
Source tracking helps explain why a skill appears in the user profile.
## 6. RecommendationHistory Table
Table name:
```text
recommendation_history
```
This table stores past recommendation results.
Fields:
- `recommended_role`: recommended role or role-category label.
- `match_score`: numeric role fit score.
- `missing_skills`: JSON list of missing skills.
- `recommended_certifications`: JSON list of certifications.
- `recommended_courses`: JSON list of courses, when available.
- `recommended_projects`: JSON list of projects, when available.
- `created_at`: recommendation timestamp.
Recommendation tracking exists to show user history, support progress tracking, analyze model behavior, and improve future personalization.
Example: if a user repeatedly receives Data & AI recommendations, the system can remember that pattern.
## 7. UserProfileMemory Table
Table name:
```text
user_profile_memories
```
This table stores memory-like records for future context-aware recommendations and RAG integration.
Fields:
- `memory_type`: event type, such as `profile_update`, `skill`, `project`, or `resume_upload`.
- `content`: short text summary.
- `source`: origin, such as `user` or `resume`.
- `metadata_json`: structured metadata.
- `created_at`: memory timestamp.
Future RAG systems can retrieve these memories as user-specific context before generating advice.
Example:
```text
Memory: User added Python and SQL skills.
Future use: personalize Data Analyst recommendations.
```
## 8. Resume Upload Endpoint
Endpoint:
```text
POST /resume/upload
```
This protected endpoint accepts a PDF resume.
Workflow:
```text
PDF upload -> text extraction -> skill extraction -> store skills -> store memory -> return extracted skills
```
If the file is not a PDF, the backend returns a bad request error.
Extracted skills are stored in `user_skills` with `source: resume`.
A `resume_upload` memory is stored in `user_profile_memories`.
Example response:
```text
extracted_skills: [python, sql, machine learning]
```
## 9. Skill Management Endpoints
Skill endpoints allow the authenticated user to add and view skills.
Get skills:
```text
GET /profile/skills
```
Returns all skills for the current user, sorted newest first.
Add skills:
```text
POST /profile/skills
```
Adds one or multiple skills with `skill_name`, `source`, and `confidence`.
It also stores skill memories for future context.
Example request:
```text
skill_name: Python
source: manual
confidence: 1.0
```
## 10. Recommendation Endpoints
Recommendation endpoints generate career recommendations from stored user data.
Automatic mode:
```text
GET /recommend/jobs
```
This uses stored user skills and lets the backend decide suitable roles.
It returns recommended roles, match scores, missing skills, and related suggestions.
Custom mode:
```text
POST /recommend/custom-role
```
This accepts a user-selected `role_category`.
It checks how ready the user is for that selected category.
Difference:
```text
Automatic: What roles fit this user?
Custom: How ready is this user for this selected category?
```
Automatic mode is useful for exploration.
Custom mode is useful when the user already has a target.
## 11. Profile Reset Endpoint
Endpoint:
```text
DELETE /profile/reset
```
This protected endpoint resets profile-related data for the authenticated user.
Deleted data:
- `UserProfile`
- `UserSkill`
- `RecommendationHistory`
- `UserProfileMemory`
Preserved data:
- `User` account
- Login credentials
- User id
- `UserProject` records
This means the reset clears profile, skills, history, and memories, but keeps the account and projects.
## 12. Health Endpoint
Endpoint:
```text
GET /health
```
This public endpoint checks whether the backend is running.
Current response:
```text
status: ok
```
Purpose: deployment checks, monitoring, quick backend testing, and server startup verification.
It confirms API availability, not the full ML pipeline.
## 13. API Workflow Pipeline
Full workflow: Streamlit sends a request, protected routes include the JWT token, FastAPI validates authentication, loads the current user from SQLite, retrieves profile or skill data through SQLAlchemy, prepares ML input, predicts a role category when needed, detects skill gaps, generates scores and certifications, stores history or memories, and returns JSON to Streamlit.
Example:
```text
GET /recommend/jobs -> validate JWT -> load user -> fetch skills -> call recommender -> save history -> return JSON
```
## 14. Why FastAPI Was Chosen
FastAPI is modern, lightweight, and suitable for Python ML-backed APIs.
It supports routing, dependency injection, Pydantic validation, OpenAPI documentation, and service functions for ML inference, resume parsing, and recommendation logic.
## 15. Why SQLite Was Chosen
SQLite is simple, file-based, and does not require a separate database server.
It is easy to set up, integrates smoothly with SQLAlchemy, and stores users, profiles, skills, histories, and memories without extra infrastructure.
SQLite is not ideal for high-concurrency production workloads, but it is appropriate for the current project stage.
## 16. Future Backend Upgrades
Future versions can improve scalability, retrieval, and orchestration.
PostgreSQL can replace SQLite for production, stronger concurrency, advanced indexing, and larger multi-user workloads.
Redis can cache repeated recommendation results and reduce repeated ML inference, for example by using `user_id + skill_hash`.
A vector database can support RAG by storing embeddings for user memories, skills, courses, job documents, and certifications.
Possible vector tools include FAISS, Chroma, Pinecone, or PostgreSQL vector extensions.
An agentic orchestration layer can coordinate resume parsing, skill extraction, ML classification, RAG retrieval, course recommendation, certification mapping, and report generation.
The FastAPI backend can become the tool layer for this agent.
## Summary
The backend uses FastAPI for APIs, SQLite for storage, JWT for authentication, and SQLAlchemy for database access.
The user, profile, skill, history, and memory tables support personalized career recommendations.
Resume, skill, recommendation, reset, and health endpoints form the main workflow.
Future upgrades can add PostgreSQL, Redis, vector search, and agentic orchestration.
