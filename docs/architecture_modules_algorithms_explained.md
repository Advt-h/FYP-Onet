# Architecture Modules, Algorithms, and Logic Explained

## Purpose
This document explains the main modules, algorithms, and logic used in the **Agentic AI-Based Integrated Career Growth System**, based on the system architecture diagram.

The architecture follows a layered flow:

```text
User Input -> Skill Processing -> Dataset and ML Pipeline -> Role Recommendation -> Skill Gap Detection -> Dashboard Output
```

Each layer has a specific responsibility and passes structured information to the next layer.

## 1. User Input Layer

The user input layer is the starting point of the system.

Main module:
- Streamlit UI

Inputs handled:
- User profile details
- Resume upload
- Manual skill entry

The user can provide skills in two ways:
- Uploading a resume
- Manually entering known skills

Profile information may include name, education, experience, career goal, preferred roles, and preferred location.

This layer does not perform ML prediction directly.
Its purpose is to collect user data and send it to the backend.

## 2. Skill Processing Layer

The skill processing layer converts raw user input into clean skill data.

Main modules:
- Resume parser
- Skill extractor
- Skill normalizer
- User skill database

Resume parsing extracts text from uploaded PDF resumes.

Skill extraction identifies technical skills from resume text.
For example:

```text
Resume text: Worked with Python, SQL, and Power BI dashboards.
Extracted skills: python, sql, power bi
```

Skill normalization makes skill names consistent.
For example:

```text
Python, PYTHON, python -> python
```

The user skill database stores both resume-extracted and manually entered skills.

The `source` field helps identify whether a skill came from:
- Resume upload
- Manual entry

The `confidence` field can represent how reliable the extracted skill is.

## 3. Dataset and ML Pipeline Layer

This layer prepares the data and performs role-category prediction.

Main components:
- Cleaned role-skill dataset
- Technical skills taxonomy
- TF-IDF vectorizer
- Logistic Regression classifier

The cleaned role-skill dataset stores career roles and their required skills.

The technical skills taxonomy filters out non-skill words.
This prevents generic words such as `team`, `worked`, or `responsible` from being treated as technical skills.

The TF-IDF vectorizer converts skill text into numerical vectors.
Machine learning models need numbers, so raw text must be transformed before prediction.

TF-IDF gives more importance to useful and distinctive skill terms.
For example:
- `TensorFlow` may be useful for Data & AI.
- `Kubernetes` may be useful for Cloud & DevOps.
- `communication` may be too common to identify one role category.

The Logistic Regression classifier predicts a broad role category.

Example:

```text
Input skills: python, sql, pandas, statistics
Predicted role category: Data & AI
```

Logistic Regression is used because it is fast, interpretable, lightweight, and works well with TF-IDF features.

## 4. Role Recommendation Layer

The role recommendation layer converts the predicted category into practical role suggestions.

Main logic:
- Predict one of 11 broad role categories
- Retrieve top 3 specific roles
- Support custom target role mode

The system predicts a broad role category instead of directly predicting 100+ exact job titles.

This improves stability because many exact job titles share similar skills.

Example:

```text
Data Analyst
BI Analyst
Reporting Analyst
```

These roles may all require SQL, dashboards, Excel, and analytics skills.

After predicting the broad category, the system filters specific roles inside that category.

Example:

```text
Predicted category: Data & AI
Top roles: Data Analyst, Data Scientist, Machine Learning Engineer
```

Custom target role mode allows the user to choose a role category manually.
The system then checks readiness for that selected category.

## 5. Skill Gap Detection Layer

The skill gap detection layer compares user skills with role requirements.

Main logic:

```text
matched_skills = user skills also present in required role skills
missing_skills = required role skills not present in user skills
```

Example:

```text
User skills: Python, SQL, Excel
Role skills: Python, SQL, Excel, Power BI, Statistics
Matched skills: Python, SQL, Excel
Missing skills: Power BI, Statistics
```

This layer is important because recommendations should not only say which role fits the user.
They should also explain what the user must learn next.

The missing skills output becomes input for:
- Match score calculation
- Certification recommendations
- Dashboard display

## 6. Match Score Logic

The match score measures how closely the user's skills match a role.

A simple formula is:

```text
match_score = matched_skills_count / required_skills_count
```

Example:

```text
Matched skills: 3
Required skills: 5
Match score: 3 / 5 = 0.60
```

This means the user has a 60% match for the role.

The match score helps rank recommendations and makes the output easier to understand.

## 7. Certification Recommendation Logic

Certification recommendations are generated from role categories, specific roles, and missing skills.

Main logic:

```text
predicted role category -> missing skills -> mapped certifications
```

Example:

```text
Role category: Cloud & DevOps
Missing skills: AWS, Docker, Kubernetes
Certifications: AWS Cloud Practitioner, Kubernetes learning path
```

The current approach is rule-based mapping.
It does not require training a separate ML model.

This module turns skill gaps into practical next steps for the user.

## 8. Recommendation Dashboard Output

The final output layer displays recommendation results to the user.

Dashboard output includes:
- Career track
- Suggested roles
- Missing skills
- Match score
- Certifications

The dashboard summarizes the ML and recommendation results in a readable way.

Example output:

```text
Career Track: Data & AI
Suggested Roles: Data Analyst, Data Scientist, ML Engineer
Missing Skills: Power BI, Statistics, TensorFlow
Match Score: 72%
Certifications: Data Analytics Certificate, ML Foundations Course
```

This makes the system useful for career planning rather than only prediction.

## 9. End-to-End Logic

The complete system logic is:

```text
1. User enters profile, resume, or manual skills.
2. Resume text is parsed if a resume is uploaded.
3. Skills are extracted and normalized.
4. Skills are stored in the user skill database.
5. Skills are converted into TF-IDF vectors.
6. Logistic Regression predicts a broad role category.
7. The system retrieves top specific roles inside that category.
8. User skills are compared with role-required skills.
9. Missing skills and match score are calculated.
10. Certifications are mapped from role and missing skills.
11. Dashboard displays final recommendations.
```

## 10. Algorithms and Techniques Used

Current implemented techniques:
- Text cleaning and preprocessing
- Skill normalization
- Technical skill taxonomy filtering
- TF-IDF vectorization
- Logistic Regression classification
- Category-based role retrieval
- Set-based skill comparison
- Rule-based certification mapping
- Match score calculation

These techniques were selected because they are understandable, lightweight, and suitable for an academic prototype.

## 11. Why This Architecture Is Useful

The architecture separates the system into clear layers.

Benefits:
- User input is separate from ML logic.
- Skill extraction is separate from recommendation.
- ML prediction is separate from skill-gap detection.
- Certification mapping can be updated independently.
- The dashboard only displays processed results.

This makes the system easier to debug, explain, and extend.

## 12. Future Extension Possibilities

The same architecture can support future improvements.

Possible upgrades:
- Sentence-BERT for semantic skill similarity
- XGBoost or LightGBM for better ranking
- RAG for market-aware recommendations
- Vector database for memory and retrieval
- Optimal Transport for readiness scoring
- Agentic AI supervisor for orchestrating modules

In a future agentic version, an AI supervisor could decide when to call the resume parser, ML model, RAG retriever, skill-gap detector, and certification recommender.

The current architecture is therefore a baseline that can grow into a more intelligent agentic career guidance system.
