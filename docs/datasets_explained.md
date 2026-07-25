# Datasets Explained
## Project Context
This document explains the datasets used in the **Agentic AI-Based Integrated Career Growth System**.
The datasets connect user skills with career roles, missing skills, match scores, and learning recommendations.
Current implemented datasets: `roles_skills.csv`, `roles_skills_clean.csv`, `roles_skills_train.csv`, `technical_skills.csv`, certification mapping data, resume-extracted skills, and database-stored user skills.
Future datasets: course recommendations, project recommendations, market-trend data for RAG, semantic skill similarity data, and Optimal Transport readiness scoring data.
## 1. Dataset Pipeline Overview
The dataset pipeline converts raw role-skill data into clean, categorized data for ML prediction and recommendation.
Flow:
```text
raw dataset -> cleaned dataset -> categorized dataset -> ML training dataset -> prediction usage
```
In this project:
```text
roles_skills.csv -> roles_skills_clean.csv -> roles_skills_train.csv -> TF-IDF + Logistic Regression -> recommendations
```
The raw dataset stores job roles and related skills.
The cleaned dataset removes noise, duplicates, and inconsistent formatting.
The categorized dataset maps many job titles into broad role categories.
The training dataset teaches the classifier to predict `role_category`.
During prediction, user skills are compared with role skills to find missing skills and recommendations.
Example:
```text
User skills: Python, SQL, Pandas
Predicted category: Data & AI
Suggested roles: Data Analyst, Data Scientist, ML Engineer
Missing skills: Power BI, Statistics, TensorFlow
```
## 2. `roles_skills.csv`
`roles_skills.csv` is the raw or base role-skill dataset.
It provides the initial mapping between job roles and required skills.
Source:
- It acts as the project's starting role-skill knowledge source.
- It may be manually curated, compiled from public references, or prepared for this project.
- A specific external source should not be assumed unless documented elsewhere.
Expected structure:
```text
role, skills
Data Analyst, SQL; Excel; Python; Power BI
Backend Developer, Java; Spring Boot; SQL; REST APIs
```
Common columns: `role`, `skills`, and optional `category`.
Limitations include duplicate roles, inconsistent role names, missing values, mixed skill formats, non-technical words, and too many fine-grained labels.
Example issue:
```text
ML Engineer
Machine Learning Engineer
AI/ML Engineer
```
These may be related roles but can confuse a classifier if used without preprocessing.
## 3. `roles_skills_clean.csv`
`roles_skills_clean.csv` is the cleaned version of `roles_skills.csv`.
Its purpose is to make role and skill text consistent before training or matching.
Cleaning steps include removing duplicates and empty rows, standardizing capitalization, trimming spaces, normalizing separators, cleaning punctuation, standardizing similar role names, and removing irrelevant tokens.
Example:
```text
" Python , SQL ,  Machine Learning " -> python, sql, machine learning
```
Noise removal removes blank fields, repeated skills, formatting artifacts, generic words, and duplicate rows.
Normalization ensures that `Python`, `python`, and `PYTHON` are treated as the same skill.
This improves both model training and skill-gap detection.
## 4. `roles_skills_train.csv`
`roles_skills_train.csv` is the training-ready dataset used by the ML classifier.
It is created after cleaning and role-category mapping.
The raw dataset may contain 100+ specific job titles.
Predicting exact job titles is difficult because many roles share similar skills.
The project maps those titles into 11 broad `role_category` values.
Example broad categories include Data & AI, Software Development, Cloud & DevOps, Cybersecurity, Business & Analytics, Design & Creative, Product & Management, Network & Infrastructure, Quality Assurance, Database & Data Engineering, and Other Technology Roles.
The exact category names should follow the implemented project mapping.
Categorization improves accuracy because similar roles are grouped, each category has more examples, label noise is reduced, broad skill patterns are learned, and the task becomes less fragmented.
Example mappings:
```text
Data Analyst -> Data & AI
Machine Learning Engineer -> Data & AI
Backend Developer -> Software Development
Frontend Developer -> Software Development
DevOps Engineer -> Cloud & DevOps
Security Analyst -> Cybersecurity
Business Analyst -> Business & Analytics
```
Training example:
```text
skills_text: python sql pandas statistics
role_category: Data & AI
```
The `skills_text` is converted into TF-IDF vectors, and `role_category` is learned by Logistic Regression.
## 5. `technical_skills.csv`
`technical_skills.csv` is a skill taxonomy dataset.
It contains recognized technical skills used for filtering and comparison.
Purpose: separate real skills from ordinary resume words, improve extraction quality, improve missing-skills output, and standardize comparison.
Example valid skills:
```text
python, sql, react, docker, aws, tensorflow
```
Example non-skill words:
```text
worked, team, responsible, project, developed
```
Filtering is necessary because resumes and job descriptions contain many words that are not skills.
Without filtering, the system might recommend irrelevant missing skills such as `team` or `responsible`.
Example:
```text
Required text: Python, SQL, teamwork, dashboard responsibility
Filtered skills: python, sql
```
This keeps recommendations practical and easier to understand.
## 6. Certification Mapping Dataset
The certification mapping dataset connects role categories or specific roles with relevant certifications.
It may be stored as a CSV file, dictionary, configuration file, or database table.
In the current project, it is a rule-based recommendation layer rather than a trained ML model.
Basic flow:
```text
predicted role_category -> selected role -> missing skills -> certification recommendations
```
Example:
```text
role_category: Cloud & DevOps
missing_skills: AWS, Docker, Kubernetes
recommendations: AWS Cloud Practitioner, Kubernetes learning path
```
This dataset turns model output into career guidance.
## 7. Resume-Extracted Skills Dataset
The resume-extracted skills dataset is dynamic.
It is generated when a user uploads a resume and the system extracts skills from it.
It may not exist as a fixed CSV file.
Process:
```text
resume text -> extracted skills -> TF-IDF vector -> role_category prediction -> recommendations
```
Example resume text:
```text
Worked on Python automation and SQL reporting dashboards.
```
Extracted skills:
```text
python, sql
```
These extracted skills enter the same prediction pipeline as manual skills.
## 8. Database-Stored User Skill Dataset
The database-stored user skill dataset contains skills linked to each user profile.
It supports personalization and user history.
It can include manual skills and resume-extracted skills.
Manual skills are entered directly by the user and are usually high-confidence.
Resume skills are extracted automatically from resume text and depend on extraction quality.
Typical fields:
```text
skill_name, source, confidence, user_id
```
Example:
```text
manual skill: Python
resume-extracted skill: SQL
combined profile: Python, SQL
```
Source tracking records whether a skill came from manual entry, resume extraction, imported profile, or admin correction.
Confidence values can help future systems weigh uncertain extracted skills.
## 9. Dataset Preprocessing Importance
Preprocessing matters because ML models learn from the data they receive.
Noisy data can produce unstable predictions and irrelevant recommendations.
Important preprocessing tasks are label noise removal, token normalization, and category balancing.
Label noise example:
```text
ML Engineer
Machine Learning Developer
AI Engineer
```
These can be mapped into a common category such as Data & AI.
Token normalization example:
```text
Java Script -> javascript
PostgreSQL -> postgresql
Machine-Learning -> machine learning
```
Category balancing checks whether one role category dominates the dataset.
If one category has too many examples, the model may overpredict it.
Balancing can involve reviewing distributions, combining rare labels carefully, and adding examples to smaller categories.
## 10. Comparison with Alternative Datasets
Larger external datasets can be useful references, but they are not necessarily part of the current implementation.
O*NET:
- Detailed occupational database with jobs, skills, tasks, and abilities.
- Useful for academic mapping.
- Requires mapping to project-specific roles.
- May be broader than software-focused datasets.
ESCO:
- European taxonomy of skills, competences, qualifications, and occupations.
- Useful for standardized skill mapping.
- May not match local job-market wording.
- Requires mapping to project categories.
LinkedIn Skills Graph:
- Represents relationships between skills, roles, and profiles.
- Market-oriented and useful for career recommendations.
- Not generally available as an open raw dataset.
- Access and licensing may be restricted.
## 11. Future Dataset Integrations
Future datasets can make the system more personalized, market-aware, and research-oriented.
These are future scope unless explicitly implemented later.
Course recommendation dataset:
- Maps missing skills to learning resources.
- Example fields: `skill`, `course_title`, `provider`, `level`, `duration`, `url`.
- Example: `python, Python for Everybody, Coursera, beginner, 6 weeks`.
Project recommendation dataset:
- Suggests practical projects for missing skills or target roles.
- Example fields: `role_category`, `skill`, `project_title`, `difficulty`, `expected_output`.
- Example: `Data & AI, pandas, Sales Dashboard Analysis, beginner, notebook and dashboard`.
Market-trend dataset for RAG:
- Could include recent job descriptions, skill demand trends, certification demand, industry requirements, and salary or hiring signals.
- RAG would retrieve relevant information before generating advice.
- Reliable and licensed data sources would be required.
Semantic skill similarity dataset:
- Helps identify related skills.
- Example: `machine learning ~ predictive modeling`, `js ~ javascript`, `postgres ~ postgresql`.
- Can support Sentence-BERT or embedding-based matching.
Optimal Transport readiness scoring dataset:
- Represents user skills and role skills as weighted distributions.
- May include skill importance, skill clusters, difficulty levels, learning distance, and readiness scores.
- Helps estimate how far a user is from a target role, not only which skills are missing.
## Summary
The current dataset pipeline starts with raw role-skill data and converts it into clean, categorized training data.
`technical_skills.csv` improves skill extraction and missing-skill quality.
Certification mappings turn predictions into actionable guidance.
Resume-extracted and database-stored skills personalize recommendations.
Future datasets can add courses, projects, market awareness, semantic matching, and Optimal Transport readiness scoring.
