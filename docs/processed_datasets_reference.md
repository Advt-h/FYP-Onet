# Processed Datasets Reference
## Purpose
This document explains the files inside `backend/data/processed`.
These datasets support role prediction, skill extraction, skill-gap detection, and future recommendations.
## Folder Contents
Current files: `roles_skills.csv`, `roles_skills_clean.csv`, `roles_skills_train.csv`, `technical_skills.csv`, `courses.csv`, and `projects.csv`.
## Dataset Flow
The main dataset flow is:
```text
roles_skills.csv -> roles_skills_clean.csv -> roles_skills_train.csv
```
The raw role-skill data is cleaned first.
Then broad role categories are added for ML training.
The trained model uses this processed data to predict career role categories.
## `roles_skills.csv`
This is the base role-skill dataset.
It contains raw job titles, descriptions, skills, and certifications.
Columns: `Job Title`, `Job Description`, `Skills`, `Certifications`.
Purpose: provides original role-skill information, acts as the source for cleaned datasets, and keeps certifications connected to roles.
Limitations: raw column names, inconsistent skill formatting, and capitalization or separator differences.
## `roles_skills_clean.csv`
This is the cleaned version of `roles_skills.csv`.
Columns: `role`, `description`, `skills`, `certifications`.
Purpose: standardizes column names, normalizes skills into cleaner lowercase text, and makes records easier to process.
Example transformation:
```text
Skills: Hadoop, Spark, MapReduce
skills: hadoop spark mapreduce
```
This file is useful for matching user skills with role requirements.
## `roles_skills_train.csv`
This is the ML training-ready dataset.
It adds the `role_category` column.
Columns: `role`, `description`, `skills`, `certifications`, `role_category`.
Implemented role categories: Backend Developer, Cloud Engineer, Cybersecurity Analyst, Data Analyst, Data Scientist, Database Administrator, DevOps Engineer, Frontend Developer, Full Stack Developer, ML Engineer, and Software Engineer.
Purpose: trains the role-category classifier, reduces exact job-title complexity, and supports TF-IDF plus Logistic Regression training.
Example:
```text
skills -> TF-IDF vector -> Logistic Regression -> role_category
```
## `technical_skills.csv`
This is the technical skill taxonomy.
Columns: `skill`, `category`.
Purpose: defines valid technical skills, filters resume text and role descriptions, prevents generic words from becoming missing skills, and improves skill-gap output quality.
Example:
```text
python -> programming
javascript -> programming
```
## `courses.csv`
This file currently exists as a placeholder.
It is intended for future course recommendations.
Possible future columns: `skill`, `course_title`, `provider`, `level`, `url`.
Purpose: map missing skills to learning resources and support personalized upskilling recommendations.
## `projects.csv`
This file currently exists as a placeholder.
It is intended for future project recommendations.
Possible future columns: `role_category`, `skill`, `project_title`, `difficulty`, `expected_output`.
Purpose: recommend hands-on projects for missing skills and help users build practical portfolio evidence.
## Summary
The processed folder contains the cleaned data foundation for the ML pipeline.
`roles_skills_train.csv` is the main training file.
`technical_skills.csv` improves extraction and matching quality.
`courses.csv` and `projects.csv` are future recommendation placeholders.
