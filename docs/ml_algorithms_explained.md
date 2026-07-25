# Machine Learning Algorithms Explained
## Current Implementation vs Future Scope
This document explains the machine learning algorithms and techniques used in the **Agentic AI-Based Integrated Career Growth System**.
Current implemented ML pipeline:
- Dataset cleaning and preprocessing
- Role-skill dataset transformation
- Broad `role_category` creation from 100+ raw job labels into 11 categories
- Technical skills taxonomy filtering
- TF-IDF vectorization
- Logistic Regression classifier
- Role-category prediction
- Top 3 specific role retrieval inside the predicted category
- Skill-gap detection, match scoring, and certification mapping
Future scope includes Agentic AI orchestration, RAG, Optimal Transport readiness scoring, XGBoost or LightGBM ranking, and Sentence-BERT semantic similarity.
## 1. Overview of the ML Pipeline in This Project
The system takes resume skills or manually entered skills and recommends suitable roles, missing skills, and certifications.
Full flow:
```text
resume/manual skills -> skill extraction -> TF-IDF vectorization -> Logistic Regression -> role_category prediction -> top 3 specific roles -> skill-gap detection -> recommendations
```
Step summary:
- User skills are collected from resume upload or manual entry.
- Skills are cleaned and normalized.
- Text-based skills are converted into TF-IDF vectors.
- Logistic Regression predicts a broad `role_category`.
- The system filters roles inside that category.
- The top 3 specific roles are selected using role-skill matching.
- User skills are compared with role-required skills.
- Missing skills, match score, and certifications are returned.
Example:
```text
User skills: Python, SQL, Pandas, Machine Learning
Predicted category: Data & AI
Top roles: Data Analyst, Data Scientist, Machine Learning Engineer
Missing skills: Power BI, Statistics, TensorFlow
```
## 2. Dataset Preprocessing
The raw role-skill dataset needed cleaning because job-role data is often inconsistent.
Common issues:
- Duplicate job titles
- Missing values
- Different capitalization
- Skills written in different formats
- Non-technical words mixed with skills
- Similar roles written with different names
Example:
```text
ML Engineer
Machine Learning Engineer
AI/ML Engineer
```
These may describe related roles but appear as different labels.
The project converts 100+ raw job labels into 11 broad role categories.
This improves accuracy because:
- Each category has more training examples.
- Similar roles are grouped together.
- Label noise is reduced.
- Classification becomes more realistic.
- The model learns broad skill patterns instead of memorizing narrow job titles.
Example:
```text
Data Analyst, BI Analyst, ML Engineer -> Data & AI
Frontend Developer, Backend Developer -> Software Development
```
## 3. TF-IDF Vectorization
TF-IDF means **Term Frequency-Inverse Document Frequency**.
It converts text into numerical vectors because ML models work with numbers, not raw words.
Example text:
```text
Python SQL Machine Learning Pandas
```
may become:
```text
[0.42, 0.00, 0.61, 0.18, ...]
```
TF-IDF has two parts:
- **Term Frequency:** how often a term appears in one document.
- **Inverse Document Frequency:** how rare or important the term is across all documents.
TF-IDF helps represent skills and role descriptions by giving more weight to useful terms.
Example:
- `communication` may appear in many roles, so it is less specific.
- `TensorFlow` may strongly indicate Data & AI.
- `Kubernetes` may strongly indicate Cloud & DevOps.
TF-IDF was chosen over simple `CountVectorizer` because CountVectorizer only counts words.
TF-IDF also considers whether a word is common or distinctive across the dataset.
This makes it more useful for skill-based classification.
## 4. Logistic Regression Classifier
Logistic Regression is a supervised machine learning algorithm used for classification.
Although its name includes "regression", it can predict categories.
In this project:
- Input: TF-IDF vectors from skills or role-skill text
- Output: predicted `role_category`
For multi-class classification, Logistic Regression can use one-vs-rest or multinomial logic.
It estimates the probability of each category and selects the most likely one.
Example:
```text
Python + SQL + Pandas + Statistics -> Data & AI
React + JavaScript + CSS + HTML -> Software Development
AWS + Docker + Kubernetes -> Cloud & DevOps
```
Why it is suitable:
- Works well with TF-IDF features.
- Trains quickly.
- Requires low compute.
- Is easier to interpret than deep learning.
- Works well for small and medium datasets.
- Can be deployed easily inside FastAPI.
It was preferred over deep learning because the current version needs a reliable, explainable baseline rather than a large, compute-heavy model.
## 5. Why Not Use Exact Job-Title Prediction?
Predicting 100+ exact job titles caused poor accuracy because many roles have overlapping skills.
Example:
```text
Data Analyst
Business Intelligence Analyst
Reporting Analyst
Analytics Consultant
```
These roles may all require SQL, Excel, Python, dashboards, and statistics.
If the model must choose one exact title, it may become unstable.
Role-category prediction is more stable because it asks:
```text
Which broad career area does this skill profile belong to?
```
instead of:
```text
Which exact title among 100+ labels is this?
```
The system still shows exact roles after category prediction:
1. Predict broad `role_category`.
2. Filter roles inside that category.
3. Compare user skills with role-specific skills.
4. Return the top 3 matching roles.
This gives stable classification plus practical role suggestions.
## 6. Skill-Gap Detection Algorithm
Skill-gap detection compares user skills with skills required by a target role.
Basic logic:
```text
matched_skills = user_skills that exist in required_skills
missing_skills = required_skills that do not exist in user_skills
```
Example:
```text
User skills: Python, SQL, Excel
Required skills: Python, SQL, Excel, Power BI, Statistics
Matched skills: Python, SQL, Excel
Missing skills: Power BI, Statistics
```
Simple match score:
```text
match_score = matched_skills_count / required_skills_count
```
Example:
```text
3 matched skills / 5 required skills = 0.60
```
So the user has a 60% match for that role.
`technical_skills.csv` is used as a skill taxonomy layer.
It helps the system:
- Focus on technical skills
- Remove generic resume words
- Standardize skill comparison
- Improve missing-skills quality
Example non-skill words such as `project`, `team`, and `responsible` should not appear as missing technical skills.
## 7. Certification Recommendation Logic
Certification recommendations are mapped from predicted or selected role categories, specific roles, and missing skills.
General flow:
```text
predicted category -> specific roles -> missing skills -> certification recommendations
```
Example:
```text
Category: Cloud & DevOps
Missing skills: AWS, Docker, Kubernetes
Recommendations: AWS Cloud Practitioner, Kubernetes learning path
```
The current logic is rule-based mapping.
It does not yet use live job-market data or external search.
## 8. Comparison with Other Possible Algorithms
Logistic Regression:
- Advantages: fast, interpretable, lightweight, strong with TF-IDF.
- Disadvantages: limited non-linear learning and limited semantic understanding.
- Current use: selected as the main baseline classifier.
Naive Bayes:
- Advantages: very fast and common for text classification.
- Disadvantages: assumes features are mostly independent.
- Current use: possible baseline, but less flexible than Logistic Regression.
Decision Tree:
- Advantages: easy to visualize and explain.
- Disadvantages: can overfit and performs poorly with sparse TF-IDF vectors.
- Current use: not preferred for this text pipeline.
Random Forest:
- Advantages: more stable than one decision tree and captures non-linear patterns.
- Disadvantages: heavier and less natural for sparse text features.
- Current use: not used because Logistic Regression is simpler for this baseline.
SVM:
- Advantages: strong for high-dimensional text classification.
- Disadvantages: can be slower and less straightforward for probabilities.
- Current use: good alternative, but Logistic Regression is easier to explain and deploy.
XGBoost / LightGBM:
- Advantages: powerful for structured data, ranking, and scoring.
- Disadvantages: more tuning and heavier deployment.
- Current use: future option for ranking roles or readiness scoring.
Neural Networks / Transformers:
- Advantages: can capture complex and semantic patterns.
- Disadvantages: need more data, compute, tuning, and deployment effort.
- Current use: future option, not the current baseline.
## 9. Why Logistic Regression + TF-IDF Is the Current Best Baseline
Logistic Regression with TF-IDF is a strong current baseline because:
- Fast training
- Low compute requirement
- Interpretable behavior
- Works well with small and medium datasets
- Easy deployment in FastAPI
- Well-known academic baseline for text classification
This does not mean it is the final best model.
It means it is the most practical baseline for the current version.
## 10. Future Model Improvements
Sentence-BERT embeddings:
- Improve semantic similarity between related skills.
- Example: `ML`, `machine learning`, and `predictive modeling` may be treated as related.
- Useful for resume-role matching and skill similarity.
XGBoost or LightGBM ranking:
- Can rank the top 3 roles more intelligently.
- Possible features include matched skills, missing skills, skill weights, category confidence, and experience level.
Optimal Transport readiness scoring:
- Can compare user-skill distribution with target-role skill distribution.
- Estimates transition effort, not only exact missing skills.
- Useful for research-oriented readiness scoring.
RAG for market-aware recommendations:
- Can retrieve current role requirements, certifications, job descriptions, and learning resources.
- Makes advice more context-aware if reliable data sources are used.
Agentic AI supervisor:
- Can orchestrate resume parsing, skill extraction, ML prediction, RAG retrieval, certification mapping, and report generation.
- The current ML model can become one tool inside a larger agentic workflow.
## 11. Interview/Viva Explanation
Why did we use Logistic Regression?
- It is fast, simple, interpretable, and works well with TF-IDF for text classification.
Why did we use TF-IDF?
- It converts skill text into numerical vectors and highlights important terms.
Why did we convert labels into 11 categories?
- Exact job-title prediction was unstable because many job roles have overlapping skills.
- Broad categories reduce label noise and improve stability.
How does the system calculate missing skills?
- It compares user skills with required role skills.
- Required skills absent from the user profile are returned as missing skills.
How can the model be improved later?
- Add Sentence-BERT embeddings, XGBoost or LightGBM ranking, Optimal Transport scoring, RAG recommendations, and an Agentic AI supervisor.
