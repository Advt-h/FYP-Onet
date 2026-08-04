# AI Career Guidance System — Roadmap

## Phase 2 Features (Planned)

### Learning Resource Recommendation Layer

- Integrate Coursera course dataset
- Integrate Udemy dataset (optional)
- Build skill-to-course mapping engine

### Project Recommendation Engine

- Build skill-to-project mapping dataset using GitHub topic repositories
- Recommend beginner-to-intermediate portfolio projects
- Rank projects by relevance to missing skills

### Skill Ontology Expansion

- Expand technical_skills.csv taxonomy
- Add domain-level grouping:
  backend
  frontend
  data
  ML
  cloud
  DevOps
  cybersecurity

### RAG Integration Layer

- Use UserProfileMemory as retrieval base
- Add skill trend retrieval
- Add market-demand-aware suggestions

### Optimal Transport Alignment Module

- Compute readiness score between:
  user skill distribution
  role skill distribution

- Add transport-cost-based learning priority ordering
- Generate personalized learning path

### Career Readiness Score

- Display readiness percentage per role_category
- Visualize skill gap reduction over time

### Dashboard Improvements

- Skill-gap visualization charts
- Recommendation history timeline
- Learning progress tracker
