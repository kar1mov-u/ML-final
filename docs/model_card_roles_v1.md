# Model card: CV role finder, roles_v1

- **What it does, and for whom:** a student pastes a CV (or a skills list) at `/cv` and gets the 3 IT roles
  that fit their skills best, with probabilities, plus skills employers often ask for in those roles.
  Asked for by the professor (2026-12-10). Released 2026-12-10, `models/roles_v1.joblib` + `.json`.
- **Model:** one scikit-learn `Pipeline`: `SkillFinder` (finds the 545 skills Gemini saw in at least 3
  train vacancies, whole words, longest first) → TF-IDF over skills → Logistic Regression (C=3,
  class_weight balanced). No LLM at serving time.
- **Labels:** 12 roles (backend, frontend, fullstack, mobile, data / ml, devops / sysadmin, qa,
  ui/ux design, project / product manager, business analyst, security, support, 1c), from the
  vacancy's job title by one rule (`roles.role_from_title`). Teaching posts and titles no rule fits
  (about 13%) are left out.
- **Training data:** 3,041 IT vacancies before 2026-09-01 (English text). Backend is 39% of them.
- **Test data (scored once, 2026-12-10):** (1) 695 vacancies from 2026-09-01 (803 with a role, 108 left
  out because the app refuses texts with fewer than 2 known skills); (2) **1,900 real job seekers**
  (UstozShogird "looking for a job" posts, 129 left out the same way): input = their skills line,
  label = the role they ask for, mapped to our 12 roles by Gemini from the role and goal lines only.
  Gemini's mapping is not yet checked by hand (`docs/labels/seeker_role_check.csv`, 50 rows).

| Model | CV top-3 acc | CV macro F1 | Test vacancies top-3 / F1 | Test job seekers top-3 / F1 |
|---|---|---|---|---|
| Dummy (always the most frequent role) | 0.584 | 0.040 | not scored | not scored |
| Smart: each skill votes for its roles | 0.869 | 0.388 | not scored | not scored |
| Naive Bayes | 0.898 | 0.540 | not scored | not scored |
| kNN (k=25, cosine) | 0.886 | 0.516 | not scored | not scored |
| **Released: Logistic Regression** | **0.906** | **0.624** | **0.921 / 0.680** | **0.930 / 0.531** |

- **Known weaknesses:**
  - Fullstack is often shown second, after backend or frontend (first for 49% of fullstack seekers, in the
    top 3 for 97%): its skills are the union of the other two.
  - Rare roles are weak: security in the top 3 for 77% of security seekers; support, business analyst,
    1c, ui/ux design have under 10 seekers each, so their scores say little. Job seekers in the channel
    are mostly developers.
  - Only skills in our list count. Soft skills, languages and years of experience are ignored, so the
    finder says nothing about level.
  - The role labels come from job titles by a rule, and the seekers' roles from Gemini: both can be wrong.
- **What is logged:** time, the list of skills found, the 3 roles with probabilities, the model version
  (`prediction_log`, model_version `roles_v1`). **The CV text is not stored** (it holds names and
  contacts). A user's "my real role" answer is stored as the label of that row.
