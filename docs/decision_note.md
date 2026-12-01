# Decision note (week 13, half a page)

- **Metric and threshold, and why they fit the client:**
  Level: macro F1 (levels are unbalanced; both directions of mistake matter).
  Salary: MAE in USD + share of posts overestimated by more than 30% (overestimating misleads students).
- **Data fix we tried, and its effect on the CV score:**
  Leakage fix: the salary remover missed `so‘m`, `сўм`, `soums`, so 583 currency words reached the
  model input; after the fix 0 do (honest scores, no gain to report). Keeping single-character tokens
  so "3 years" keeps its "3": LogReg 0.556 → 0.576, Ridge MAE 573 → 571 (experiment log row 11).
- **Model change we tried, and its effect on the CV score:**
  We tried feature engineering ("level hints", log-salary) and reached level 0.84 / salary MAE 522
  (experiment log rows 14–33), then found the level score was mostly *reading* the level from the
  post (row 34) and dropped back to plain lecture models on TF-IDF for a simpler, clearer pipeline
  (row 36): level LogReg 0.57 (keyword rule 0.75), salary Ridge MAE 571 (linear regression 610,
  smart baseline 698). Where the post states no level, LogReg beats the rule: 0.59 vs 0.18.
- **What the learning curve says (would more data help?):** salary MAE keeps falling as data grows
  (484 → 419 USD from 20% to 100% of older posts), so weekly collection helps salary; level F1 is
  flat (0.62–0.69). (`notebooks/eda.ipynb`, section 6.)
- **What we release as v1, and why:**
