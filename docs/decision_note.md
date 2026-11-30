# Decision note (week 13, half a page)

- **Metric and threshold, and why they fit the client:**
  Level: macro F1 (levels are unbalanced; both directions of mistake matter).
  Salary: MAE in USD + share of posts overestimated by more than 30% (overestimating misleads students).
- **Data fix we tried, and its effect on the CV score:**
  Leakage fix: the salary remover missed `so‘m`, `сўм`, `soums`, so 583 currency words reached the
  model input; after the fix 0 do (honest scores, no gain to report). Keeping single-character tokens
  so "3 years" keeps its "3": LogReg 0.556 → 0.576, Ridge MAE 573 → 571 (experiment log row 11).
- **Model change we tried, and its effect on the CV score:**
  Seven "level hints" next to TF-IDF: LogReg 0.576 → 0.825 macro F1 (beats the keyword rule, 0.749).
  Ridge on log(salary) + hints: MAE 571 → 524 USD, over-estimates 39% → 27% (rows 14, 18).
  Title features and tuning C / alpha: +0.005 F1 at most, within noise, not kept (rows 20–22).
- **What the learning curve says (would more data help?):** level F1 is flat from 20% to 100% of the
  data; salary MAE improves 403 → 375 USD up to 80% and then stops (`docs/learning_curve.md`).
  More posts will not help much; better labels will.
- **What we release as v1, and why:**
