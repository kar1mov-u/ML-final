# Decision note (week 13, half a page)

All numbers: time-ordered 5-fold cross-validation on the train part (before 2026-09-01), English text.
The test set has not been looked at.

- **Metric and threshold, and why they fit the client:**
  Level: macro F1 (levels are unbalanced: 57% middle, 28% senior, 15% junior; a wrong level in either
  direction misleads a student). Salary: MAE in USD, plus the share of posts overestimated by more than
  30% (an inflated salary misleads students most). No fixed threshold: v1 must beat the dummy and is
  compared with the smart baseline.
- **Data fix we tried, and its effect on the CV score:**
  (1) Salary remover: missed currency words reached the model input (583 posts), and later it cut parts of
  normal words ("Ruby" → "y"). Fixed both; scores within noise, but now honest (log rows 11, 39).
  (2) **One language:** Gemini translated every IT vacancy into English offline. Logistic regression
  level F1 0.571 → 0.673 (Uzbek posts 0.49 → 0.67), Ridge salary MAE 572 → 567 (rows 40–42). The app
  therefore asks for English text.
- **Model change we tried, and its effect on the CV score:**
  Feature engineering reached level 0.84 / salary MAE 522 (rows 14–33), but the level score was mostly
  *reading* the level word (row 34), so we went back to plain course models on TF-IDF (row 36).
  Now: level keyword rule 0.765, logistic regression 0.673, naive Bayes 0.295, dummy 0.236;
  salary Ridge 567, linear regression 595, kNN 605, tree 666, keyword median 711, dummy 711.
- **What the learning curve says:** (newest 20% of train as validation) salary MAE 483 → 455 USD from
  548 to 2,736 training posts, still falling slowly, so weekly collection helps salary. Level F1 is flat
  (0.73–0.79), so more posts of the same kind will not help level much. (`notebooks/model_checks.ipynb`, section 2.)
- **What we release as v1, and why:**
  **Level: the keyword rule. Salary: Ridge regression.** Both are the best CV scores, chosen before the
  test set is opened. The rule beats logistic regression where the post names the level (0.79 vs 0.69,
  56% of labelled posts) or gives years only (0.58 vs 0.50, 39%). Its weakness: when a post gives
  neither (6% of labelled posts, but 25% of all posts), it can only say "middle" (F1 0.13; logistic
  regression 0.58). The app already marks those answers as a "rough guess". Ridge has the lowest MAE but
  overestimates 40% of posts by >30% (dummy 33%); the app shows a range, not a single number. A v2
  candidate (logistic regression for level) must pass the promotion gate on the same held-out week.
