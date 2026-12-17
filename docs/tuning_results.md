# Hyperparameter search

Written by `python tune.py` on 2026-12-17. Train rows only (posted before 2026-09-01), the same 5 time-ordered folds as the model comparison. The test set is not read.
"used" = the value written in models.py / roles.py; "best" = the best mean CV score.

## Level: macro F1 (higher is better)

**logistic_regression** (C)

| Value | Mean CV score | Spread (std) | |
|---:|---:|---:|---|
| 0.3 | 0.6092 | 0.0488 |  |
| 1 | 0.6726 | 0.0640 |  |
| 3 | 0.7074 | 0.0871 |  |
| 10 | 0.7186 | 0.1012 |  |
| 30 | 0.7232 | 0.1077 | used |
| 100 | 0.7276 | 0.1004 | best |
| 300 | 0.7266 | 0.0973 |  |

**naive_bayes** (alpha)

| Value | Mean CV score | Spread (std) | |
|---:|---:|---:|---|
| 0.03 | 0.5299 | 0.0758 | best |
| 0.1 | 0.5187 | 0.0888 |  |
| 0.3 | 0.3585 | 0.0473 |  |
| 0.5 | 0.2950 | 0.0404 | used |
| 1 | 0.2518 | 0.0225 |  |

**linear_svm** (C)

| Value | Mean CV score | Spread (std) | |
|---:|---:|---:|---|
| 0.03 | 0.4580 | 0.1647 |  |
| 0.1 | 0.6204 | 0.1387 |  |
| 0.3 | 0.6967 | 0.1178 |  |
| 1 | 0.7231 | 0.1050 | used |
| 3 | 0.7357 | 0.1019 | best |

**random_forest** (min_samples_leaf)

| Value | Mean CV score | Spread (std) | |
|---:|---:|---:|---|
| 1 | 0.7116 | 0.0564 | used |
| 3 | 0.7184 | 0.0451 | best |
| 10 | 0.6424 | 0.0726 |  |

**Summary: Level macro F1 (higher is better)**

| Model | Best setting | Mean CV score | Spread (std) | Folds won vs ours | vs ours |
|---|---:|---:|---:|---:|---|
| logistic_regression | 100 | 0.7276 | 0.1004 |  | released model |
| naive_bayes | 0.03 | 0.5299 | 0.0758 | 0 of 5 | ours better by 0.1977 |
| linear_svm | 3 | 0.7357 | 0.1019 | 5 of 5 | **linear_svm better by 0.0081** |
| random_forest | 3 | 0.7184 | 0.0451 | 2 of 5 | tie (gap 0.0092 < spread of the fold differences 0.0983) |

## Salary: MAE in USD (lower is better)

**ridge** (alpha)

| Value | Mean CV score | Spread (std) | |
|---:|---:|---:|---|
| 0.1 | 575.9327 | 83.3910 |  |
| 0.3 | 566.4219 | 88.6066 | best |
| 1 | 567.4506 | 97.9032 | used |
| 3 | 589.5643 | 105.1262 |  |
| 10 | 639.5219 | 100.1186 |  |

**knn** (n_neighbors)

| Value | Mean CV score | Spread (std) | |
|---:|---:|---:|---|
| 5 | 622.2488 | 77.4389 |  |
| 10 | 604.8872 | 91.3045 | used |
| 25 | 599.7529 | 94.7862 | best |
| 50 | 609.6456 | 95.6626 |  |

**decision_tree** (max_depth)

| Value | Mean CV score | Spread (std) | |
|---:|---:|---:|---|
| 4 | 630.5453 | 105.4617 | best |
| 8 | 666.4980 | 106.2190 | used |
| 16 | 691.5088 | 96.3833 |  |

**linear_svr** (C)

| Value | Mean CV score | Spread (std) | |
|---:|---:|---:|---|
| 100 | 603.9496 | 135.5160 |  |
| 300 | 564.1993 | 118.3662 |  |
| 1000 | 553.6830 | 96.9113 | best |
| 3000 | 572.5007 | 83.4655 |  |

**random_forest** (min_samples_leaf)

| Value | Mean CV score | Spread (std) | |
|---:|---:|---:|---|
| 1 | 597.7805 | 106.1866 | used best |
| 3 | 616.6020 | 97.8681 |  |
| 10 | 649.2807 | 86.4253 |  |

**Summary: Salary MAE in USD (lower is better)**

| Model | Best setting | Mean CV score | Spread (std) | Folds won vs ours | vs ours |
|---|---:|---:|---:|---:|---|
| ridge | 0.3 | 566.4219 | 88.6066 |  | released model |
| knn | 25 | 599.7529 | 94.7862 | 1 of 5 | ours better by 33.3310 |
| decision_tree | 4 | 630.5453 | 105.4617 | 0 of 5 | ours better by 64.1234 |
| linear_svr | 1000 | 553.6830 | 96.9113 | 4 of 5 | **linear_svr better by 12.7388** |
| random_forest | 1 | 597.7805 | 106.1866 | 1 of 5 | ours better by 31.3586 |

## CV role finder: top-3 accuracy (higher is better)

**logistic_regression** (C)

| Value | Mean CV score | Spread (std) | |
|---:|---:|---:|---|
| 1 | 0.9036 | 0.0261 |  |
| 3 | 0.9059 | 0.0235 | used best |
| 10 | 0.9047 | 0.0212 |  |
| 30 | 0.9004 | 0.0199 |  |

**naive_bayes** (alpha)

| Value | Mean CV score | Spread (std) | |
|---:|---:|---:|---|
| 0.03 | 0.8945 | 0.0210 |  |
| 0.1 | 0.8976 | 0.0216 | used best |
| 0.3 | 0.8893 | 0.0203 |  |
| 1 | 0.8617 | 0.0243 |  |

**knn** (n_neighbors)

| Value | Mean CV score | Spread (std) | |
|---:|---:|---:|---|
| 10 | 0.8700 | 0.0229 |  |
| 25 | 0.8858 | 0.0201 | used best |
| 50 | 0.8846 | 0.0220 |  |
