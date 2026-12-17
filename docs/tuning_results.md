# Tuning results

`python tune.py` · 2026-12-17 · train rows (before 2026-09-01) · TimeSeriesSplit(5)

## Level · macro F1 (higher is better)

**logistic_regression (C)**

| C | mean | std |
|---|---:|---:|
| 0.3 | 0.6092 | 0.0488 |
| 1 | 0.6726 | 0.0640 |
| 3 | 0.7074 | 0.0871 |
| 10 | 0.7186 | 0.1012 |
| 30 | 0.7232 | 0.1077 |
| 100 | 0.7276 | 0.1004 |
| 300 | 0.7266 | 0.0973 |

**naive_bayes (alpha)**

| alpha | mean | std |
|---|---:|---:|
| 0.03 | 0.5299 | 0.0758 |
| 0.1 | 0.5187 | 0.0888 |
| 0.3 | 0.3585 | 0.0473 |
| 0.5 | 0.2950 | 0.0404 |
| 1 | 0.2518 | 0.0225 |

**linear_svm (C)**

| C | mean | std |
|---|---:|---:|
| 0.03 | 0.4580 | 0.1647 |
| 0.1 | 0.6204 | 0.1387 |
| 0.3 | 0.6967 | 0.1178 |
| 1 | 0.7231 | 0.1050 |
| 3 | 0.7357 | 0.1019 |

**random_forest (min_samples_leaf)**

| min_samples_leaf | mean | std |
|---|---:|---:|
| 1 | 0.7116 | 0.0564 |
| 3 | 0.7184 | 0.0451 |
| 10 | 0.6424 | 0.0726 |

**Level · best of each model (macro F1, higher is better)**

| model | setting | mean | std |
|---|---:|---:|---:|
| logistic_regression | 100 | 0.7276 | 0.1004 |
| naive_bayes | 0.03 | 0.5299 | 0.0758 |
| linear_svm | 3 | 0.7357 | 0.1019 |
| random_forest | 3 | 0.7184 | 0.0451 |

## Salary · MAE in USD (lower is better)

**ridge (alpha)**

| alpha | mean | std |
|---|---:|---:|
| 0.1 | 575.9327 | 83.3910 |
| 0.3 | 566.4219 | 88.6066 |
| 1 | 567.4506 | 97.9032 |
| 3 | 589.5643 | 105.1262 |
| 10 | 639.5219 | 100.1186 |

**knn (n_neighbors)**

| n_neighbors | mean | std |
|---|---:|---:|
| 5 | 622.2488 | 77.4389 |
| 10 | 604.8872 | 91.3045 |
| 25 | 599.7529 | 94.7862 |
| 50 | 609.6456 | 95.6626 |

**decision_tree (max_depth)**

| max_depth | mean | std |
|---|---:|---:|
| 4 | 630.5453 | 105.4617 |
| 8 | 666.4980 | 106.2190 |
| 16 | 691.5088 | 96.3833 |

**linear_svr (C)**

| C | mean | std |
|---|---:|---:|
| 100 | 603.9496 | 135.5160 |
| 300 | 564.1993 | 118.3662 |
| 1000 | 553.6830 | 96.9113 |
| 3000 | 572.5007 | 83.4655 |

**random_forest (min_samples_leaf)**

| min_samples_leaf | mean | std |
|---|---:|---:|
| 1 | 597.7805 | 106.1866 |
| 3 | 616.6020 | 97.8681 |
| 10 | 649.2807 | 86.4253 |

**Salary · best of each model (MAE, lower is better)**

| model | setting | mean | std |
|---|---:|---:|---:|
| ridge | 0.3 | 566.4219 | 88.6066 |
| knn | 25 | 599.7529 | 94.7862 |
| decision_tree | 4 | 630.5453 | 105.4617 |
| linear_svr | 1000 | 553.6830 | 96.9113 |
| random_forest | 1 | 597.7805 | 106.1866 |

## CV role finder · top-3 accuracy (higher is better)

**logistic_regression (C)**

| C | mean | std |
|---|---:|---:|
| 1 | 0.9036 | 0.0261 |
| 3 | 0.9059 | 0.0235 |
| 10 | 0.9047 | 0.0212 |
| 30 | 0.9004 | 0.0199 |

**naive_bayes (alpha)**

| alpha | mean | std |
|---|---:|---:|
| 0.03 | 0.8945 | 0.0210 |
| 0.1 | 0.8976 | 0.0216 |
| 0.3 | 0.8893 | 0.0203 |
| 1 | 0.8617 | 0.0243 |

**knn (n_neighbors)**

| n_neighbors | mean | std |
|---|---:|---:|
| 10 | 0.8700 | 0.0229 |
| 25 | 0.8858 | 0.0201 |
| 50 | 0.8846 | 0.0220 |
