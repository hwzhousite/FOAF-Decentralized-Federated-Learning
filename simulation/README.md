# Simulation: Decentralized Linear & Logistic Regression

This folder contains the R scripts for the **"Decentralized Regression"** simulations in the paper's appendix. They compare the proposed **FOAF** gradient-sharing scheme against local learning, gossip learning and centralized federated learning on synthetic regression problems, under several kinds of heterogeneity across participants and several communication networks.

> 中文简介：本文件夹包含论文附录 "Decentralized Regression" 部分的全部 R 模拟代码。每个脚本独立运行，生成论文中对应的一张图：在线性回归和逻辑回归两类任务下，比较 FOAF（邻居梯度共享）、Local Learning、Gossip Learning 与 Centralized FL 的估计偏差、RMSE 和标准差随迭代次数的变化。

---

## Folder structure

```
simulation/
├── README.md
├── function_linear.R        # Core algorithms for linear regression (reference copy)
│
├── case1_randomKout.R       # Linear, Case 1: homogeneous coefficients
├── case2.R                  # Linear, Case 2: heterogeneous intercepts
├── case3.R                  # Linear, Case 3: heterogeneous coefficients
├── case4_inform.R           # Linear, Case 4: sub-homogeneous groups, informative (SBM) network
├── case4_noninform.R        # Linear, Case 4: sub-homogeneous groups, non-informative network
│
├── logistic_case1.R         # Logistic, Case 1 + assembles the 2x2 logistic figure
├── logistic_case2.R         # Logistic, Case 2: heterogeneous intercepts
├── logistic_case3.R         # Logistic, Case 3: heterogeneous coefficients
└── logistic_case4.R         # Logistic, Case 4: sub-homogeneous groups on an SBM network
```

## Script → paper figure

| Script | Setting | Paper figure (appendix) |
|---|---|---|
| `case1_randomKout.R` | Linear, homogeneous β, random 5-out graph | `fig:Rhomo`, Homogeneous Coefficients Regression |
| `case2.R` | Linear, common β, participant-specific intercepts | `fig:Rpartialheter`, Heterogeneous Intercepts Regression |
| `case3.R` | Linear, participant-specific β | `fig:Rheter`, Heterogeneous Coefficients Regression |
| `case4_inform.R` | Linear, 5 sub-groups sharing β, SBM network | `fig:Rsubhomo_network` and left panel of `fig:Rsubhomo` |
| `case4_noninform.R` | Linear, 5 sub-groups, random 5-out network | right panel of `fig:Rsubhomo` (combines with `case4_inform.R`) |
| `logistic_case1.R` … `logistic_case4.R` | Logistic regression, the four settings above | `fig:classification`, RMSE for Decentralized Logistic Regressions |

## Methods compared

Every script runs the same four estimators and plots their **bias**, **RMSE** (distance between each participant's estimate and its true β, averaged over participants) and **std** (spread of estimates across participants) against the number of iterations.

| Label in plots | Function call | What each participant does per iteration |
|---|---|---|
| **Local Learning** | `decentralized_gradient_descent(..., share = FALSE)` | Gradient step on its own data only. No communication. |
| **FOAF** (proposed) | `decentralized_gradient_descent(..., share = TRUE, grad = TRUE, neighbor_num = m)` | Samples `m` participants (optionally weighted by `W`), averages their **gradients**, and takes a step with that averaged gradient. |
| **Gossip Learning** | `decentralized_gradient_descent(..., share = TRUE, grad = FALSE)` | Local gradient step, then replaces its **parameters** with the average of its graph neighbors' parameters. |
| **Centralized FL** | `centralized_gradient_aggregation(...)` | A server averages all participants' gradients and broadcasts one common β. |

The step size decays as `lr / t^rate` (all scripts use `rate = 0.5`). Iterations stop early once the change in RMSE falls below `stopping_tol` (default `1e-6`) after a burn-in period.

For logistic regression the equivalents are `logistic_regression_nosharing`, `logistic_regression_grad` (FOAF), `logistic_regression_beta` (gossip) and `centralized_logistic_gradient_aggregation`.

## Simulation settings

Each participant k = 1, …, K holds n samples with features X ~ N(0, I_d).

| Case | Data-generating model | K | n | d | Network |
|---|---|---|---|---|---|
| Linear 1 | y = Xβ + ε, β = 1 for all participants | 200 | 20 | 10 | random 5-out (symmetrized) |
| Linear 2 | y = Xβ + β₀ₖ + ε, β = 1, β₀ₖ = k/K | 200 | 20 | 10 | random 5-out |
| Linear 3 | y = Xβₖ + ε, βₖ ~ U(0, 5)^d | 200 | 20 | 10 | random 5-out |
| Linear 4 | 5 groups of 40 participants, β shared within a group | 200 | 15 | 10 | SBM (p_in = 0.25, p_out = 0.05) **or** random 5-out |
| Logistic 1 | y ~ Bernoulli(σ(Xβ)), β = 1 | 100 | 20 | 5 | random 2-out |
| Logistic 2 | y ~ Bernoulli(σ(Xβ + k/K)) | 100 | 20 | 10 | random 2-out |
| Logistic 3 | y ~ Bernoulli(σ(Xβₖ)), βₖ ~ U(0, 5)^d + k/K | 200 | 50 | 10 | random 5-out |
| Logistic 4 | 5 groups of 40, β shared within a group; FOAF samples neighbors with SBM weights `W` | 200 | 50 | 10 | SBM |

ε ~ N(0, 1). Seeds are fixed (`set.seed(123)`, or `42` for logistic case 1), so results are reproducible.

## Code layout inside each script

All scripts are **self-contained** (no `source()` calls) and follow the same four blocks:

1. **Algorithm definitions.** The estimator functions described above. `function_linear.R` is an identical standalone copy of the linear-regression functions, kept for reference.
2. **Data and network generation.** True coefficients, `X_list` / `y_list` (one matrix per participant) and the K × K adjacency matrix `graph`.
3. **Running the four methods.** Results are stored in `beta_result1` … `beta_result4` and bundled into `data_list`. Some scripts save it with `saveRDS(...)`, which you can reload instead of re-running.
4. **Plotting.** Base-R quick-look plots, then the final `ggplot2` + `patchwork` figure used in the paper (bias | RMSE | std panels).

## How to reproduce

Requirements: R ≥ 4.0 with

```r
install.packages(c("ggplot2", "dplyr", "tidyr", "patchwork", "igraph"))
```

Single figures (Cases 1–3): run the script in RStudio or with `Rscript case1_randomKout.R`. The figure is drawn on the active device; export it with `ggsave()` if needed.

Figures built from several scripts need to be run **in the same R session, in this order**:

```r
# fig:Rsubhomo (informative vs non-informative network)
source("case4_inform.R")      # creates p_rmse_info
source("case4_noninform.R")   # combines p_rmse_info | p_rmse

# fig:classification (2x2 logistic figure)
source("logistic_case2.R")    # creates p_rmse2
source("logistic_case3.R")    # creates p_rmse3
source("logistic_case4.R")    # creates p_rmse4
source("logistic_case1.R")    # builds (p_rmse1 | p_rmse2) / (p_rmse3 | p_rmse4)
```

Note: the linear simulations run up to 10⁵ to 5 × 10⁵ iterations for 200 participants and can take a long time. Reduce `epochs` for a quick check.
