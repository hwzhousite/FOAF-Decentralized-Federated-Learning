# FOAF: Decentralized Federated Learning for Recommender Systems

A peer-to-peer, **gradient-sharing-only** decentralized federated learning framework in which communication follows a network topology between participants. Each participant (user) keeps its own matrix-factorization model and data locally and shares item gradients only with its neighbors in a communication graph, optionally extended to **friends-of-a-friend (FOAF)** through higher graph orders.

This repository contains the reusable Python package (`src/`), the Jupyter notebooks for every experiment, grouped by dataset (`code/`), and the R scripts for the regression simulations in the appendix (`simulation/`).

---

## Repository layout

```
FOAF-Decentralized-Federated-Learning/
├── src/                         # Reusable Python package (models, graphs, data loaders, training loops)
├── code/                        # Experiment notebooks, grouped by dataset
│   ├── ml100k/                  # MovieLens-100K (main paper experiments)
│   │   ├── foaf_main/           # FOAF on the four graphs
│   │   ├── sharing_communication/
│   │   ├── baselines/           # Centralized, decentralized and federated baselines
│   │   ├── order_and_direction/
│   │   └── dev/
│   ├── ml1m/                    # MovieLens-1M
│   └── hm/                      # H&M Personalized Fashion: FOAF and all baselines on the sampled subset
├── dataset/                     # Data-preparation notebooks (raw and generated CSVs are git-ignored)
├── simulation/                  # R scripts: decentralized linear / logistic regression (appendix)
└── README.md
```

---

## The framework (`src/`)

The FOAF pipeline has four building blocks. Every experiment notebook combines them in the same way:

```
data (dataset/*.csv) ──► data loader (sharing scheme) ──┐
                                                       ├──► decentralized training loop ──► RMSE / time / communication
graph (topology, order) ──► neighbors per user ────────┤
                                                       │
per-user models (MF) + optimizers ─────────────────────┘
```

| Module | Role |
|---|---|
| `src/graphs.py` | Communication networks. `create_graph(graph_type, n_users, seed, order)` builds a **random k-out** (`random_2_out`, `random_5_out`, ...), **scale-free**, **cycle** or **fully connected** graph. `add_order` expands each node's neighborhood by one hop, so `order=k` means a user shares with neighbors up to *k* hops away (the FOAF "order"). |
| `src/data_utils.py` | Data reading (`read_in_data`) and the **gradient-sharing schemes**, exposed as data loaders through `create_dataloader(df, dl_type, batch_size, p)`. Supported `dl_type`: `oaat` (one rating at a time), `aaat`, `urs` (user-stratified sharing), `userprop` (user-proportional), `rs` (random sampling) and `centralized`. |
| `src/users.py` | `User` dataclass that holds one participant's local model and optimizer. |
| `src/models/` | `MatrixFactorization.py` (`MF`, `UMF`, `HMModel`), `GeneralizedMF.py` (generalized and deep MF variants for the deep-learning extension), `BPR.py` (BPR ranking model and its decentralized version), `simple.py` (global-average baseline), `configs.py`. |
| `src/training/decentralized.py` | **The FOAF algorithm.** `share_gradient` sends a user's item gradients to its graph neighbors; `decentralized_train_loop` / `decentralized_train_n_epochs` train all users and return train/validation loss, time per epoch and communication counts; `decentralized_validate_loop` evaluates. |
| `src/training/centralized.py` | Centralized MF training and validation (the centralized-learning baseline). |
| `src/training/bpr_training.py` | Triplet datasets, HR/NDCG metrics and decentralized BPR training. |
| `src/training/train_utils.py` | `EarlyStopper` and related helpers. |
| `src/experiments/` | Command-line scripts that run one decentralized or centralized MF experiment and log it to MLflow (`decentralized_mf.py`, `centralized_mf.py`), plus random-search and Ray Tune hyperparameter searches. |
| `src/results_utils.py` | Reads MLflow runs, extracts validation-RMSE histories and formats LaTeX tables. |
| `src/old/` | The first prototype. Superseded and kept for reference only. |

A minimal FOAF run, as done in the notebooks:

```python
from src.graphs import create_graph
from src.data_utils import create_dataloader
from src.training.decentralized import decentralized_train_n_epochs

graph = create_graph("random_2_out", n_users, seed=1, order=1)
train_loader = create_dataloader(train_df, "rs", batch_size, p)
# build one MF model + optimizer per user, then:
results = decentralized_train_n_epochs(user_models, train_loader, val_loader, epochs, graph)
```

---

## Experiments (`code/`)

Most FOAF notebooks start by moving the working directory to the repository root so that they can import `src` and read from `dataset/`. Several of the newer baseline notebooks instead set an absolute data path at the top (`SAMPLED_DATA_DIR` or `DATA_DIR`); change that line to your own path before running them (see [Known gaps](#known-gaps)).

### `code/ml100k/`: MovieLens-100K (main paper)

| Folder | Notebooks | What it does | Paper |
|---|---|---|---|
| `foaf_main/` | `(1) Performance`, `(2) rs-ML100K-{random_2_out, random_5_out, scale free, cycle}`, `(3) Sota` | FOAF with random-sampling (`rs`) sharing on each of the four graphs; test RMSE. | Table 1 (FOAF) |
| `sharing_communication/` | `(4) communication-{Random_2_out, Random_5_out , Cycle, Scale_Free}` | For one graph, trains FOAF with each sharing scheme (`userprop`, `urs`, `rs`, `oaat`) and saves `rmse_table.csv`, `time_table.csv`, `commute_table.csv`, `test_loss.csv`. | Table 2, communication-count table |
| | `(4) communication`, `(4) Decentralized communication Check`, `(5) decentral communication` | Development and checks of the communication-count logic. | Support |
| | `graph_random2out` | Plots RMSE vs. cumulative communication cost and vs. time for all methods on one graph. | Fig. 3 |
| | `graph over method time` | RMSE vs. time and cost per sharing scheme across graphs. | Supplementary plots |
| `baselines/` | see the table below | One notebook per baseline method. | Table 1 baselines, Fig. 3 |
| `order_and_direction/` | `order_exploration`, `order_plot` | Trains FOAF with orders 1 to 5 and plots RMSE vs. time, directed vs. undirected. | Appendix order figure |
| | `order_derivative` | 10-node toy example: sharing edges per order, 1st and 2nd derivatives, network drawings, LaTeX table. Output: `neighbor_sharing_analysis.png`. | Appendix order statistics |
| | `direct_undirect`, `direct_undirec_graph` | FOAF on directed vs. undirected graphs and the corresponding plot. | Appendix order figure (input) |
| `dev/` | `05`, `06`, `07`, `12`, `90`, `91` | Development notebooks: decentralized MF on ML100K, hierarchical data loaders, centralized MF debugging, BPR dataset and decentralized BPR. | Development |

#### `code/ml100k/baselines/`

| Notebook | Method | Setting | Data it reads |
|---|---|---|---|
| `Centralized` | Centralized matrix factorization (CMF); writes `central.csv` for Fig. 3 | Centralized | `dataset/ml100k_{train,test}_seed10.csv` |
| `Centalized Learning` | Centralized MF with a grid search over `n_factors`, `lr`, `weight_decay` | Centralized | `dataset/u.data` |
| `PMF` | Probabilistic matrix factorization (CPMF) | Centralized | `ml-100k.inter` (in this folder) |
| `SVD++` | SVD++ (CSVD++) | Centralized | `u.data` (in this folder) |
| `DMF` | Decentralized MF on a random 2-out graph (uses `src.graphs`) | Decentralized | `dataset/ml100k_{train,test}_seed10.csv` |
| `Gossip Learning` | Gossip learning (GL) with a hyperparameter grid | Decentralized | `code/ml100k/baselines/u.data` |
| `LL` | Local learning: each user trains a private MF model on their own ratings, no communication; writes `ll_ml100k.csv` | Local | `u.data` via `DATA_DIR` |
| `ML100K_FedAvg` | Federated averaging (FedAvg): random client subset per round, server averages all parameters weighted by local data size | Federated | `u.data` via `DATA_DIR` |
| `FCF` | Federated collaborative filtering; also reports HR@10 and NDCG@10 | Federated | `dataset/ml100k_{train,test}.csv` |
| `FedNCF` | Federated neural collaborative filtering | Federated | `dataset/ml100k_{train,test}.csv` |
| `FedGNN` | Federated GNN: two-layer bipartite GNN, item embeddings aggregated by the server, user embeddings stay local | Federated | `u.data` via `DATA_DIR` |
| `RFRec`, `RFRecF` | Regularized federated recommendation and its fair variant | Federated | `dataset/ml100k_{train,test}.csv` |
| `Privacy Preserving Point-of-Interest` | Privacy-preserving POI recommendation baseline | Federated | `u.data` (in this folder) |

`u.data` and `ml-100k.inter` in this folder are copies of the raw MovieLens-100K ratings. The RFRec and RFRecF implementations follow the code of [*Efficient and Robust Regularized Federated Recommendation*](https://arxiv.org/abs/2411.01540) (CIKM 2024).

`LL`, `ML100K_FedAvg` and `FedGNN` were adapted from the H&M versions in `code/hm/`. So far they have only been smoke-tested, so the outputs saved in them are not final results.

### `code/ml1m/`: MovieLens-1M

`(6) 1M-communication-{Random_2_out, Random_5_out, Cycle, Scale_Free}`, `(6) 1M-Random_2_out`, `(6) Centralized`, `(6) DMF`, `(6) Graph Communication`, `(4) Centralized`, `RFRec`, `RFRecF`, `SVD++`, `test`. These repeat the ML100K communication and baseline experiments on MovieLens-1M. They read `dataset/ml-1m_{train,test}.csv`, built by `dataset/MovieLens1Million_Data.ipynb` (the RFRec / SVD++ notebooks read `ml-1m.inter` from their own folder).

### `code/hm/`: H&M Personalized Fashion

All notebooks with the prefix `8` run on the same sampled H&M subset, `hm_subset_train.csv` / `hm_subset_test.csv` (1,200 random users, items with at least 10 purchases), built by `hm-data-subset.ipynb`. The target is the purchase count `bought`. Each notebook splits a validation set off the training file and reports test RMSE (and MAE for most).

| Notebook | Method | Setting |
|---|---|---|
| `8 rs-ML100K-{random_2_out, random_5_out, scale free, cycle}` | FOAF with random-sampling sharing on each of the four graphs (the file names still say ML100K, but they run on H&M) | Decentralized (FOAF) |
| `8_Centralized_MF_HM` | Centralized MF with a grid search; writes `cmf_hm.csv` | Centralized |
| `8_PMF_HM` | Probabilistic matrix factorization | Centralized |
| `8_SVD_HM` | SVD++ | Centralized |
| `8_DMF_HM` | Decentralized MF on a random 2-out graph; writes `dmf_hm.csv` | Decentralized |
| `8_Gossip_Learning_HM` | Gossip learning on a random 2-out graph, with a grid search | Decentralized |
| `8_LL_HM` | Local learning, one private MF model per user; writes `ll_hm.csv` | Local |
| `8_FedAvg_HM` | Federated averaging | Federated |
| `8_FCF_HM` | Federated collaborative filtering; also reports HR@10 and NDCG@10 | Federated |
| `8_FedNCF_HM` | Federated neural collaborative filtering | Federated |
| `8_FedGNN_HM` | Federated GNN | Federated |
| `8_RFRec_HM`, `8 RFRecF_HM` | Regularized federated recommendation and its fair variant | Federated |
| `H&M_Data`, `hm-data-subset`, `hm-data-subset_test` | Copies of the H&M preparation notebooks used for this experiment (they differ slightly from the versions in `dataset/`) | Data |

### `simulation/`: R regression simulations (appendix)

Decentralized linear and logistic regression under homogeneous, heterogeneous and sub-homogeneous coefficients. See [`simulation/README.md`](simulation/README.md) for the script-to-figure map.

---

## Data (`dataset/`)

The `dataset/` folder holds the data-preparation notebooks. The raw data and the generated train/test files are **not** committed (`dataset/*.csv`, `*.data`, `*.inter` and `*.zip` are git-ignored). Download the raw files into `dataset/` and run the preparation notebooks there. They write the CSVs next to themselves, where the experiment notebooks and `src/data_utils.read_in_data` expect them.

### Raw data to download

| Dataset | Source | Files to place in `dataset/` |
|---|---|---|
| MovieLens-100K | <https://grouplens.org/datasets/movielens/100k/> | `u.data` (tab-separated: user, item, rating, timestamp) |
| MovieLens-1M | <https://grouplens.org/datasets/movielens/1m/> | `ml-1m.inter` (the RecBole atomic-file version of the ratings, with the header `user_id:token item_id:token rating:float timestamp:float`) |
| H&M Personalized Fashion | <https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations> | `transactions_train.csv`, `customers.csv`, `articles.csv` |

### Preparation notebooks

| Notebook | Input | What it does | Output |
|---|---|---|---|
| `MovieLens100K_Data.ipynb` | `u.data` | Random 75/25 train/test split of the ratings (`random_state=10`). Drops test ratings whose user or item is not in the training set, then re-indexes users and items from 0 (943 users, 1,628 items). | `ml100k_train_seed10.csv`, `ml100k_test_seed10.csv` |
| `MovieLens_100_user_Data.ipynb` | `ratings.csv` (MovieLens-100K ratings with the header `user_id,item_id,rating,timestamp`) | Samples 100 users at random (`seed=0`), then makes a 75/25 split stratified by user, with the same filtering and re-indexing. | `ml100k_100user_train.csv`, `ml100k_100user_test.csv` |
| `MovieLens1Million_Data.ipynb` | `ml-1m.inter` | The same procedure on MovieLens-1M (`random_state=0`; 6,040 users, 3,664 items). | `ml-1m_train.csv`, `ml-1m_test.csv` |
| `H&M_Data.ipynb` | `transactions_train.csv`, `customers.csv`, `articles.csv` | Maps articles to `product_code`. Keeps the 6 largest product types, customers who bought more than 120 distinct products, and customers from the 5,000 most common postal codes. The last 51 weeks become the validation set and the earlier weeks the training set. Purchases are counted per (customer, product) as `bought`, validation keeps only users and items seen in training, and IDs are re-indexed (1,760 customers, 8,618 products). | `hm_train_df.csv`, `hm_val_df.csv` |
| `hm-data-subset.ipynb` | `hm_train_df.csv`, `hm_val_df.csv` | Builds smaller H&M subsets with 80/20 splits stratified by user (`random_state=1`): the 4,000 most-purchased items; the items bought at least 10 times; and 1,200 randomly sampled users (`seed=1`) restricted to items with at least 10 purchases. | `hm_4000_item_subset_{train,test}.csv`, `hm_2881_item_subset_{train,test}.csv`, `hm_subset_{train,test}.csv` |
| `eda-HM.ipynb` | `hm_train_df.csv` | Quick look at the H&M training data (histogram of `bought`). | none |
| `ml100k-single_user.ipynb` | `ml100k_train.csv`, `ml100k_test.csv` | Sanity check: trains an MF model on one user's ratings only (local learning), looping over the 50 most and the 50 least active users. | none |

In `H&M_Data.ipynb` and `hm-data-subset.ipynb` some `to_csv` lines are commented out. Uncomment them to write the files.

### Files used by the experiments

| File(s) | Used by | Produced by |
|---|---|---|
| `ml100k_train_seed10.csv`, `ml100k_test_seed10.csv` | `(3) Sota`, `(4) communication-Random_*`, `baselines/Centralized`, `baselines/DMF`, `12-centralized`, order and direction notebooks | `MovieLens100K_Data.ipynb` |
| `ml100k_train.csv`, `ml100k_test.csv` | `foaf_main/`, `(4) communication-{Cycle, Scale_Free}`, `(5) decentral communication`, `baselines/{FCF, FedNCF, RFRec, RFRecF}`, `dev/` notebooks, `read_in_data("ML100K")` | Same procedure as `MovieLens100K_Data.ipynb` with `random_state=0` |
| `ml100k_100user_{train,test}.csv` | `read_in_data("ML100K_100")`, `91-bpr-decentralized` | `MovieLens_100_user_Data.ipynb` |
| `u.data` | `baselines/Centalized Learning` (from `dataset/`); the other `baselines/` notebooks use the copy in their own folder | Raw MovieLens-100K file |
| `ml-1m_train.csv`, `ml-1m_test.csv` | `code/ml1m/` notebooks | `MovieLens1Million_Data.ipynb` |
| `hm_train_df.csv`, `hm_val_df.csv` | `hm-data-subset.ipynb`, `read_in_data("HM")` | `H&M_Data.ipynb` |
| `hm_subset_{train,test}.csv` | All `code/hm/8*` notebooks, `read_in_data("HM_SUBSET")` | `hm-data-subset.ipynb` |
| `hm_4000_item_subset_*`, `hm_2881_item_subset_*` | `read_in_data("HM_4000" / "HM_2881")` | `hm-data-subset.ipynb` |

`ml100k_train_all.csv` / `ml100k_test_all.csv` (a 75/25 split without the test-set filtering) may also be in `dataset/`, but no notebook in the repository reads them.

All MovieLens files use the columns `user_id`, `item_id`, `rating`. The H&M files use `customer_id`, `product_code`, `bought` (or `user_id`, `item_id`, `bought` for the subsets). Plotting notebooks (`graph_random2out`, `order_plot`, `direct_undirec_graph`, `graph over method time`) read result tables from `ResultData/`. Copy the CSVs written by the training notebooks there first.

---

## Getting started

```bash
git clone https://github.com/<your-account>/FOAF-Decentralized-Federated-Learning.git
cd FOAF-Decentralized-Federated-Learning
pip install torch numpy pandas scikit-learn networkx matplotlib seaborn tqdm mlflow rich python-dotenv
# optional, for the hyperparameter searches in src/experiments/
pip install "ray[tune]"
jupyter lab
```

Then open any notebook under `code/`. To reproduce Table 1 (FOAF), run `code/ml100k/foaf_main/(2) rs-ML100K-*.ipynb`. For Table 2 and Fig. 3, run the four `code/ml100k/sharing_communication/(4) communication-*.ipynb` notebooks and `code/ml100k/baselines/Centralized.ipynb`, then `graph_random2out.ipynb`. The baselines in Table 1 are the notebooks in `code/ml100k/baselines/`, and the H&M results come from `code/hm/`.

The MLflow scripts can also be run from the command line at the repository root, for example `python -m src.experiments.decentralized_mf --help`.

The R simulations need R with `dplyr`, `tidyr`, `ggplot2`, `patchwork`, `igraph`, `ggraph` and `tidygraph`; see `simulation/README.md`.

---

## Known gaps

- Many notebooks in `code/hm/` and the new `LL`, `ML100K_FedAvg` and `FedGNN` notebooks in `code/ml100k/baselines/` set an absolute data path at the top (`SAMPLED_DATA_DIR` / `DATA_DIR`), and some `code/hm/` notebooks `chdir` to an absolute repository path. Change these to your own paths before running.
- `code/hm/8_FedGNN_HM.ipynb` looks degenerate: validation RMSE stays at 11.09 from the first rounds on, and test RMSE is 11.10. `code/hm/8_RFRec_HM.ipynb` also ends far above the other baselines (test RMSE 9.05). Both need checking before their numbers are used.
- `code/ml100k/baselines/{LL, ML100K_FedAvg, FedGNN}` have only been smoke-tested; their saved outputs are not final results.
- The `dmf` curve in Fig. 3 (`graph_random2out`) came from a DMF notebook with communication logging that is no longer in `code/` (it writes `dmf.csv`). It is still in the git history as `code/ml100k/baselines/(5) DMF_modified_communication.ipynb`; the current `baselines/DMF` reports test RMSE only.
- A few notebooks depend on files that are not in the repository (`cent-mf-ml100k.pth`, `ResultData/` tables).
- `ml100k_train.csv` / `ml100k_test.csv` (seed 0) have no preparation notebook of their own; `MovieLens100K_Data.ipynb` with `random_state=0` reproduces the procedure.
