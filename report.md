# Movie Recommender System on MovieLens 25M

**Author:** [Your Name] ([Student ID])
**Course:** [Course Code and Name], [Instructor], [Semester / Date]

## 0. Abstract

This project builds a personalized movie recommender trained on the MovieLens 25M dataset (25,000,095 ratings from 162,541 users on 59,047 movies). Using Python, NumPy, pandas, SciPy and PyTorch, I implemented three baselines (global mean, regularized user/movie bias model, damped popularity) and a biased matrix factorization (MF) model with 64 latent factors trained by Adam. A popularity prior was added at ranking time to counter MF's bias toward rarely rated movies. Models were evaluated on ratings held out from 15,457 test users. The bias model reached the best RMSE (0.8587), with MF close behind (0.8866). Ranking metrics were found to be invalid because of an evaluation bug, which I analyze and describe how to fix. The final MF model serves top-N recommendations with a popularity fallback for unseen users.

## 1. Introduction & Problem Statement

**Objective.** Given a user's past movie ratings, recommend a ranked list of movies that the user has not yet seen and is likely to enjoy.

**Task.** This is a collaborative filtering problem with two related sub-tasks:

1. **Rating prediction:** estimate the rating a user would give a specific movie (measured by RMSE and MAE).
2. **Top-N ranking:** order all candidate movies for a user and return the best k (measured by Precision, Recall, NDCG, HitRate and Coverage at k=10).

**Solution overview.** The pipeline loads and caches the raw ratings, encodes IDs into contiguous indices, holds out part of the ratings of a sample of users, and trains four models of increasing sophistication. The best latent-factor model is refit on all data and saved to disk. A `Recommender` class loads the saved parameters, scores every movie for a user with one matrix-vector product, removes ineligible and already-rated movies, and returns the top k titles with genres and predicted ratings. Unknown users receive a precomputed list of popular movies (cold-start fallback).

## 2. Data and Technology Stack

### 2.1 Dataset

The project uses **MovieLens 25M (ml-25m)** from GroupLens.

| Property | Value |
|---|---|
| Ratings | 25,000,095 |
| Users (with at least one rating) | 162,541 |
| Movies (with at least one rating) | 59,047 |
| Rating scale | 0.5 to 5.0 in half-star steps |
| Matrix density | about 0.26% (25.0M of about 9.6 billion possible cells), so about 99.74% sparse |

Key files and fields:

- `ratings.csv`: `userId`, `movieId`, `rating`, `timestamp`.
- `movies.csv`: `movieId`, `title` (with release year), `genres` (pipe-separated, e.g. `Crime|Drama`).

Only `ratings.csv` and `movies.csv` are used. Tags, genome scores and timestamps are not used by the current models.

### 2.2 Tools and libraries

| Tool | Role in the project |
|---|---|
| **pandas** | Loading CSV/Parquet, group-by counts, joining movie metadata for display. |
| **NumPy** | Vectorized math: `bincount` for bias estimation, `argpartition`/`argsort` for top-k, array indexing for scoring. |
| **SciPy (`scipy.sparse`)** | CSR user-item matrix used to look up which movies each user has already rated in O(1) per user. |
| **PyTorch** | Autograd and the Adam optimizer for training the matrix factorization model. |
| **Parquet (pyarrow)** | Columnar cache so the 25M-row CSV is parsed only once. |
| **Jupyter** | Development and experimentation environment. |

The assignment template mentions vector search libraries and NLP/CV models. This project does not use any of those. Retrieval is **exact (brute-force) dot-product scoring** over all 59,047 movies, which is fast enough at this scale. Approximate nearest-neighbor search (e.g. FAISS) is discussed as future work in Section 4.5.

## 3. System Design & Implementation

The data flows through the following stages:

`ratings.csv / movies.csv` → **load and cache (Parquet)** → **ID encoding** → **user-based hold-out split** → **sparse matrix + eligibility mask** → **model training** → **evaluation** → **refit on all data and save** → **Recommender (query-time ranking)** → **top-k result table**

### 3.1 Data loading and caching

**Why:** parsing a 25M-row CSV on every run is slow and wastes iteration time.
**What:** `load_ratings()` and `load_movies()` check for a Parquet file under `data/processed/`. If present it is read directly; otherwise the CSV is read once and the Parquet cache is written.
**Implementation:** the cache check uses `pathlib.Path.exists()`. After caching, the full dataset loads in about 2.5 s in the run recorded in the notebook (including ID encoding).

### 3.2 ID encoding

**Why:** raw `userId` and `movieId` values are not contiguous (many movie IDs are unused), but embedding tables and bias vectors need dense row indices from 0 to N-1.
**What:** `encode()` maps each raw ID to a contiguous index.
**Implementation:** `np.unique(..., return_inverse=True)` returns both the sorted array of unique IDs (kept so indices can be mapped back to real IDs at recommendation time) and the per-row index. The indices are added as `user_index` and `movie_index` columns.

### 3.3 Train/test split with redaction

**Why:** to measure how well the model predicts ratings it has never seen, while still giving each test user some training history to learn from.
**What:** `split_data()` samples 10% of eligible users (those with at least 5 ratings) as test users and removes a random 20% of **only those users'** ratings into a test set. All other ratings, plus the remaining 80% of test users' ratings, stay in training.
**Implementation:** a seeded NumPy generator (`seed=42`) makes the split reproducible. A boolean mask `is_test_user & (random < 0.2)` marks redacted rows.
Result: **24,510,587 training ratings** and **489,508 test ratings from 15,457 users**.

Note: `rng.choice` was called without `replace=False`, so some users were drawn more than once. About 16,254 draws produced 15,457 unique users, which is exactly what the output shows. This is harmless for a random sample but means the actual test fraction is slightly below 10%.

### 3.4 Sparse matrix and candidate filtering

**Why:** the ranking step must never recommend a movie the user already rated, and very rarely rated movies give unreliable scores.
**What:** a CSR matrix `user_item_matrix` stores each user's rated movies. A boolean `eligible_items` mask keeps only movies with at least `min_item_ratings = 20` training ratings.
**Implementation:** `sp.csr_matrix((ratings, (user_idx, movie_idx)))`. For a user `u`, the already-rated movies are `indices[indptr[u]:indptr[u+1]]`, which are set to `-inf` before ranking.

### 3.5 Models

All models share one interface: `fit(...)`, `predict(users, movies)` for rating prediction, and `score_user(user)` returning one score per movie for ranking.

**(a) Global mean.** Predicts the average rating for everything. It is the floor any useful model must beat.

**(b) Bias model.** Predicts `mean + user_bias + movie_bias`, which captures that some users rate generously and some movies are generally liked. Biases are estimated by alternating closed-form updates (5 iterations) using `np.bincount`, with shrinkage: `bias = sum(residuals) / (count + lambda)`, where `lambda_user = 10` and `lambda_item = 25`. Shrinkage pulls users and movies with few ratings toward zero. Predictions are clipped to [0.5, 5.0].

**(c) Popularity.** Ranks movies by a damped mean rating `(sum + 50 * global_mean) / (count + 50)`, so a movie with three 5-star ratings does not outrank a classic with thousands of ratings. This is the same ranking for every user and also supplies the cold-start list.

**(d) Biased matrix factorization.** The core model:

`r_hat(u, i) = mu + b_u + b_i + p_u · q_i`

where `p_u` and `q_i` are 64-dimensional latent vectors for user and movie. The dot product captures taste patterns that biases cannot (e.g. a user who likes slow European dramas).

Training details:

- Ratings are centered by subtracting the global mean.
- Parameters: user and movie factor tables initialized from N(0, 0.01²), plus bias vectors initialized to zero.
- Optimizer: Adam, learning rate 3e-3, mini-batches of 65,536 shuffled ratings, 8 epochs.
- Loss: mean squared error plus an L2 penalty computed on the factors and biases of the rows present in each batch (so only touched parameters are regularized).
- Training took about 13 to 14 s per epoch on CPU (109 s total). Training RMSE fell from 0.9467 (epoch 1) to 0.8825 (epoch 8) and was nearly flat after epoch 5.

**(e) Popularity prior.** Explicit-rating MF knows nothing about which movies people choose to watch, so it tends to over-score obscure movies with a few enthusiastic ratings. The wrapper `PopularityPrior` ranks by `predicted_rating + w * log(1 + rating_count)`. The logarithm compresses the effect so a movie with 100,000 ratings is not 100 times more favored than one with 1,000. Weights 0.1, 0.2, 0.3 and 0.5 were tried.

### 3.6 Evaluation

- **Rating metrics:** RMSE and MAE of `predict()` against the held-out ratings.
- **Ranking metrics:** for test users, a movie is *relevant* if the held-out rating is at least 4.0. The model's top 10 (excluding ineligible and already-rated movies) is compared with the relevant set to compute Precision@10, Recall@10, NDCG@10 (using `1/log2(rank+1)` discounts), HitRate@10 and catalog Coverage.
- **Latency:** a helper times `recommend()` per user and reports the mean and 90th percentile.

### 3.7 Final fit, persistence and serving

**Why:** the evaluation models were trained without the held-out ratings; the served model should use every rating.
**What:** MF is refit on all 25M ratings and saved as `matrix_factorization.npz`. Metadata (`user_ids`, `movie_ids`, `item_counts`, top-100 popular movies) goes to `meta.npz`, the rating matrix to `user_items.npz`, and the evaluation table to `results.csv`.
**Query path (`Recommender.recommend`):**

1. Map the raw `user_id` to its model index. If the user is unknown, return the stored popular list.
2. Compute `score_user`: `mean + b_u + b_i + Q · p_u` for all 59,047 movies, plus the popularity prior (weight 0.3).
3. Set scores to `-inf` for ineligible movies (fewer than 20 ratings) and movies the user already rated.
4. Use `np.argpartition` to find the top k in O(n), then sort only those k.
5. Map indices back to raw movie IDs, join titles and genres from `movies`, and show the **MF-predicted rating** (not the prior-boosted ranking score) to the user.

## 4. Results and Analysis

### 4.1 Reported results (single run, seed 42)

| Model | RMSE | MAE | Train time |
|---|---|---|---|
| Global mean | 1.0645 | 0.8434 | 0.01 s |
| Bias model | **0.8587** | **0.6551** | 2.0 s |
| Popularity (damped mean) | 0.9634 | 0.7443 | 0.2 s |
| Matrix factorization (64 factors) | 0.8866 | 0.6889 | 109 s |
| MF + popularity prior (0.1 / 0.2 / 0.3 / 0.5) | 1.25 / 1.97 / 2.80 / 4.52 | 0.97 / 1.75 / 2.62 / 4.36 | same as MF |

### 4.2 Rating prediction analysis

- Every personalized model beats the global mean (RMSE 1.0645), confirming that user and movie effects are real signal.
- The **bias model is the best on RMSE (0.8587)**, about 19% below the global mean, and MF is slightly worse (0.8866). Training RMSE for MF (0.8825) is close to its test RMSE, so MF is not overfitting; it is **under-using its latent factors**. A likely cause is the regularization term: in the implementation, only the user-factor term is multiplied by `regularization` (0.05), while the movie-factor and bias terms are added with weight 1.0 because of operator grouping. That shrinks movie factors and biases heavily, so MF behaves like a weakly tuned bias model. This is a hypothesis consistent with the numbers; it has not yet been verified by a re-run.
- The popularity prior rows show very large RMSE (up to 4.52) because `PopularityPrior.predict()` adds the prior to the rating prediction, even though the class docstring says rating predictions should be unchanged. Those RMSE values therefore do **not** measure rating accuracy; they only reflect the size of the added offset. The prior is meant for ranking only.

### 4.3 Ranking metrics: why they cannot be trusted

The ranking columns in the notebook's output table (Precision@10 of 0.0 to 0.5, HitRate of 0 or 1, Coverage 0.0005, NDCG above 1) are **not valid results**. Three defects in the evaluation code explain this:

1. The `return {...}` statement in `ranking_metrics` is indented inside the `for user in users` loop, so the function returns after evaluating **only the first user**. This is why Precision is always a multiple of 0.1, HitRate is exactly 0 or 1, and Coverage is 0.0005 (about 10 distinct movies out of roughly 20,000 eligible ones).
2. NDCG divides by `ideal`, which is an array of discounts rather than their sum. This produces values above 1, which is impossible for a normalized metric. It should be `ideal.sum()`.
3. `latency_metrics` calls `times.append(...) * 1000`, which multiplies `None` by an integer and raises an error. The conversion to milliseconds must be applied inside `append(...)`. As a result, no latency numbers were collected.

Because of (1), I do not draw conclusions about which model ranks best from the table. The only defensible qualitative observation is that the plain MF model scored zero on the single evaluated user while popularity-based scoring scored higher, which is consistent with the known weakness of pure rating-based MF for top-N ranking.

### 4.4 Qualitative check

For user 1, whose top-rated films include *The Seventh Seal*, *Three Colors: Blue* and *Requiem for a Dream*, the system recommends *The Shawshank Redemption*, *The Godfather*, *Schindler's List*, *The Matrix* and similar blockbusters (predicted ratings 3.8 to 4.0). The outputs are high-quality films that the user has not rated, but they are mainstream choices that do not clearly reflect this user's art-house taste. With prior weight 0.3, the `log(1 + count)` term likely dominates the personalized part of the score. This is a **popularity-bias / diversity** trade-off: good for safety and hit rate, weaker for personalization and discovery.

### 4.5 How to improve

1. Fix the three evaluation bugs and rerun, evaluating all (or at least 5,000) test users. Report the full table of Precision, Recall, NDCG, HitRate and Coverage, plus real latency.
2. Fix the regularization grouping (`reg * (p_u² + q_i² + b_u² + b_i²)`) and tune `n_factors`, `regularization` and `lr` on a validation split, not on the test set.
3. Make `PopularityPrior.predict()` return the unmodified rating prediction, and apply the prior only inside `score_user`.
4. Select the prior weight by NDCG@10 and Coverage on valid ranking evaluation, rather than choosing 0.3 a priori.
5. Use implicit-feedback methods (ALS or BPR on "user rated this movie") or a two-tower retrieval model, which are trained for ranking rather than rating accuracy. If the catalog grows, approximate nearest-neighbor search (FAISS or HNSW) could replace brute-force scoring.
6. Add content features (genres, tags, genome) to improve cold-start and diversity, and use time-based splits to avoid leakage from future ratings.

## 5. Optimization to the System

**Efficiency (worked):**

- **Parquet caching** removes repeated CSV parsing; the full 25M-row dataset plus encoding loads in about 2.5 s.
- **Vectorized bias estimation** with `np.bincount` fits the bias model in about 2 s on 24.5M ratings instead of looping over users and movies.
- **Mini-batch Adam with large batches (65,536)** and gather-based indexing keeps MF training to roughly 13 to 14 s per epoch on CPU.
- **Early stopping by inspection:** the default configuration used 12 epochs, but the training curve flattened by epoch 5 to 6 (0.8830 to 0.8825), so the run used 8 epochs, saving about a third of the training time with negligible change.
- **`argpartition` for top-k** avoids sorting all 59,047 scores per user.
- **float32 storage** halves memory for factors and biases.
- **Candidate filtering** (at least 20 ratings) both removes noisy items and reduces the number of items competing in the ranking.

**Quality (mixed or failed):**

- **Shrinkage in the bias model** (`lambda_user=10`, `lambda_item=25`) is the most effective quality technique here and produced the best RMSE.
- **Damped popularity** improved over the raw average by preventing low-count movies from reaching the top; it is also used as the cold-start list.
- **Increasing regularization from 0.02 to 0.05** for MF was tried as a configuration change; given the grouping issue in the penalty term, its effect cannot be interpreted cleanly.
- **Popularity prior sweep (0.1 to 0.5)** was intended to fix MF's tendency to surface obscure movies. Its effect on ranking could not be measured because of the evaluation bug, and its effect on RMSE was destructive when applied inside `predict()`. I treat this attempt as **unsuccessful so far**. The chosen weight of 0.3 is a judgment call based on the qualitative output, not on valid metrics.
- **Latent-factor MF did not beat the bias model on RMSE.** I did not achieve the expected gain from personalization, which I attribute to the regularization issue described in Section 4.2.

## 6. Learning and Challenges

### 6.1 What I learned

- How collaborative filtering works end to end: from encoding IDs and building sparse structures, to training latent-factor models and serving recommendations.
- Why simple baselines matter: a well-regularized bias model is hard to beat on RMSE and gave a realistic yardstick for MF.
- Rating accuracy and ranking quality are different objectives. A model that predicts ratings well can still produce a poor top-N list, and a popularity prior shifts the trade-off between accuracy, relevance and diversity.
- Practical engineering on large data: columnar caching, vectorized NumPy, sparse CSR lookups, mini-batch training and O(n) top-k selection.
- Evaluation design: choosing a split that keeps training history for test users, defining relevance (rating at least 4.0) and excluding already-seen items.

### 6.2 Challenges

- **Scale:** 25M ratings required vectorized code and careful memory use; naive per-row Python loops were not an option.
- **Cold start:** users and items without history cannot be scored by MF; a popularity fallback was needed.
- **Popularity bias:** pure MF over-ranks niche movies, while the prior pushes the system toward blockbusters, as the user-1 example shows.
- **Evaluation correctness:** subtle bugs (a misplaced `return`, an array used instead of a scalar in NDCG, a misplaced multiplication in the latency timer) silently produced plausible-looking but meaningless numbers. The main lesson is to sanity-check metrics: NDCG above 1, Coverage of 0.0005 and perfectly round precision values were all warning signs that should be investigated before interpreting results.
- **Hyperparameter tuning:** with about two minutes per MF run, a systematic search over factors, learning rate and regularization needs a separate validation split, which was not completed.
- **Notebook-to-script structure:** code originally written as modules (`src.train`) was merged into one notebook, with global configuration variables and a movie cache that drops the `movieId` index (`to_parquet(index=False)` after `set_index`), which requires the extra `set_index` check in `Recommender`.

### 6.3 Next steps

Fix the evaluation functions, rerun the full comparison, tune MF on a validation split, evaluate an implicit-feedback model, and consider FAISS or HNSW for approximate retrieval if the catalog or latency requirements grow.
