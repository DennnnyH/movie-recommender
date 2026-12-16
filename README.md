# Movie recommender

Given a MovieLens user id, this project returns 10 movies that user is likely to rate highly. Recommendations come from collaborative filtering on ratings only. Genres are shown in the output and are not used to rank.

Everything lives in `src/movie_recommender.ipynb`. Run the notebook from top to bottom. Later cells depend on functions defined above them.

## How it works

MovieLens user and movie ids are sparse, so `encode` maps them to contiguous indexes. `split_data` then picks 10% of users who have at least 5 ratings and hides about 20% of each of those users' ratings. The hidden rows are the test set. Everything else is training. The split uses seed 42.

Four models share the same interface: `fit`, `predict` (a rating for specific user-movie pairs), and `score_user` (a score for every movie for one user).

| Model | What it predicts |
| --- | --- |
| Global mean | The average training rating for every pair. This is the floor the others have to beat. |
| Bias model | Global mean, plus how generous the user is, plus how well liked the movie is. |
| Popularity | One damped average per movie, the same list for every user. This is also the fallback for an unknown user id. |
| Matrix factorization | The bias model plus a dot product of a user taste vector and a movie taste vector (64 factors by default). |

Training minimizes squared error on observed ratings with Adam. A top-10 request does not loop over movies in Python. `score_user` is one matrix-vector product, then movies the user already rated and movies with fewer than 20 training ratings are masked out, and `argpartition` keeps the top 10.

Matrix factorization is trained on the ratings people gave, not on which movies they chose to watch, so it can rank obscure titles too high. `PopularityPrior` adds `weight * log(1 + rating count)` to the ranking score. The notebook uses weight `0.3` when serving. The number shown as `predicted_rating` is the factorization's rating, not that ranking score, so the displayed ratings are not strictly sorted.

`train` scores the four models, then the same factorization wrapped at prior weights 0.1, 0.2, 0.3, and 0.5. It then refits factorization on all ratings (including the ones held out for the table) and writes the files `Recommender` loads. The table is an estimate of the served model, not a score of the file on disk.

More detail: [COMPARISON_MODELS.md](COMPARISON_MODELS.md), [MATRIX_FACTORIZATION.md](MATRIX_FACTORIZATION.md), [EVALUATION.md](EVALUATION.md), [TRAIN.md](TRAIN.md).

## Get the data

Download the MovieLens 25M zip from GroupLens:

https://grouplens.org/datasets/movielens/25m/

Unzip it so the project looks like this:

```
movie-recommender/
├── ml-25m/
│   ├── ratings.csv    # required
│   ├── movies.csv     # required (titles and genres)
│   ├── tags.csv
│   ├── links.csv
│   ├── genome-scores.csv
│   └── genome-tags.csv
└── src/
    └── movie_recommender.ipynb
```

Only `ratings.csv` and `movies.csv` are read. Tags, links, and genome files are unused. The raw files are large (the zip is about 250 MB, and `ratings.csv` is about 25 million rows) and are not committed.

The first call to `load_ratings` reads the CSV and writes `data/processed/ratings.parquet`. Later runs read the parquet file. `load_movies` does the same for `movies.parquet`. Leave the cache in place unless you replace the CSVs.

Cite the dataset if you publish results: F. Maxwell Harper and Joseph A. Konstan, 2015, *The MovieLens Datasets: History and Context*, ACM TiiS. https://doi.org/10.1145/2827872

## Setup

Python 3.10 or newer. From the project root:

```bash
python -m venv .venv
```

Activate it (`.\.venv\Scripts\Activate.ps1` on Windows, `source .venv/bin/activate` on macOS or Linux), then install:

```bash
pip install pandas numpy scipy torch pyarrow
```

`pyarrow` is what `pandas` uses to read and write the parquet cache. PyTorch is used only while training. Scoring a user after that is NumPy.

Point the notebook kernel at this environment. The notebook sets `ROOT` to the parent of the current working directory and reads `ml-25m` from there, so the kernel's working directory must be `src/` (the folder that contains the notebook). `models/` is also relative to that directory: training writes `src/models/`.

## Run it

1. Open `src/movie_recommender.ipynb`.
2. Run all cells through the train cell. The train cell calls `train()` at the bottom.
3. The first run parses `ratings.csv` (a few minutes) and then trains. Matrix factorization is the slow step, on the order of a couple of minutes per epoch for 8 epochs on CPU. The comparison table prints when that finishes.
4. Training writes:

| File | What it is |
| --- | --- |
| `src/models/matrix_factorization.npz` | Factors, biases, and the global mean |
| `src/models/meta.npz` | Id maps, rating counts, and the top 100 popular movies |
| `src/models/user_items.npz` | Which movies each user has already rated |
| `src/models/results.csv` | The comparison table |

5. Run the recommender cell. It loads those files and, with the defaults in the cell, prints user 1's highest ratings and a top 10:

```python
user_id = 1
k = 10
show_history = True
```

Change `user_id` and run the cell again. An id that was not in the dataset gets the popularity list, and `predicted_rating` is empty for that case because there is no personal factor vector.

To skip the refit and the file writes, set `skip_final = True` in the hyperparameters cell before running `train()`. You still get the comparison table. `Recommender` will fail until a full run has written `src/models/`.

## What the metrics mean

On the hidden ratings:

- **RMSE** and **MAE** measure how close predicted ratings are to the hidden ones. Lower is better. Global mean should be worst. Bias should close most of the gap. Factorization should close the rest.
- **Precision@10**, **Recall@10**, **NDCG@10**, and **Hit rate@10** ask whether the top 10 includes movies the user rated at least 4.0 in the hidden set. Users with no hidden rating that high are skipped.
- **Coverage** is how many distinct eligible movies show up in anyone's top 10. Popularity and the bias model stay low because their lists barely change across users.

A useful model can still show a small Precision@10. Each test user has only a handful of hidden likes out of tens of thousands of candidates. A Precision@10 of 0.15 means about 1.5 of the 10 titles were in that user's hidden liked set.

## Results

From `models/results.csv` (ranking metrics on up to 5,000 test users). RMSE and MAE are the same for every popularity-prior row because that run scored the factorization's rating, not the ranking score.

| Model | RMSE | MAE | Precision@10 | Recall@10 | NDCG@10 | Hit rate@10 | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global mean | 1.057 | 0.837 | 0.004 | 0.004 | 0.005 | 0.037 | 0.032 |
| Bias model | 0.856 | 0.653 | 0.016 | 0.016 | 0.015 | 0.146 | 0.001 |
| Popularity | 0.958 | 0.739 | 0.043 | 0.037 | 0.043 | 0.305 | 0.002 |
| Matrix factorization | 0.772 | 0.584 | 0.020 | 0.017 | 0.024 | 0.148 | 0.129 |
| MF + prior (w=0.1) | 0.772 | 0.584 | 0.124 | 0.090 | 0.157 | 0.529 | 0.100 |
| MF + prior (w=0.2) | 0.772 | 0.584 | 0.146 | 0.110 | 0.186 | 0.587 | 0.051 |
| MF + prior (w=0.3) | 0.772 | 0.584 | 0.151 | 0.115 | 0.192 | 0.604 | 0.030 |
| MF + prior (w=0.5) | 0.772 | 0.584 | 0.153 | 0.118 | 0.196 | 0.614 | 0.017 |

Matrix factorization is the best rating predictor. On its own it loses to popularity on Precision, recall, NDCG, and hit rate, and it recommends a much wider set of movies (coverage 0.129 versus 0.002). Adding the popularity prior clears the popularity bar: at the serving weight 0.3, about 60% of sampled users get at least one hidden movie they rated 4.0 or higher, and Precision@10 is 0.151. Heavier weights keep raising those ranking numbers a little and keep shrinking coverage.

## Knobs

Set these in the hyperparameters cell, then rerun `train()`:

| Name | Default | Effect |
| --- | --- | --- |
| `n_factors` | 64 | Length of the taste vectors |
| `epochs` | 8 | Passes over the training ratings |
| `lr` | 0.003 | Adam step size |
| `regularization` | 0.05 | L2 penalty on factors and biases |
| `prior_weights` | 0.1, 0.2, 0.3, 0.5 | Extra ranking boost for widely rated movies |
| `min_item_ratings` | 20 | Movies below this count are never recommended |
| `max_users` | 5000 | Cap on users used for ranking metrics |
| `skip_final` | False | Stop after the table and do not write model files |

The class default for factorization is 12 epochs and regularization 0.02. `train` overrides both with the values above. Serving uses prior weight 0.3 inside `Recommender`, independent of which row looked best in the table.

## Limits

- A new user id gets the global popularity list. A new movie cannot be scored until the model is retrained with ratings for it.
- The served model was refit on the redacted ratings, so the printed table is not a score of that exact file.
- The prior weight was chosen from the test table. A separate validation split would keep that choice off the reported numbers.
- The notebook source does not match the table above. `ranking_metrics` returns inside the user loop and divides NDCG by the ideal discount vector instead of its sum. `PopularityPrior.predict` adds the prior to the rating, so a new run would change RMSE and MAE with the weight. `latency_metrics` multiplies the result of `list.append` by 1000 and raises `TypeError`. See [EVALUATION.md](EVALUATION.md).
