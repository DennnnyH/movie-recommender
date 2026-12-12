# Train

`train` fits the comparison models, scores them on the redacted ratings, then refits matrix factorization on every rating and writes the files the recommender loads. The knobs live in the cell above the function: 64 factors, 8 epochs, learning rate `3e-3`, regularization `0.05`, prior weights `0.1, 0.2, 0.3, 0.5`, and a minimum of 20 training ratings before a movie can be recommended. `skip_final` stops after the comparison table.

Two helpers sit in front of it. `arrays` pulls user index, movie index, and rating out of a frame. `user_item_matrix` builds a CSR of those ratings so ranking can mask movies a user has already rated.

## What `train` does

1. `encode(load_ratings())` maps raw user and movie ids to dense indexes and returns the ratings frame.
2. `split_data` holds out about 20% of the ratings from 10% of users who have at least 5 ratings. Those rows are the test set. Every other row is training.
3. It builds the training CSR and a boolean mask of movies with at least 20 training ratings. Movies that fail the mask are ineligible for the top 10.
4. It fits, in order, global mean, bias model, popularity, and matrix factorization. Each call uses only the training rows. After each fit it records RMSE, MAE, the ranking metrics, and wall-clock train time.
5. It wraps the fitted factorization in `PopularityPrior` at each prior weight and scores those wrappers the same way. Nothing is retrained. The recorded train time is copied from the factorization row.
6. It prints the comparison table. If `skip_final` is set, it returns that table and does not write files.
7. Otherwise it fits a new factorization on **all** ratings, including the ones that were hidden for evaluation, and saves it.

The evaluated model and the served model are not the same object. They share hyperparameters. The served model has seen the redacted ratings, so the table is a close estimate of it, not a score of the file on disk.

## What gets saved

| File | Contents |
| --- | --- |
| `models/matrix_factorization.npz` | Factors, biases, and global mean of the refit model |
| `models/meta.npz` | User and movie id maps, rating counts on all data, and the top 100 popularity indexes |
| `models/user_items.npz` | CSR of every rating, used to hide movies the user has already rated |
| `models/results.csv` | The comparison table |

The top 100 list is the popularity model's damped score, with movies under 20 ratings set to \(-\infty\) before the argsort. That list is the cold-start fallback: a user id that was not in the data has no factor row, so recommend serves this list instead.

## How to read the table

- Global mean should have the worst RMSE. Bias should close most of the gap. Factorization should close the rest. If it does not beat the bias model on RMSE, the latent factors are not helping rating prediction.
- Bias and popularity can still win or lose on ranking. Their top 10 barely changes across users, so coverage stays low. The prior weights exist to see whether adding \(\log(1 + \text{count})\) moves Precision, hit rate, and NDCG without another training run.
- Prior rows should share the factorization's RMSE and MAE. Ranking is allowed to change with the weight; rating error is not, as long as `predict` returns the factorization's rating unchanged.

In the notebook, `PopularityPrior.predict` adds the prior to the predicted rating. RMSE and MAE then climb with the weight, which is the run printed under the train cell. The docstring on the class says predictions are left unchanged. `predict` should pass through `self.model.predict` and leave the prior on `score_user` only.

Ranking numbers in that same run are also from the first sampled user only, because `ranking_metrics` returns inside its user loop. The table is not a comparison across users until that return sits after the loop. See `EVALUATION.md`.

The prior weight used at serve time (`0.3` on `Recommender`) was chosen from this test table. A separate validation split would keep that choice off the numbers you report.
