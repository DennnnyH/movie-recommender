# Evaluation

Three functions score a fitted model. They answer different questions, and a model can look good on one and poor on another.

| Function | Question | What it calls |
| --- | --- | --- |
| `rating_metrics` | How close are predicted ratings to the hidden ones? | `predict` |
| `ranking_metrics` | Do the top 10 movies include ones the user actually liked? | `score_user` |
| `latency_metrics` | How long does one recommendation take? | a recommend function |

Rating error uses `predict`. Ranking uses `score_user`. That split is why a popularity prior can change Precision and NDCG without changing RMSE, as long as `predict` does not add the prior.

The hidden ratings come from `split_data`: a fraction of users are test users, and a fraction of each of their ratings is held out. Everything else stays in training. Metrics below are computed only on that held-out slice.

## Rating metrics

`rating_metrics(model, test)` predicts a rating for every row in the test table and compares it to the true rating.

- **RMSE** is the square root of the mean squared error. Large misses count more than small ones. This is the number to compare against the global mean (always guess the average) and the bias model.
- **MAE** is the mean absolute error, in rating points. An MAE of 0.6 means the typical prediction is about 0.6 stars off.

Both are averages over held-out pairs, not over users. A user with many hidden ratings contributes more rows.

## Ranking metrics

`ranking_metrics` asks whether the top \(k\) movies (10 by default) would have been worth showing. A hidden movie counts as relevant only if its true rating is at least 4.0. Users with no hidden rating that high are skipped, because they have nothing the metric can call a hit.

For each remaining user, up to 5,000 of them:

1. `score_user` scores every movie.
2. Movies that fail `eligible_items` are set to \(-\infty\). That mask is how a minimum rating count keeps one-off titles out of the list.
3. Movies the user already rated in training are also set to \(-\infty\). Their columns come from the training CSR row: `indices[indptr[u]:indptr[u+1]]`. Recommending a movie the user has already rated is not a hit.
4. `argpartition` takes the top \(k\) in linear time, then those \(k\) are sorted by score.

Per user:

- **Precision@k** is hits divided by \(k\). With only a few hidden relevant movies out of tens of thousands of candidates, this stays small even for a useful model. 0.15 means about 1.5 of the 10 titles were in the hidden liked set.
- **Recall@k** is hits divided by how many relevant movies that user had hidden. It answers "what fraction of the movies we know they liked did we surface?"
- **Hit rate@k** is 1 if any of the top \(k\) was relevant, otherwise 0. Averaged over users, it is the fraction of users who got at least one liked movie.
- **NDCG@k** uses the same hits but discounts them by rank. The weight at position \(i\) (1-based) is \(1 / \log_2(i+1)\), so the first slot counts more than the tenth. The score should be divided by the ideal: the sum of the same discounts if every relevant movie had been placed at the top. A hit in position 1 then scores higher than a hit in position 10. Precision does not make that distinction.
- **Coverage** is the number of distinct movies that appeared in any user's top \(k\), divided by the number of eligible movies. The popularity list and the bias model concentrate on a small set, so their coverage stays low. A higher number means different users are getting different movies.

The return value is the mean of those per-user numbers, plus coverage.

Two lines in the notebook change what the printed table means:

- The `return` sits inside the user loop, so the averages are taken after the first user only. It belongs after the loop, once every sampled user has been appended.
- NDCG divides by the ideal discount vector (`ideal`) instead of by `ideal.sum()`. Dividing a scalar by that vector does not produce a score in \([0, 1]\). That is why the results table shows NDCG values well above 1. Divide by the sum of the ideal discounts.

## Latency

`latency_metrics` times a recommend function on a random sample of up to 1,000 users and reports milliseconds.

- **Mean** is the average call time.
- **90th percentile** (`top 90% ms`) is the time 90% of those calls finished within. A low mean with a high percentile means most requests are fast and a few are slow.

The sample is drawn with replacement from the user ids passed in. The clock wraps only the recommend call, using `time.perf_counter`.

In the notebook, `* 1000` is applied to the result of `list.append`, which is `None`, instead of to the elapsed seconds. The recorded times stay in seconds, and that line raises `TypeError` before the percentile is computed. Multiply the elapsed time by 1000, then append it.

## How to read a results row

- Global mean should be the worst RMSE. The bias model should close most of that gap. Matrix factorization should close the rest. If factorization does not beat the bias model on RMSE, the latent factors are not helping rating prediction.
- The bias model can still lose on Precision, hit rate, NDCG, and coverage. Its top 10 barely changes across users. Popularity is the ranking bar a personalized list has to clear.
- Compare ranking numbers only at the same \(k\), the same relevance threshold, and the same eligibility mask. Changing the threshold from 4.0 to 4.5 shrinks the relevant set and moves every ranking number.
- Ranking numbers in the current table are from a single sampled user, and NDCG is not on the 0–1 scale, until the two bugs above are fixed.
- Latency is separate from accuracy. It is there to check that a top-10 request stays cheap after the model is already trained.
