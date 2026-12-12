# Comparison Models

The recommender’s main model is biased matrix factorization: a user’s predicted rating is the global mean, plus a user bias, plus a movie bias, plus a match between learned taste vectors. The three models below are simpler. They are trained and scored with the same interface (`fit`, `predict`, `score_user`) so the results table shows what the extra latent factors actually buy.

They answer three different questions:

| Model | Question it answers | Personalized? |
| --- | --- | --- |
| Global mean | What does a rating look like if we know nothing about the user or the movie? | No |
| Bias model | How much of the rating is just “this user rates high” and “this movie is well liked”? | Weakly |
| Popularity | Which movies should we show when we cannot use a user’s history? | No |

## Global mean

Every prediction is the average rating in the training set (about 3.5 on MovieLens). Ranking every movie for a user produces a flat list, so this model is not a recommender.

Its job is the floor for rating error. RMSE and MAE on the hidden ratings are meaningless until something beats “always guess the average.” If matrix factorization cannot beat this number, the factors are not learning anything.

## Bias model

\[
\hat r_{ui} = \mu + b_u + b_i
\]

\(\mu\) is the global mean. \(b_u\) is how far user \(u\) sits above or below that mean. \(b_i\) is how far movie \(i\) sits above or below it. The two biases are fit by alternating: hold user biases fixed and solve for movie biases, then the other way around. A regularization term in the denominator pulls biases toward zero when a user or movie has few ratings, so a single 5-star rating cannot create a huge movie bias.

This is the matrix factorization model with the taste vectors removed. It is the right neighbor in the comparison because MF is exactly this equation plus \(p_u^\top q_i\).

On rating error it is already strong. A lot of “this user gave this movie a 4” is explained by generosity and movie quality, without any notion of taste. On ranking it is weak. `score_user` adds the same user bias to every movie, so the top 10 is almost the same list of highest-\(b_i\) movies for everyone. Coverage across users stays tiny. That gap is the reason the project adds latent factors: they are what make two users with the same average rating get different movies.

## Popularity

Each movie gets one score, a count-damped average:

\[
\frac{\sum r + C \mu}{n + C}
\]

\(n\) is how many training ratings the movie has, \(\sum r\) is their total, and \(C\) (50 in this project) is a prior count of imaginary ratings at the global mean. A movie with one 5-star rating stays near \(\mu\). A movie with tens of thousands of ratings near 4.4 stays near 4.4. The same ordered list is returned for every user.

Two roles:

1. **Ranking baseline.** Precision, recall, hit rate, and NDCG need a non-personalized list to beat. A model that only rediscovers “highly rated, widely seen movies” should not look like personalization.
2. **Cold start.** An unknown user id has no row in the factor matrix. The recommender falls back to this list instead of failing.

Popularity is also the signal behind the popularity prior on the MF ranking score. That prior is not a fourth model. It reuses the same idea (movies people actually rate should outrank obscure ones) as a tie-break on top of personalized scores. Setting the prior weight to zero is pure MF; sending it to infinity collapses the ranking back toward this list.

## How to read the comparison

- **RMSE / MAE:** global mean, then bias model, then MF. The step from global mean to bias is “users and movies differ.” The step from bias to MF is “taste is not just a single number.”
- **Precision@10, recall, hit rate, NDCG:** popularity and the bias model define the non-personalized ceiling. MF should clear them only once scores differ across users. The bias model’s good RMSE and poor ranking are expected, not a bug.
- **Coverage:** popularity and the bias model concentrate on a small set of movies. A higher coverage number means recommendations are spreading across the catalog.
- **Latency:** all three are cheap. The comparison that matters for serving is whether MF’s top-10 stays in the same range (one matrix-vector product, then a mask of movies the user already rated).
