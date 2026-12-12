# Matrix Factorization and the Popularity Prior

These two classes are the recommender. `MatrixFactorization` learns a personalized rating. `PopularityPrior` does not learn anything new. It wraps a fitted model and changes only the ranking score, so widely rated movies can outrank obscure ones.

They sit on top of the comparison models. Global mean and the bias model explain a rating with one number per user and one number per movie. Matrix factorization keeps those terms and adds a taste match. Popularity is the non-personalized list this prior leans toward when its weight grows.

## Matrix factorization

\[
\hat r_{ui} = \mu + b_u + b_i + p_u^\top q_i
\]

\(\mu\), \(b_u\), and \(b_i\) are the same pieces as the bias model. \(p_u\) and \(q_i\) are vectors of length \(k\) (64 by default). Each dimension is a latent taste. Training never names the dimensions. A user who likes the same movies as another user ends up with a similar \(p_u\), and movies those people rate highly end up with a similar \(q_i\). The dot product is high when the two vectors point the same way and low when they do not, which is what makes two users with the same average rating get different top-10 lists.

Defaults in the class: 64 factors, 12 epochs, learning rate \(3\times10^{-3}\), L2 regularization \(0.02\), batches of 65,536, seed 42.

### What training does

1. Subtract \(\mu\) from every training rating. The biases and factors then learn deviations from the mean, not the mean itself.
2. Start factors at small random values (\(\mathcal N(0, 0.01)\)) and biases at zero.
3. Each epoch shuffles all training ratings and walks them in mini-batches.
4. For each batch, predict \(\,p_u^\top q_i + b_u + b_i\,\) and minimize mean squared error plus an L2 penalty on the factors and biases of the users and movies in that batch.
5. Adam applies the gradients. The printed train RMSE uses the squared error only, before the penalty is added.
6. After the last epoch, factors and biases are copied out of PyTorch into NumPy arrays. Inference does not keep the computation graph.

`save` / `load` write those arrays (and \(\mu\)) to a `.npz` file so serving can score users without retraining.

### Pair scores and full-catalog scores

`score_user(u)` is the serving path. It evaluates the formula for every movie in one shot:

\[
\mu + b_u + b + Q p_u
\]

\(Q\) is movies by factors, \(p_u\) is one user’s vector, and \(Q p_u\) is a single matrix-vector product. That is why a top-10 request stays on the order of milliseconds even with tens of thousands of movies. Already-watched movies are masked later, outside this class.

`predict(u, i)` is the same formula on specific user-movie pairs, clipped to the valid rating range \([0.5, 5]\). RMSE and MAE use this path. In the notebook, `predict` currently adds only \(\mu + b_u + b_i\) and leaves out \(p_u^\top q_i\). `score_user` includes the dot product. Rating metrics will not match the ranking scores until `predict` uses the same four terms.

## Popularity prior

```text
ranking score = predicted rating + w * log(1 + rating count)
```

`PopularityPrior` stores a fitted model, a per-movie prior \(w \log(1 + n_i)\), and nothing else. \(n_i\) is how many training ratings movie \(i\) has. The log keeps a movie with 100,000 ratings from drowning a movie with 1,000. A movie with a single rating gets a prior near zero.

Explicit matrix factorization only sees ratings people submitted. It does not see that most user-movie pairs were never chosen. An obscure film can get a high \(p_u^\top q_i\) from a handful of ratings and land in the top 10. Adding the prior pulls the ranking toward movies people actually watch, using only rating counts. Genres and tags are not involved.

The weight \(w\) is the knob:

| Weight | Ranking behavior |
| --- | --- |
| \(w = 0\) | Pure matrix factorization. |
| Small \(w\) (around 0.3 in the project notes) | Personalized scores, with rarely seen titles pushed down. Hit rate moved from about 0.15 to about 0.60 at this setting. |
| Large \(w\) | The count term dominates and the list collapses toward popularity. Coverage shrinks. |

Changing \(w\) does not require refitting. The factors stay fixed. The prior is added at score time.

`score_user` adds the prior to every movie’s MF score. That is the list the top-10 is taken from.

`predict` is supposed to stay the pure matrix-factorization rating, so RMSE, MAE, and the number shown next to a recommendation do not depend on \(w\). The notebook currently adds the prior inside `predict` as well. That mixes a ranking adjustment into rating error and makes the displayed rating follow the same order as the ranked list. The class docstring says predictions are left unchanged. `predict` should pass through to `self.model.predict` for that to hold.

## How the two are used together

1. Fit `MatrixFactorization` on training ratings and evaluate RMSE and MAE with `predict`.
2. Wrap the same fitted object in `PopularityPrior` at one or more weights and evaluate Precision@10, recall, hit rate, and NDCG with `score_user`. No second training run.
3. For a known user, rank with the prior, drop movies they already rated, and return the top 10. Show the unadjusted MF rating beside each title.
4. For an unknown user, skip both classes and return the popularity list.
