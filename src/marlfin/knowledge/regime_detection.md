# Regime detection

Market regimes are estimated with a Gaussian hidden Markov model fitted on the training span only.
Inputs are equal-weight market return, 20-day realised volatility and 20-day return, standardised
with training statistics. At inference the forward filtering recursion is used, so the probability
of each regime at day t depends only on data up to day t. Smoothed posteriors are never used,
because they leak future information.

The highest-volatility state is labelled bear. The remaining states are ordered by mean return into
sideways and bull. Sideways and bull are hard to separate from daily data because their drift
difference is small relative to noise, so treat that split as low confidence.

Ablation controls replace the regime inputs with zeros or with shuffled values to test whether the
agents actually use regime information.
