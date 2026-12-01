# Evaluation methodology

Performance is measured with walk-forward evaluation. The model is trained on an expanding window,
checkpoints are selected on a validation span, and only the concatenated out-of-sample test spans
are reported. An embargo gap separates train, validation and test so rolling-feature windows cannot
straddle a boundary.

Every result is compared against passive baselines run through the same environment with the same
transaction costs: cash, equal-weight buy-and-hold, equal-weight daily rebalanced, and a random
policy null distribution. A volatility-matched equal-weight benchmark separates genuine risk-adjusted
skill from simply taking less risk.

Sharpe ratios are reported with stationary-bootstrap confidence intervals and a probabilistic Sharpe
ratio, which accounts for skewness, kurtosis and sample length. When many configurations are tried,
the deflated Sharpe ratio corrects for selection bias.
