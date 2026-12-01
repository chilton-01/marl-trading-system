"""Leak-free market regime detector.

Fit: Gaussian HMM on the *training span only*, with scaling stats from that span.
Inference: the forward (filtering) recursion, so p(state_t | x_1..t) never sees the future.
(hmmlearn's `predict_proba` is the smoothed posterior, which uses future observations and
must not be used for backtests.)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

from marlfin.data.panel import MarketPanel

REGIME_FEATURES = ["mkt_ret_1", "mkt_vol_20", "mkt_ret_20"]
REGIME_NAMES = ["bear", "sideways", "bull"]


def market_regime_features(panel: MarketPanel) -> np.ndarray:
    """(T, 3) equal-weight market features, causal; NaN during warm-up."""
    mkt = panel.returns().mean(axis=1)
    f = pd.DataFrame(
        {
            "mkt_ret_1": mkt,
            "mkt_vol_20": mkt.rolling(20).std(),
            "mkt_ret_20": (1 + mkt).rolling(20).apply(np.prod, raw=True) - 1,
        }
    )
    return f[REGIME_FEATURES].to_numpy()


class RegimeDetector:
    def __init__(self, n_states: int = 3, seed: int = 0):
        self.n_states = n_states
        self.seed = seed
        self._hmm: GaussianHMM | None = None
        self._mu: np.ndarray | None = None
        self._sd: np.ndarray | None = None
        self._order: np.ndarray | None = None

    def fit(self, x_train: np.ndarray) -> RegimeDetector:
        x = x_train[np.isfinite(x_train).all(axis=1)]
        if len(x) < 10 * self.n_states:
            raise ValueError("too few training rows to fit the HMM")
        self._mu, self._sd = x.mean(0), x.std(0) + 1e-12
        hmm = GaussianHMM(
            self.n_states, covariance_type="diag", n_iter=200, tol=1e-4,
            random_state=self.seed, min_covar=1e-4,
        )  # fmt: skip
        hmm.fit((x - self._mu) / self._sd)
        self._hmm = hmm
        # Bear = the highest-volatility state (stylised fact); the rest ordered by mean 20d return
        means = hmm.means_
        bear = int(np.argmax(means[:, 1]))
        rest = [k for k in np.argsort(means[:, 2]) if k != bear]
        self._order = np.array([bear, *rest])
        return self

    @staticmethod
    def _diag_var(hmm: GaussianHMM) -> np.ndarray:
        c = np.asarray(hmm.covars_)
        return np.diagonal(c, axis1=-2, axis2=-1) if c.ndim == 3 else c

    def _stationary(self) -> np.ndarray:
        assert self._hmm is not None
        w, v = np.linalg.eig(self._hmm.transmat_.T)
        p = np.real(v[:, np.argmax(np.real(w))])
        p = np.abs(p)
        return p / p.sum()

    def filter_probs(self, x: np.ndarray) -> np.ndarray:
        """Causal state probabilities (T, K) in bear/sideways/bull order.

        Rows before the first finite observation get the stationary prior.
        """
        if self._hmm is None:
            raise RuntimeError("fit() first")
        hmm, order = self._hmm, self._order
        assert order is not None and self._mu is not None and self._sd is not None
        z = (x - self._mu) / self._sd
        var = self._diag_var(hmm)
        means = hmm.means_
        trans = hmm.transmat_
        prior = self._stationary()

        out = np.empty((len(x), self.n_states))
        alpha = prior.copy()
        for t in range(len(x)):
            if not np.isfinite(z[t]).all():
                out[t] = prior
                continue
            ll = -0.5 * (np.log(2 * np.pi * var) + (z[t] - means) ** 2 / var).sum(axis=1)
            pred = alpha @ trans
            post = pred * np.exp(ll - ll.max())
            alpha = post / post.sum()
            out[t] = alpha
        return out[:, order]
