"""Walk-forward (expanding-window) splits with an embargo gap between spans."""

from __future__ import annotations

from dataclasses import dataclass

from marlfin.config import SplitConfig


@dataclass(frozen=True)
class Fold:
    index: int
    train: tuple[int, int]  # [lo, hi) row indices
    val: tuple[int, int]
    test: tuple[int, int]


def walk_forward_folds(n_rows: int, cfg: SplitConfig, start: int = 0) -> list[Fold]:
    """Expanding train window; val then test follow after an embargo gap each.

    Test spans never overlap, so concatenating them yields a clean out-of-sample series.
    """
    folds: list[Fold] = []
    e = cfg.embargo_days
    train_end = start + cfg.train_days
    i = 0
    while True:
        val = (train_end + e, train_end + e + cfg.val_days)
        test = (val[1] + e, val[1] + e + cfg.test_days)
        if test[1] > n_rows:
            break
        folds.append(Fold(i, (start, train_end), val, test))
        train_end += cfg.step_days
        i += 1
    if not folds:
        raise ValueError("not enough rows for a single walk-forward fold")
    return folds
