"""Walk-forward evaluation: train on an expanding window, select on validation, report only
concatenated out-of-sample test spans. Compares MARL (multi-seed) against passive baselines
that are run through the identical environment (same costs and timing)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from marlfin.config import RunConfig
from marlfin.data.loader import load_csv_panel
from marlfin.data.panel import MarketPanel, synthetic_panel
from marlfin.data.splits import walk_forward_folds
from marlfin.env.trading_env import PortfolioEnv
from marlfin.evaluation.baselines import BASELINES, make_random_policy, rollout, vol_match
from marlfin.evaluation.metrics import sharpe, summarize
from marlfin.pipeline import PanelContext, build_fold_data
from marlfin.rl.mappo import MAPPO, dims_from_env


def run_walkforward(panel: MarketPanel, cfg: RunConfig, out_dir: str | Path | None = None,
                    log=print) -> dict:  # fmt: skip
    ctx = PanelContext(panel)
    folds = walk_forward_folds(panel.n_days, cfg.split, start=ctx.start)
    rf = (1 + cfg.env.risk_free_annual) ** (1 / 252) - 1
    log(f"{len(folds)} folds, {len(cfg.seeds)} seeds, regime_mode={cfg.regime_mode}")

    oos: dict[str, list[list]] = {}  # strategy -> run -> list of per-fold EpisodeResult

    def add(name: str, run: int, res) -> None:
        runs = oos.setdefault(name, [])
        while len(runs) <= run:
            runs.append([])
        runs[run].append(res)

    def cat(fold_results: list, field: str) -> np.ndarray:
        return np.concatenate([getattr(r, field) for r in fold_results])

    for fold in folds:
        t0 = time.time()
        base_data = build_fold_data(ctx, fold, cfg, seed=0)
        test_env = PortfolioEnv(base_data, fold.test, cfg.env, random_start=False)
        for name, pol in BASELINES.items():
            add(name, 0, rollout(test_env, pol))
        for s in range(5):  # random-policy null distribution
            add("random_policy", s, rollout(test_env, make_random_policy(s)))

        for si, seed in enumerate(cfg.seeds):
            data = build_fold_data(ctx, fold, cfg, seed=seed)
            tr = (max(fold.train[0], ctx.start), fold.train[1])
            train_env = PortfolioEnv(data, tr, cfg.env, random_start=True, seed=seed)
            val_env = PortfolioEnv(data, fold.val, cfg.env, random_start=False)
            test = PortfolioEnv(data, fold.test, cfg.env, random_start=False)
            agent = MAPPO(dims_from_env(train_env), cfg.ppo, seed=seed)
            agent.train(train_env, val_env, rf_daily=rf)
            add("marl_mappo", si, rollout(test, agent.policy()))
            if out_dir:
                agent.save(Path(out_dir) / f"fold{fold.index}_seed{seed}.pt")
        log(f"fold {fold.index} test={fold.test} done in {time.time() - t0:.0f}s")

    results: dict = {"config": cfg.model_dump(), "strategies": {}}
    for name, runs in oos.items():
        per_run = [
            summarize(cat(fr, "returns"), rf, cat(fr, "turnover"), cat(fr, "exposure"), seed=i)
            for i, fr in enumerate(runs)
        ]
        keys = per_run[0].keys()
        results["strategies"][name] = {
            "mean": {k: float(np.nanmean([p[k] for p in per_run])) for k in keys},
            "sharpe_per_run": [p["sharpe"] for p in per_run],
        }
    # Vol-matched equal-weight benchmark: separates skill from simply taking less risk
    if "marl_mappo" in oos and "equal_weight_buy_hold" in oos:
        marl = cat(oos["marl_mappo"][0], "returns")  # first seed as the vol reference
        ew = cat(oos["equal_weight_buy_hold"][0], "returns")
        results["strategies"]["ew_vol_matched_to_marl"] = {
            "mean": summarize(vol_match(ew, marl, rf), rf),
            "sharpe_per_run": [sharpe(vol_match(ew, marl, rf), rf)],
        }
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "results.json").write_text(json.dumps(results, indent=2, default=float))
    return results


def format_table(results: dict) -> str:
    cols = ["sharpe", "sharpe_ci_lo", "sharpe_ci_hi", "cagr", "max_drawdown", "avg_daily_turnover"]
    lines = ["strategy".ljust(28) + "".join(c[:12].rjust(14) for c in cols)]
    for name, v in results["strategies"].items():
        m = v["mean"]
        lines.append(name.ljust(28) + "".join(f"{m.get(c, float('nan')):14.3f}" for c in cols))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="runs/latest")
    ap.add_argument("--regime-mode", choices=["hmm", "none", "shuffled"], default=None)
    args = ap.parse_args()
    cfg = RunConfig.from_yaml(args.config) if args.config else RunConfig()
    if args.regime_mode:
        cfg.regime_mode = args.regime_mode
    if cfg.data.data_dir:
        panel = load_csv_panel(cfg.data.data_dir, cfg.data.symbols or None)
    else:
        panel, _ = synthetic_panel(cfg.data.n_assets, cfg.data.n_days, cfg.data.seed)
    results = run_walkforward(panel, cfg, out_dir=args.out)
    print(format_table(results))


if __name__ == "__main__":
    main()
