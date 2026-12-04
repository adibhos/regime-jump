"""The pre-registered study (docs/preregistration.md), end to end.

1. SPY, lambda in {25, 50, 100}, plus buy and hold: pick lambda on 2006-2019 Sharpe only.
2. With the chosen lambda: 100 random-timing null runs, next-open market fills instead of limits,
   a 5,000-path block bootstrap, and QQQ / IWM / EFA with their own buy-and-hold benchmarks.

Every run is the core walk-forward backtester; nothing here simulates trading itself.

Usage:  python scripts/regime_study.py [--jobs 10] [--null-runs 100]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from quantcore.analysis.montecarlo import bootstrap_paths, permutation_pvalue, summarize_distribution
from quantcore.engine.backtest import with_backtest
from quantcore.engine.study import Job, default_jobs, load_inputs, run_jobs

from regimejump.config import JumpConfig, load_config
from regimejump.strategy import BuyAndHoldStrategy, JumpRegimeStrategy, RandomRegimeStrategy

log = logging.getLogger("regime_study")
LAMBDAS = (25.0, 50.0, 100.0)
PRIMARY, ROBUST = "SPY", ("QQQ", "IWM", "EFA")


def extra(result, _extras) -> dict:
    d, f = result.daily, result.fills
    years = max(len(d) / 252.0, 1e-9)
    regime_fills = f[f["reason"].str.startswith("regime_bull") | f["reason"].str.startswith("regime_bear")]
    return {"time_invested": float((d["gross"] > 0.5 * d["equity"]).mean()),
            "switches_per_year": len(regime_fills) / years,
            "passive_fill_share": float((f["kind"] == "limit_passive").mean()) if len(f) else np.nan,
            "fills": len(f), "fits": len(result.formations)}


def for_symbol(cfg: JumpConfig, symbol: str, penalty: float | None = None, fill: str | None = None) -> JumpConfig:
    panel, _ = load_inputs(cfg)
    first = panel.adj_close[symbol].first_valid_index()
    idx = panel.adj_close.index
    start = idx[min(len(idx) - 1, idx.get_loc(first) + cfg.regime.train_sessions + cfg.regime.feature_warmup + 5)]
    start = max(start, pd.Timestamp(cfg.backtest.start))
    rc = replace(cfg.regime, symbol=symbol, jump_penalty=penalty or cfg.regime.jump_penalty)
    cfg = replace(cfg, regime=rc)
    return with_backtest(cfg, start=str(start.date()), benchmark=symbol, fill=fill)


def chart(out: Path, best: dict, hold: dict, null: pd.DataFrame, lam: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d, h = best["_daily"], hold["_daily"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), gridspec_kw={"height_ratios": [3, 1.2, 2]})
    ax = axes[0]
    ax.plot(d.index, d["equity"] / d["equity"].iloc[0], color="#1f4e79", lw=1.3, label=f"Jump model (λ={lam:g})")
    ax.plot(h.index, h["equity"] / h["equity"].iloc[0], color="#999999", lw=1.0, label="Buy and hold (same engine)")
    out_days = d["gross"] < 0.5 * d["equity"]
    ax.fill_between(d.index, 0, 1, where=out_days, transform=ax.get_xaxis_transform(), color="#c0392b",
                    alpha=0.12, lw=0, label="In cash (bear state)")
    ax.axvline(pd.Timestamp("2020-01-01"), color="black", lw=0.7, ls="--")
    ax.text(pd.Timestamp("2020-03-01"), 0.97, "holdout →", transform=ax.get_xaxis_transform(), va="top", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel("Growth of $1 (log)")
    ax.set_title("SPY: jump-model timing vs buy and hold, after costs, limit-order fills")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax = axes[1]
    for frame, color, label in ((d, "#1f4e79", "Jump model"), (h, "#999999", "Buy and hold")):
        eq = frame["equity"]
        ax.plot(eq.index, (eq / eq.cummax() - 1) * 100, color=color, lw=1.0, label=label)
    ax.set_ylabel("Drawdown %")
    ax = axes[2]
    ax.hist(null["full_sharpe"].dropna(), bins=25, color="#bbbbbb", label="Random timing, same exposure (null)")
    ax.axvline(best["full_sharpe"], color="#1f4e79", lw=2, label=f"Jump model {best['full_sharpe']:.2f}")
    ax.axvline(hold["full_sharpe"], color="#555555", lw=1.5, ls=":", label=f"Buy and hold {hold['full_sharpe']:.2f}")
    ax.set_xlabel("Sharpe ratio, full period")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "regime_spy.png", dpi=130)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/pipeline.yaml")
    ap.add_argument("--jobs", type=int, default=default_jobs())
    ap.add_argument("--null-runs", type=int, default=100)
    ap.add_argument("--out", type=Path, default=Path("docs/results"))
    ap.add_argument("--summarize-only", action="store_true", help="recompute summary.json from saved runs")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)
    if args.summarize_only:
        summarize(args.out)
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    base = load_config(args.config)

    # 1. lambda grid on SPY + buy and hold
    jobs = [Job(f"SPY_jump_{lam:g}", for_symbol(base, PRIMARY, lam), JumpRegimeStrategy, keep_daily=True,
                extra_metrics=extra, tags={"symbol": PRIMARY, "model": "jump", "penalty": lam, "fill": "limit"})
            for lam in LAMBDAS]
    jobs.append(Job("SPY_hold", for_symbol(base, PRIMARY), BuyAndHoldStrategy, keep_daily=True, extra_metrics=extra,
                    tags={"symbol": PRIMARY, "model": "buy_and_hold", "fill": "limit"}))
    stage1 = run_jobs(jobs, min(args.jobs, len(jobs)))
    grid = [r for r in stage1 if r["model"] == "jump"]
    best = max(grid, key=lambda r: r["dev_sharpe"])
    lam = best["penalty"]
    hold = next(r for r in stage1 if r["model"] == "buy_and_hold")
    log.info("stage 1 (%.0fs): dev Sharpe by lambda %s -> chosen %g", time.time() - t0,
             {r["penalty"]: round(r["dev_sharpe"], 3) for r in grid}, lam)

    # 2. null, execution variant, robustness
    spy = for_symbol(base, PRIMARY, lam)
    jobs = [Job(f"SPY_null_{s}", spy, partial(RandomRegimeStrategy, seed=s), seed=s, extra_metrics=extra,
                tags={"symbol": PRIMARY, "model": "null", "penalty": lam, "fill": "limit"})
            for s in range(args.null_runs)]
    jobs.append(Job("SPY_jump_market", for_symbol(base, PRIMARY, lam, fill="next_open"), JumpRegimeStrategy,
                    extra_metrics=extra,
                    tags={"symbol": PRIMARY, "model": "jump", "penalty": lam, "fill": "next_open"}))
    for sym in ROBUST:
        jobs.append(Job(f"{sym}_jump", for_symbol(base, sym, lam), JumpRegimeStrategy, extra_metrics=extra,
                        tags={"symbol": sym, "model": "jump", "penalty": lam, "fill": "limit"}))
        jobs.append(Job(f"{sym}_hold", for_symbol(base, sym), BuyAndHoldStrategy, extra_metrics=extra,
                        tags={"symbol": sym, "model": "buy_and_hold", "fill": "limit"}))
    stage2 = run_jobs(jobs, args.jobs)
    log.info("stage 2 done (%.0fs)", time.time() - t0)

    null = pd.DataFrame([r for r in stage2 if r["model"] == "null"])
    others = [r for r in stage2 if r["model"] != "null"]
    chart(args.out, best, hold, null, lam)
    strip = [{k: v for k, v in r.items() if not k.startswith("_")} for r in stage1 + others]
    pd.DataFrame(strip).to_csv(args.out / "runs.csv", index=False)
    null.to_csv(args.out / "null_runs.csv", index=False)
    best["_daily"].to_csv(args.out / "daily_spy_chosen.csv")
    best["_formations"].to_csv(args.out / "fits_spy_chosen.csv", index=False)
    summarize(args.out, runtime=time.time() - t0)
    return 0


def summarize(out: Path, runtime: float | None = None) -> dict:
    """Tests 2-3 and the verdict, from the saved run files only (so a crash here costs no re-run)."""
    runs, null = pd.read_csv(out / "runs.csv"), pd.read_csv(out / "null_runs.csv")
    grid = runs[(runs["symbol"] == PRIMARY) & (runs["model"] == "jump") & (runs["fill"] == "limit")]
    best = grid.loc[grid["dev_sharpe"].idxmax()]
    hold = runs[(runs["symbol"] == PRIMARY) & (runs["model"] == "buy_and_hold")].iloc[0]
    daily = pd.read_csv(out / "daily_spy_chosen.csv", index_col=0, parse_dates=True)
    boot = bootstrap_paths(daily["equity"].pct_change().dropna(), 5000, 21, seed=7)
    dist = summarize_distribution(boot)
    pvals = {p: permutation_pvalue(best[f"{p}_sharpe"], null[f"{p}_sharpe"]) for p in ("full", "dev", "holdout")}
    verdict = {
        "holdout_sharpe_above_buy_and_hold": bool(best["holdout_sharpe"] > hold["holdout_sharpe"]),
        "null_p_full_at_most_0.05": bool(pvals["full"] <= 0.05),
        "bootstrap_p05_above_zero": bool(dist.at["sharpe", "p05"] > 0)}
    summary = {
        "chosen_penalty": float(best["penalty"]),
        "dev_sharpe_by_penalty": {float(r.penalty): r.dev_sharpe for r in grid.itertuples()},
        "null_runs": len(null), "null_pvalue": pvals,
        "null_median_sharpe": {p: float(null[f"{p}_sharpe"].median()) for p in ("full", "dev", "holdout")},
        "bootstrap_sharpe": {k: float(dist.at["sharpe", k]) for k in ("p05", "median", "p95")},
        "success_criteria": verdict, "all_criteria_met": all(verdict.values()),
        "runtime_seconds": runtime}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    cols = ["name", "full_sharpe", "dev_sharpe", "holdout_sharpe", "full_cagr", "full_max_drawdown",
            "time_invested", "switches_per_year", "passive_fill_share", "full_total_costs"]
    log.info("%s\n%s", runs[cols].round(3).to_string(), json.dumps(summary, indent=1, default=float))
    return summary


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())
