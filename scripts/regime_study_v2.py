"""The pre-registered v2 study (docs/preregistration_v2.md): lambda cross-validated in every window.

Design: 5-year (1,260-session) training window, refit on the first session of every month, lambda in
{10, 25, 50, 100} chosen by purged blocked 5-fold CV (default 50 unless clearly better), traded through
the core engine with limit orders. Cash earns T-bills (primary); the 0%-cash run is reported too.

Stage 1: SPY v2 and buy and hold (T-bill and 0% cash), QQQ / IWM / EFA v2 and buy and hold (T-bill).
Stage 2: 100 random-timing null runs on SPY (re-using stage 1's cached monthly lambda choices).
Then: bootstrap, lambda-choice counts, v1 vs v2 on 2006 onward, chart, verdict.

Usage:  python scripts/regime_study_v2.py [--jobs 10] [--null-runs 100]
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
from quantcore.analysis.performance import summary as perf_summary
from quantcore.engine.backtest import with_backtest
from quantcore.engine.study import Job, default_jobs, load_inputs, run_jobs

from regimejump.config import JumpConfig, load_config
from regimejump.strategy import BuyAndHoldStrategy, JumpRegimeStrategy, RandomRegimeStrategy

log = logging.getLogger("regime_study_v2")
PRIMARY, ROBUST = "SPY", ("QQQ", "IWM", "EFA")
RATE_FILE = "data_store/rates/DTB3.csv"
OUT = Path("docs/results/v2")
V1_START = pd.Timestamp("2006-01-01")


def v2_config(base: JumpConfig) -> JumpConfig:
    rc = replace(base.regime, train_sessions=1260, refit_months=tuple(range(1, 13)), jump_penalty=50.0, cv=True,
                 cv_penalties=(10.0, 25.0, 50.0, 100.0), cv_folds=5, cv_embargo=21, cv_cost_bps=2.0,
                 cv_rate_file=RATE_FILE, cv_cache_dir="reports/cache/cv_v2")
    return replace(base, regime=rc)


def for_symbol(cfg: JumpConfig, symbol: str, cash: bool) -> JumpConfig:
    panel, _ = load_inputs(cfg)
    first = panel.adj_close[symbol].first_valid_index()
    idx = panel.adj_close.index
    start = idx[min(len(idx) - 1, idx.get_loc(first) + cfg.regime.train_sessions + cfg.regime.feature_warmup + 5)]
    start = idx[idx >= start][0]                     # pre-registered: from the first month with enough history
    start = idx[idx >= pd.Timestamp(start.year, start.month, 1) + pd.offsets.MonthBegin(1)][0]
    cfg = replace(cfg, regime=replace(cfg.regime, symbol=symbol))
    cfg = with_backtest(cfg, start=str(start.date()), benchmark=symbol)
    return replace(cfg, backtest=replace(cfg.backtest, cash_rate_file=RATE_FILE if cash else None,
                                         cash_rate_annual=0.0))


def extra(result, _extras) -> dict:
    d, f = result.daily, result.fills
    years = max(len(d) / 252.0, 1e-9)
    regime_fills = f[f["reason"].str.startswith("regime_bull") | f["reason"].str.startswith("regime_bear")]
    return {"time_invested": float((d["gross"] > 0.5 * d["equity"]).mean()),
            "switches_per_year": len(regime_fills) / years,
            "passive_fill_share": float((f["kind"] == "limit_passive").mean()) if len(f) else np.nan,
            "fills": len(f), "fits": len(result.formations)}


def window_metrics(equity: pd.Series, start=None, end=None) -> dict:
    eq = equity.loc[slice(start, end)]
    m = perf_summary(eq, None, None, None)
    return {k: m.get(k, np.nan) for k in ("sharpe", "cagr", "ann_volatility", "max_drawdown", "total_return")}


def chart(best: dict, hold: dict, null: pd.DataFrame, fits: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d, h = best["_daily"], hold["_daily"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), gridspec_kw={"height_ratios": [3, 1.3, 2]})
    ax = axes[0]
    ax.plot(d.index, d["equity"] / d["equity"].iloc[0], color="#1f4e79", lw=1.3, label="Jump model v2 (CV λ)")
    ax.plot(h.index, h["equity"] / h["equity"].iloc[0], color="#999999", lw=1.0, label="Buy and hold (same engine)")
    out_days = d["gross"] < 0.5 * d["equity"]
    ax.fill_between(d.index, 0, 1, where=out_days, transform=ax.get_xaxis_transform(), color="#c0392b",
                    alpha=0.12, lw=0, label="In cash (bear state)")
    ax.axvline(pd.Timestamp("2020-01-01"), color="black", lw=0.7, ls="--")
    ax.text(pd.Timestamp("2020-03-01"), 0.97, "2020+ (seen in v1)", transform=ax.get_xaxis_transform(), va="top",
            fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel("Growth of $1 (log)")
    ax.set_title("SPY v2: λ chosen by purged CV each month; T-bill cash; after costs, limit fills")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax = axes[1]
    f = fits.dropna(subset=["penalty"])
    ax.step(pd.to_datetime(f["as_of"]), f["penalty"], where="post", color="#1f4e79", lw=1.0)
    over = f[f["cv_overruled"].astype(bool)]
    ax.scatter(pd.to_datetime(over["as_of"]), over["penalty"], s=8, color="#c0392b", zorder=3,
               label="default (50) overruled")
    ax.set_yscale("log")
    ax.set_yticks([10, 25, 50, 100], ["10", "25", "50", "100"])
    ax.set_ylabel("Chosen λ")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[2]
    ax.hist(null["full_sharpe"].dropna(), bins=25, color="#bbbbbb", label="Random timing, same exposure (null)")
    ax.axvline(best["full_sharpe"], color="#1f4e79", lw=2, label=f"Jump model v2 {best['full_sharpe']:.2f}")
    ax.axvline(hold["full_sharpe"], color="#555555", lw=1.5, ls=":", label=f"Buy and hold {hold['full_sharpe']:.2f}")
    ax.set_xlabel("Sharpe ratio, full period")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "regime_spy_v2.png", dpi=130)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/pipeline.yaml")
    ap.add_argument("--jobs", type=int, default=default_jobs())
    ap.add_argument("--null-runs", type=int, default=100)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    base = v2_config(load_config(args.config))

    def job(name, sym, factory, cash=True, keep=False, seed=0, **tags):
        return Job(name, for_symbol(base, sym, cash), factory, seed=seed, keep_daily=keep, extra_metrics=extra,
                   tags={"symbol": sym, "cash": "tbill" if cash else "zero", **tags})

    stage1 = [job("SPY_v2", PRIMARY, JumpRegimeStrategy, keep=True, model="jump_v2"),
              job("SPY_hold", PRIMARY, BuyAndHoldStrategy, keep=True, model="buy_and_hold"),
              job("SPY_v2_cash0", PRIMARY, JumpRegimeStrategy, cash=False, keep=True, model="jump_v2"),
              job("SPY_hold_cash0", PRIMARY, BuyAndHoldStrategy, cash=False, model="buy_and_hold")]
    for sym in ROBUST:
        stage1 += [job(f"{sym}_v2", sym, JumpRegimeStrategy, keep=True, model="jump_v2"),
                   job(f"{sym}_hold", sym, BuyAndHoldStrategy, model="buy_and_hold")]
    rows1 = run_jobs(stage1, min(args.jobs, len(stage1)))
    res = {r["name"]: r for r in rows1}
    log.info("stage 1 done (%.0fs)", time.time() - t0)

    null_jobs = [job(f"SPY_null_{s}", PRIMARY, partial(RandomRegimeStrategy, seed=s), seed=s, model="null")
                 for s in range(args.null_runs)]
    null = pd.DataFrame(run_jobs(null_jobs, args.jobs))
    log.info("stage 2 done (%.0fs)", time.time() - t0)

    strip = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows1]
    pd.DataFrame(strip).to_csv(OUT / "runs.csv", index=False)
    null.to_csv(OUT / "null_runs.csv", index=False)
    for n, r in res.items():
        if "_daily" in r:
            r["_daily"].to_csv(OUT / f"daily_{n}.csv")
            r["_formations"].to_csv(OUT / f"fits_{n}.csv", index=False)

    best, hold = res["SPY_v2"], res["SPY_hold"]
    boot = summarize_distribution(bootstrap_paths(best["_daily"]["equity"].pct_change().dropna(), 5000, 21, seed=7))
    pvals = {p: permutation_pvalue(best[f"{p}_sharpe"], null[f"{p}_sharpe"]) for p in ("full", "dev", "holdout")}
    fits = best["_formations"]
    counts = {}
    for n in [k for k in res if k.endswith("_v2")]:
        f = res[n]["_formations"]
        counts[n] = {"months": len(f), "chosen": {str(k): int(v) for k, v in f["penalty"].value_counts().items()},
                     "default_overruled": int(f["cv_overruled"].astype(bool).sum())}

    v1 = pd.read_csv("docs/results/daily_spy_chosen.csv", index_col=0, parse_dates=True)["equity"]
    v2_0 = res["SPY_v2_cash0"]["_daily"]["equity"]
    comparison = {"period": "2006-01-01 onward, 0% cash (v1's setting)",
                  "v1_lambda25_2520": window_metrics(v1, V1_START), "v2_cv": window_metrics(v2_0, V1_START),
                  "v1_2020_plus": window_metrics(v1, "2020-01-01"), "v2_2020_plus": window_metrics(v2_0, "2020-01-01")}
    criteria = {"full_sharpe_above_buy_and_hold": bool(best["full_sharpe"] > hold["full_sharpe"]),
                "null_p_full_at_most_0.05": bool(pvals["full"] <= 0.05),
                "bootstrap_p05_above_zero": bool(boot.at["sharpe", "p05"] > 0)}
    out = {"start": str(best["_daily"].index[0].date()), "end": str(best["_daily"].index[-1].date()),
           "spy_v2_full_sharpe": best["full_sharpe"], "spy_hold_full_sharpe": hold["full_sharpe"],
           "null_runs": len(null), "null_pvalue": pvals,
           "null_median_sharpe": {p: float(null[f"{p}_sharpe"].median()) for p in ("full", "dev", "holdout")},
           "bootstrap_sharpe": {k: float(boot.at["sharpe", k]) for k in ("p05", "median", "p95")},
           "lambda_choices": counts, "v1_vs_v2": comparison, "success_criteria": criteria,
           "all_criteria_met": all(criteria.values()), "runtime_seconds": round(time.time() - t0),
           "note": "2020+ was v1's holdout and has been seen; it is not a fresh test."}
    (OUT / "summary.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    chart(best, hold, null, fits)
    cols = ["name", "full_sharpe", "dev_sharpe", "holdout_sharpe", "full_cagr", "full_max_drawdown",
            "time_invested", "switches_per_year", "passive_fill_share", "full_total_costs"]
    log.info("%s\n%s", pd.DataFrame(strip)[cols].round(3).to_string(), json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())
