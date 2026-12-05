"""Task 8: Gaussian HMM under the v2 protocol (docs/preregistration_v2.md, addendum A).

Writes docs/results/hmm/. Compares with the v2 jump-model outputs in docs/results/v2/ when they exist.
Usage:  python scripts/hmm_study.py [--jobs 4] [--null-runs 30]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from quantcore.analysis.montecarlo import (
    bootstrap_paths,
    permutation_pvalue,
    stationary_bootstrap_indices,
    summarize_distribution,
)
from quantcore.engine.study import Job, default_jobs, run_jobs

sys.path.insert(0, str(Path(__file__).resolve().parent))
from regime_study_v2 import PRIMARY, ROBUST, extra, for_symbol, v2_config  # noqa: E402

from regimejump.config import load_config  # noqa: E402
from regimejump.strategy import HMMRegimeStrategy, RandomHMMStrategy  # noqa: E402

OUT = Path("docs/results/hmm")
V2 = Path("docs/results/v2")


def hmm_config(base):
    cfg = v2_config(base)
    return replace(cfg, regime=replace(cfg.regime, cv=False, cv_cache_dir=None))


def sharpe(r: np.ndarray) -> float:
    return float(r.mean() / r.std(ddof=1) * np.sqrt(252))


def paired_difference(a: pd.Series, b: pd.Series, n_boot=5000, block=21.0, seed=3) -> dict:
    x = pd.concat([a.pct_change(), b.pct_change()], axis=1).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        s = x[stationary_bootstrap_indices(len(x), block, rng)]
        d.append(sharpe(s[:, 0]) - sharpe(s[:, 1]))
    return {"actual": sharpe(x[:, 0]) - sharpe(x[:, 1]), "p05": float(np.percentile(d, 5)),
            "p95": float(np.percentile(d, 95))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/pipeline.yaml")
    ap.add_argument("--jobs", type=int, default=default_jobs())
    ap.add_argument("--null-runs", type=int, default=30)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    base = hmm_config(load_config(args.config))

    def job(name, sym, factory, keep=False, seed=0):
        return Job(name, for_symbol(base, sym, True), factory, seed=seed, keep_daily=keep, extra_metrics=extra,
                   tags={"symbol": sym, "model": "hmm"})

    rows = run_jobs([job(f"{s}_hmm", s, HMMRegimeStrategy, keep=True) for s in (PRIMARY, *ROBUST)], args.jobs)
    res = {r["name"]: r for r in rows}
    print(f"main runs {time.time() - t0:.0f}s", flush=True)
    null = pd.DataFrame(run_jobs([job(f"SPY_hmm_null_{s}", PRIMARY, partial(RandomHMMStrategy, seed=s), seed=s)
                                  for s in range(args.null_runs)], args.jobs))
    print(f"nulls {time.time() - t0:.0f}s", flush=True)

    strip = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    pd.DataFrame(strip).to_csv(OUT / "runs.csv", index=False)
    null.to_csv(OUT / "null_runs.csv", index=False)
    for n, r in res.items():
        r["_daily"][["equity", "gross"]].to_csv(OUT / f"daily_{n}.csv")
        r["_formations"].to_csv(OUT / f"fits_{n}.csv", index=False)

    spy = res["SPY_hmm"]
    eq = spy["_daily"]["equity"]
    boot = summarize_distribution(bootstrap_paths(eq.pct_change().dropna(), 5000, 21, seed=7))
    p = permutation_pvalue(spy["full_sharpe"], null["full_sharpe"])
    out = {"start": str(eq.index[0].date()), "end": str(eq.index[-1].date()), "hmm_full_sharpe": spy["full_sharpe"],
           "null_runs": len(null), "null_p": p, "null_median_sharpe": float(null["full_sharpe"].median()),
           "bootstrap_sharpe": {k: float(boot.at["sharpe", k]) for k in ("p05", "median", "p95")}}
    if (V2 / "daily_SPY_v2.csv").exists() and (V2 / "daily_SPY_hold.csv").exists():
        jump = pd.read_csv(V2 / "daily_SPY_v2.csv", index_col=0, parse_dates=True)["equity"]
        hold = pd.read_csv(V2 / "daily_SPY_hold.csv", index_col=0, parse_dates=True)["equity"]
        hold_sharpe = sharpe(hold.pct_change().dropna().to_numpy())
        out["hold_full_sharpe"] = hold_sharpe
        out["hmm_minus_jump"] = paired_difference(eq, jump)
        out["success_criteria"] = {"full_sharpe_above_buy_and_hold": bool(spy["full_sharpe"] > hold_sharpe),
                                   "null_p_full_at_most_0.05": bool(p <= 0.05),
                                   "bootstrap_p05_above_zero": bool(boot.at["sharpe", "p05"] > 0)}
    out["runtime_seconds"] = round(time.time() - t0)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    cols = ["name", "full_sharpe", "full_cagr", "full_max_drawdown", "time_invested", "switches_per_year"]
    print(pd.DataFrame(strip)[cols].round(3).to_string())
    print(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())
