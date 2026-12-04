"""Supplementary analysis (added after the pre-registered run; see the change log in docs/preregistration.md).

The pre-registered study pays 0% on cash, which understates a strategy that sits in cash in bear states.
This re-runs the *already chosen* model (lambda from docs/results/summary.json, never re-selected) and
buy and hold on every ETF with cash earning the 3-month T-bill rate (FRED DTB3, carried forward, Act/360).
Buy and hold earns it too, on its 2% cash buffer. Nothing here feeds back into the success criteria.

Needs data_store/rates/DTB3.csv: https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3

Usage:  python scripts/cash_rate_study.py [--jobs 8]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from quantcore.engine.backtest import with_backtest
from quantcore.engine.study import Job, default_jobs, run_jobs

sys.path.insert(0, str(Path(__file__).parent))
from regime_study import PRIMARY, ROBUST, extra, for_symbol  # noqa: E402

from regimejump.config import load_config  # noqa: E402
from regimejump.strategy import BuyAndHoldStrategy, JumpRegimeStrategy  # noqa: E402

log = logging.getLogger("cash_rate_study")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/pipeline.yaml")
    ap.add_argument("--rates", default="data_store/rates/DTB3.csv")
    ap.add_argument("--jobs", type=int, default=default_jobs())
    ap.add_argument("--out", type=Path, default=Path("docs/results"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)
    t0 = time.time()
    lam = json.loads((args.out / "summary.json").read_text())["chosen_penalty"]
    base = load_config(args.config)

    jobs = []
    for sym in (PRIMARY, *ROBUST):
        jump = with_backtest(for_symbol(base, sym, lam), cash_rate_file=args.rates)
        hold = with_backtest(for_symbol(base, sym), cash_rate_file=args.rates)
        tags = {"symbol": sym, "penalty": lam, "fill": "limit", "cash": "tbill"}
        jobs.append(Job(f"{sym}_jump_tbill", jump, JumpRegimeStrategy, extra_metrics=extra,
                        keep_daily=sym == PRIMARY, tags={**tags, "model": "jump"}))
        jobs.append(Job(f"{sym}_hold_tbill", hold, BuyAndHoldStrategy, extra_metrics=extra,
                        keep_daily=sym == PRIMARY, tags={**tags, "model": "buy_and_hold"}))
    rows = run_jobs(jobs, min(args.jobs, len(jobs)))
    for r in rows:
        if "_daily" in r:
            r["interest_earned"] = float(r["_daily"]["interest"].sum())
    runs = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    runs.to_csv(args.out / "runs_tbill.csv", index=False)
    cols = ["name", "full_sharpe", "dev_sharpe", "holdout_sharpe", "full_cagr", "full_max_drawdown",
            "time_invested", "full_total_costs"]
    log.info("done in %.0fs\n%s", time.time() - t0, runs[[c for c in cols if c in runs]].round(3).to_string())
    return 0


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())
