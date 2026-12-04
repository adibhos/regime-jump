# Overnight summary (2026-12-03 → 04)

Start a new session with: *"Read OVERNIGHT_SUMMARY.md in regime-jump and continue."*

## Status

The core is split out, the pairs repo runs on it, and the jump-model strategy is built and tested. The
pre-registered SPY study was **still running at the time of writing**. If the "Study results" section below
says "pending", the run either hasn't finished or wasn't written up yet. Its output is in
`regime-jump/docs/results/` (`summary.json`, `runs.csv`, `null_runs.csv`, `regime_spy.png`), and its log is
`regime_study.log` in the Windows temp folder.

**Nothing has been pushed to GitHub.** Everything below is local commits.

## The three repos (all under `Desktop/Finance/Code/`)

| Folder | Package | State | GitHub |
|---|---|---|---|
| `quant-core` | `quantcore` | 1 commit on `main`, tag `v0.1.0`, 57 tests pass, lint clean | **Repo doesn't exist yet**; you need to create it |
| `Trading Bot` | `statarb` (pairs) | New branch `overnight/use-quantcore` (commit `c58e5eb`), 61 tests pass, lint clean | Not pushed. Sits on top of the unpushed CI commit `20caa1c` |
| `regime-jump` | `regimejump` | Commit `59ccc14` (code + pre-registration), 12 tests pass | **Repo doesn't exist yet** |

All three are installed in editable mode in `Trading Bot/.venv`, so use that Python for everything.

## 1. Core split (`quant-core`)

These moved into the core:
- the data pipeline (sources, store, universe, cleaning, validation, repair, panel);
- the strategy contract;
- the backtester, costs, orders, portfolio and report;
- the risk manager and kill switch;
- performance metrics, bootstrap and permutation tests;
- a generic study runner;
- the shared command line.

How strategies plug in:
- **Config:** a strategy subclasses `PipelineConfig` with its own sections, and `load_config(path, cls=...)`
  builds it.
- **Strategy:** a strategy passes its class to `Backtester(..., strategy_factory=...)` and may implement
  `formation_log()` to report each re-fit.
- **Command line:** a strategy calls `quantcore.cli.main(argv, prog=..., factory=..., config_cls=...)` to
  get every core command plus `backtest`.

New in the core:
- **Limit orders** (`backtest.fill: limit`):
  - placed at the signal close;
  - fill at the limit only if the next day's range trades *through* it by 2 bp;
  - if the open is already past the limit, fill at the open and pay the spread;
  - if unfilled, reprice 10 bp a day, then cross at market or cancel after N reprices;
  - risk exits always go at market;
  - every fill is labelled `market`, `limit_passive` or `limit_marketable`.
- **Fixed-universe mode** (`indices: []`) for ETF strategies.
- **Study runner:** jobs take a strategy factory, plus optional hooks for simulated markets, setup and
  extra metrics.

## 2. Pairs repo on the core (`Trading Bot`, branch `overnight/use-quantcore`)

- Only the pairs-specific code remains: config sections, formation, Kalman, signals, null, synthetic
  markets, studies and the `form` command.
- **Config moves:**
  - the spread model is now under `costs:`;
  - `group_by` is now under `backtest:`.
- **Regression check passed.** The S&P 500 BH 5% and raw 5% walk-forwards (2012–26) reproduce the saved
  results exactly:
  - +0.8808%, Sharpe 0.3732, 40 trades, $3,910.80 costs;
  - −2.7427%, Sharpe −0.1464, 881 trades, $84,031.43 costs.
- **CI now installs the core from git at `v0.1.0` first.** So the quant-core GitHub repo must exist (with
  the tag pushed) before this branch's CI can pass.

## 3. Jump-model strategy (`regime-jump`)

- **Model** (`jump_model.py`):
  - the statistical jump model, written from scratch;
  - fitted by coordinate descent with an exact dynamic-programming step and 10 random starts;
  - `online_states` uses only past data, and a test proves it.
- **Features:** EWM mean, log downside deviation and Sortino ratio at half-lives of 5, 10 and 21 days.
- **Strategy:** 98% in the ETF in the bull state, cash in the bear state.
  - Re-fitted on 10 trailing years every January and July.
  - Limit-order fills.
  - Risk limits are widened for one unhedged ETF; each change is documented in `config/pipeline.yaml`.
- **Null:** random regime timing with the model's own switching rates.
- **Benchmark:** buy and hold through the same engine.
- **Synthetic test:** in a market with planted regimes, the model was invested on 70–73% of bull days and
  0–13% of bear days. Sharpe was 1.04 vs 0.36 for buy and hold on one seed, and 0.47 vs 0.07 on another.
- **Pre-registration:** `docs/preregistration.md` was committed **before** any real-data run. It fixes:
  - λ ∈ {25, 50, 100}, chosen on SPY 2006–19;
  - 2020+ as the holdout;
  - 100 null runs, a bootstrap, a market-order comparison, and QQQ / IWM / EFA as robustness checks;
  - three success criteria.
- **Data:** SPY, QQQ, IWM and EFA since 1995, downloaded and validated through the core pipeline. All 4
  passed.

## Study results

Completed 2026-12-04 (morning session). The overnight run had died in stage 2; it was re-run in full, and
stage 1 reproduced exactly (λ = 25 chosen on dev Sharpe 0.739 / 0.643 / 0.600). Full write-up:
[`docs/results.md`](docs/results.md).

**Verdict: no reliable edge. One of the three pre-registered criteria is met.**

| Criterion | Result | Met? |
|---|---|---|
| Holdout Sharpe above buy and hold | 0.50 vs 0.78 | No |
| Null p-value ≤ 0.05 (full) | 0.16 | No |
| Bootstrap 90% Sharpe interval above 0 | [0.34, 0.99] | Yes |

- **Drawdown:** −15% vs −55% for buy and hold.
- **Full-period Sharpe:** 0.665 vs 0.638.
- **CAGR:** 6.1% vs 10.2%.
- Market orders give the same result.
- Buy and hold beats the model on QQQ, IWM and EFA (on QQQ the model wins the holdout only).
- With cash earning T-bills (a logged supplement), SPY Sharpe rises to 0.73, but the holdout still trails.

## Done in the morning session

- **quant-core `v0.2.0`:** interest on cash (`backtest.cash_rate_annual` or `backtest.cash_rate_file`, e.g.
  FRED DTB3). It is off by default, so the pairs results are unchanged. 58 core tests and 61 pairs tests pass.
  - The pairs branch still pins `v0.1.0`; regime-jump now pins `v0.2.0`.
- **regime-jump:**
  - The study's final summary step crashed on a key name (`p50`). It is fixed, and
    `--summarize-only` now rebuilds `summary.json` from the saved runs.
  - `scripts/cash_rate_study.py` was added and logged in the pre-registration change log.
  - `docs/results.md` was written.

## What you need to do (only you can)

1. **Sign back in to GitHub with the `workflow` permission** so CI files can be pushed:
   ```powershell
   "protocol=https`nhost=github.com`n" | git credential reject
   ```
   The next `git push` then opens a browser sign-in.
2. **Create two GitHub repos, `quant-core` and `regime-jump`, and pick their visibility.** If quant-core is
   private, the strategy repos' CI needs a token to install it.
3. **Then push.** I can do this once you approve:
   - quant-core `main` and tags `v0.1.0`, `v0.2.0`;
   - regime-jump `main`;
   - pairs branches `overnight/backtester` (CI commit) and `overnight/use-quantcore`.
4. **Merging into `main`** on the pairs repo still needs your OK.

## Suggested next steps

- Write a research note in the same format as the pairs note, from `docs/results.md`.
- Consider an excess-return Sharpe option in the core, now that a cash rate exists.
- **Add comparison models** (HMM, HSMM, and a jump-model/HSMM hybrid) as alternative inputs to the same
  strategy class, for a model comparison in the paper.
  This needs a **new pre-registration and a new holdout**, because 2020+ on SPY has now been seen.
