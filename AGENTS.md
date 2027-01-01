# AGENTS.md — Avellaneda-Stoikov-Market-Making

Draft for review. Not committed. Facts below were checked on `main` at `92a53d6` (2026-11-27) through the GitHub API. Public repo. The README calls the project "mm-sim".

## Purpose and thesis

A study of Avellaneda-Stoikov market making, first in the paper's simulation and then replayed second by second on Kalshi's 15-minute Bitcoin markets (KXBTC15M, settled on the BRTI index). It asks whether quoting around an inventory-adjusted price, and around a BTC-based fair value, earns spread while controlling inventory. The honest arc of the project: early replays looked good, but the market price forecasts settlement better than the model, a same-second fill check leaked look-ahead, and with a lagged mid and real-trade fills the edge shrinks. The README says the goal is to show how look-ahead bias, stale-quote adverse selection, and jump risk appear in an Avellaneda-Stoikov market maker, and that it is not production-ready.

## HARD RULES for agents

1. **Keys:** the Kalshi API key id and private key PEM are read from a gitignored `.env` (`KALSHI_API_KEY_ID`, `KALSHI_PRIVATE_KEY_PATH`). Keep the PEM outside the repo. Never put keys in code, commits, or chat. `.env`, `*.pem`, and `data/` are gitignored.
2. **No look-ahead:** quotes must use the previous second's market price (`mkt[i-1]`). The README records that using the same second's last trade made k = 0 look like Sharpe 1.8; with a lagged mid it loses money.
3. **Report out-of-sample honestly:** use chronological splits or walk-forward. The README notes the single 70/30 split was misleading.
4. **Review:** Zach reviews before anything merges. Work on a branch or PR.
5. **Log long work:** keep a running log of steps, commands, and results.
6. No preregistration or holdout lock exists in this repo (none found). Do not tune on test data.

## Repo map

- `avellaneda_stoikov/`: `model.py` (reservation price, optimal spread, fill probability), `params.py`, `simulate.py` (`run_session`, `run_many`, inventory cap), `strategies.py` (inventory vs symmetric).
- `run_experiments.py`: reproduces the paper comparison and gamma sweep, writes `figures/`.
- `fetch_brti.py`: downloads BRTI history through Kalshi's CF Benchmarks passthrough (`--probe`, `--start`, `--end`). `analyze_brti.py`: volatility stats.
- `fair_value.py`: probability a window settles Up. `calibrate_fair_value.py`: Brier calibration, baselines, sigma sweep.
- `fetch_kalshi_trades.py`: caches KXBTC15M trades and per-market edges under `data/`. `trade_vs_fair.py`, `pool_edges.py` (edge and Brier by bucket, blend sweep, walk-forward).
- `replay_as.py`: second-by-second AS replay on Kalshi windows. `mc_sim.py`: Monte Carlo stress tests. `make_plots.py`: Sharpe vs k and min_vol plots.
- `tests/`: `test_model.py`, `test_simulate.py`, `test_fair_value.py`.
- Figures: `figures/`, plus `sharpe_vs_k.png` and `sharpe_vs_min_vol.png` at the root. Results are written up in `README.md`.

## Setup, test, run

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: py -3.12 -m venv .venv, then .venv\Scripts\activate
pip install -e ".[dev]"
pytest
python run_experiments.py   # prints the table and writes figures/
```

Python 3.10 or newer (`pyproject.toml`). The `data` extra adds pandas, which the data scripts import.

Data pipeline (order inferred from what each script reads and writes):

1. `python fetch_brti.py --probe`, then `python fetch_brti.py --start 2026-10-28 --end 2026-10-31` writes `data/brti/YYYY-MM-DD.csv`. Needs the Kalshi key in `.env`.
2. `python analyze_brti.py` prints the volatility table.
3. `python calibrate_fair_value.py` prints calibration and baseline tables and saves `figures/calibration.png`.
4. `python fetch_kalshi_trades.py` lists KXBTC15M markets closing 2026-10-21 to 2026-11-01 (UTC) and writes per-market edge files to `data/edges/*.parquet`, skipping markets already cached. It uses the public Kalshi API base `https://api.elections.kalshi.com/trade-api/v2`.
5. `python replay_as.py` reads `data/edges/`. Module constants: K = 150.0, A = 0.05, MAX_Q = 10.
6. `python mc_sim.py` runs the Monte Carlo stress tests (K = 150.0, MAX_Q = 10).
7. `python make_plots.py` draws the Sharpe vs k and Sharpe vs min_vol figures from hardcoded result lists.

The README does not document command lines for steps 5–7 or for `pool_edges.py` (which has no `__main__` block), so check the scripts before running them.

## Model and conventions

- Reservation price r = s − q·γ·σ²·(T − t); total spread γ·σ²·(T − t) + (2/γ)·ln(1 + γ/k); fill chance per step A·e^(−kδ)·dt.
- On Kalshi, prices are probabilities in [0, 1], and PnL is cash plus inventory times the settlement outcome (0 or 1).
- An earlier replay mixed time units (σ per second, τ as a fraction of the window), understating remaining variance by 900×. Keep σ and τ in the same time unit.
- KXBTC15M charged no maker fee as of Nov 2026 (`fee_type: quadratic`), per the README.

## Results so far

- **Paper simulation** (1,000 sessions, seed 1): inventory strategy mean P&L 65.04, std 6.63; symmetric mean 67.80, std 13.70. About half the P&L risk for ~4% lower mean P&L.
- **Inventory caps:** cap 3 cuts std of final inventory from 2.93 to 1.91 and mean P&L from 65.04 to 63.86. One seed.
- **Fair-value calibration** (1,052 windows): Brier 0.1981 / 0.1328 / 0.0743 / 0.0309 at 10 / 5 / 2 / 1 minutes left, beating constant, base-rate, and fixed-sigma baselines. Overconfident at 10 minutes in the extreme buckets.
- **AS replay tuned on fair value:** Sharpe peaks at gamma 0.1 (0.341 in-sample). Chronological split: gamma 0.1 chosen on train (Sharpe 0.387), test Sharpe 0.240.
- **Trades vs fair value:** 40.5M trades, 1,036 markets, overall volume-weighted edge +0.26¢; favorite-longshot bias in the tails.
- **Market vs model Brier:** market 0.1155 vs model 0.1180; market better in every bucket. Sigma-window sweep: no meaningful effect, kept 1 hour. Blend walk-forward: blend beat the market on 0 of 9 days.
- **Re-centered on market mid:** leaning toward the model hurts steadily; k = 0 best on train.
- **Real-trade fills, lagged mid:** best k ≈ 0.7. At min_vol 1, k = 0.7 Sharpe 0.368 train / 0.439 test; at min_vol 50, 0.221 / 0.306. k = 0 loses (about −1.4 to −1.7). Fills still land in ~40% of seconds at min_vol 50, so queue position is optimistic.
- **Monte Carlo** (500 windows, 2 s market lag): GBM k = 0.7 Sharpe +0.489; jumps widen the worst window from −4.65 to −10.34.

## Open questions and next steps

From the README: a per-trade fill probability or back-of-queue assumption; fees, sub-second latency, and order-book queue priority are not modeled; fat tails at longer horizons; whether Coinbase or Binance prices lead BRTI. Inventory risk dominates worst-case windows (|q| averages around 7 against a cap of 10).

## Working style

Zach wants coding to be a learning experience: explain the concept, then ask him to predict the outcome before a run. He prefers detailed step-by-step prompts over code dropped into chat. He records his own predictions in his own words.
