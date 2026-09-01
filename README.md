> **⚠️ Proprietary — All Rights Reserved.** © 2026 Sandeep Grover. This repository is licensed to Sandeep Grover and may **not** be used, run, copied, modified, distributed, or used to train models without prior written permission. Public visibility does not grant a license. See [LICENSE](LICENSE).

---

# World Cup Value-Bet System (demo)

A working slice of an automated value-bet identification pipeline for football,
built around a Dixon-Coles Poisson model. This repo is a **demonstration of
approach** for the 2026 FIFA World Cup project: it runs end-to-end in demo mode
with no API keys.

```bash
pip install -r requirements.txt
python main.py          # runs the full pipeline on illustrative data
```

## Pipeline

```
historical results CSV
        |
        v
[ Dixon-Coles model ]  attack/defence + home advantage + rho low-score correction
        |  1X2 probs + full scoreline matrix
        v
[ The Odds API ]  10+ books -> de-vig (Shin / proportional) -> line-shop best price
        |
        +--> [ Polymarket Gamma ]  confirm / contradict signal (public, no key)
        |
        v
[ Expected value ]  model prob vs de-vigged fair prob -> flag +EV bets
        |
        v
[ Half-Kelly staking ]  fractional Kelly with a hard per-bet cap
        |
        v
[ Claude API ]  natural-language read on each bet
        |
        v
[ Telegram ]  formatted daily notification (scheduled on Mac Mini)
```

## Modules

| File | Purpose |
|------|---------|
| `dixon_coles.py` | MLE fit of the Dixon-Coles model with time decay; scoreline matrix + 1X2 probabilities |
| `odds.py` | De-vigging (Shin + proportional), expected value, line-shopping across books |
| `kelly.py` | Half-Kelly staking with a per-bet bankroll cap |
| `backtest.py` | Walk-forward splits, Brier score, reliability bins, CLV, ROI |
| `clients.py` | The Odds API + Polymarket Gamma + Claude interpretation layer (all with demo fallback) |
| `main.py` | End-to-end daily pipeline + Telegram formatting |

## Domain notes

- **Dixon-Coles correction**: independent Poisson underweights 0-0/1-0/0-1/1-1.
  The `rho` term re-weights exactly those scorelines and is bounded so every
  low-score probability stays positive.
- **De-vigging**: bookmaker implied probabilities sum to >1. Shin's method is
  used by default as it handles longshot bias better than proportional scaling.
- **Walk-forward, not k-fold**: matches are time-ordered, so k-fold leaks future
  information. Backtests only ever train on matches before the one predicted.
- **CLV**: closing line value is the most reliable long-run profit signal -
  beating the closing price matters more than any single result.
- **Half-Kelly**: full Kelly assumes the model is exactly right; halving the
  fraction keeps most of the growth while cutting drawdown roughly fourfold.

## Production

Keys load from `.env` (`ODDS_API_KEY`, `ANTHROPIC_API_KEY`, `TELEGRAM_BOT_TOKEN`,
`TELEGRAM_CHAT_ID`). Swap the demo training set in `main.py` for the
[martj42/international_results](https://github.com/martj42/international_results)
and [jfjelstul/worldcup](https://github.com/jfjelstul/worldcup) CSVs, then
schedule `main.py` with `schedule` or launchd on the Mac Mini.

---
Demo by Dr. Sandeep Grover. Illustrative data only.
