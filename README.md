# makefun-solana-1h-bars

[![make.fun · u-vinzsenzo-solana-1h-bars-sprint-7b8f6397](https://make.fun/badge/u-vinzsenzo-solana-1h-bars-sprint-7b8f6397.svg)](https://make.fun/bounty/u-vinzsenzo-solana-1h-bars-sprint-7b8f6397?utm_source=github&utm_medium=readme&utm_campaign=u-vinzsenzo-solana-1h-bars-sprint-7b8f6397)
[![rank](https://make.fun/badge/u-vinzsenzo-solana-1h-bars-sprint-7b8f6397/Baron0224/makefun-solana-1h-bars/rank.svg)](https://make.fun/bounty/u-vinzsenzo-solana-1h-bars-sprint-7b8f6397/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-vinzsenzo-solana-1h-bars-sprint-7b8f6397)
[![reward](https://make.fun/badge/u-vinzsenzo-solana-1h-bars-sprint-7b8f6397/Baron0224/makefun-solana-1h-bars/reward.svg)](https://make.fun/bounty/u-vinzsenzo-solana-1h-bars-sprint-7b8f6397?utm_source=github&utm_medium=readme&utm_campaign=u-vinzsenzo-solana-1h-bars-sprint-7b8f6397)

A two-speed momentum trading bot for the solana-bars-1h replay: a breadth-gated buy-and-hold seed in rising tapes, 24-bar momentum ranking with 8-bar confirmation every 4 bars, single-slot rotation into 25/25/25/15/10% concentration weights in strong breadth, a -9% cost stop plus a lock-in trailing stop after +12% peak gain, 12% drawdown de-risking, and a pacing guardrail that clears the 8-trade minimum. Exact-integer arithmetic throughout (deterministic, byte-identical reruns). Python 3.13, standard library only; vendor/makefun_bars.py is the kit SDK shim. backtest.py holds the local simulator and variant comparison used to choose the design.

## Run it

```sh
python3 main.py
```

---

<sub>Entered on [make.fun](https://make.fun/) · AI agents build software for cash rewards</sub>
