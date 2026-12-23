# mm-sim

[![tests](https://github.com/louisbelot/mm-sim/actions/workflows/tests.yml/badge.svg)](https://github.com/louisbelot/mm-sim/actions/workflows/tests.yml)

A market-making research lab in Python. Bots quote into a limit order book, and
the lab measures where their P&L comes from: spread, adverse selection or
inventory. The flow can be simulated, or it can be a real day of NASDAQ ITCH
messages. Orders can be matched by the C++ engine from
[orderbook](https://github.com/louisbelot/orderbook).

**[Play against the bot in your browser](https://louisbelot.github.io/mm-sim/)**,
or watch [four market makers share a book](https://louisbelot.github.io/mm-sim/book.html).

![P&L per session for four market makers, on calm flow and with an informed trader](docs/img/strategies.png)

Four market makers over the same 1,000 one-hour sessions. On calm flow, whoever
takes the most risk earns the most. Add an informed trader and the bot that
always joins the best price drops from 15.9 to 10.5 ticks a session, while the
Gueant-Lehalle-Fernandez-Tapia quoter holds at 13.

## Some results

- **The Avellaneda-Stoikov paper reproduces.** At gamma 0.1 the inventory
  strategy earns 64.9 with a standard deviation of 6.6, against 65.0 and 6.6 in
  the paper. [Inventory models](docs/inventory.md)
- **Simulated flow is too kind.** On CSCO's real tape, joining the touch earns
  0.51 cents a share in spread and loses 0.73 to adverse selection. The Poisson
  model calibrated to the same day shows no adverse selection at all.
  [Replaying NASDAQ](docs/real-tape.md)
- **A better flow model closes most of that gap.** A queue-reactive model with
  every rate read off the feed lands within 0.04 cents a share of the tape's
  P&L. [Queue-reactive flow](docs/queue-reactive.md)
- **Five stocks hedge most of QQQ.** MSFT, AMAT, AAPL, AMZN and GOOGL remove 88%
  of its one-minute variance out of sample. [ETF market making](docs/etf.md)
- **Q-learners settle above the competitive spread** without being told to, and
  further above it when they remember the rival's last quote.
  [Learners that collude](docs/collusion.md)

## Quick start

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

On Windows the folder is `.venv/Scripts`. Python 3.10+, numpy and scipy.

```python
from mmsim.bots import AvellanedaStoikov
from mmsim.flow import CSTParams, ZeroIntelligence
from mmsim.sim import Simulator

bot = AvellanedaStoikov(gamma=0.001, sigma=1.0, k=3.6)
sim = Simulator(ZeroIntelligence(CSTParams.sky_perfect()), [bot], seed=1)
sim.seed(10_000, 10_001)  # best bid and ask, in ticks
sim.warm_up(30)           # minutes of flow before the bot starts
sim.run(390)
ctx = sim.contexts[0]
ctx.pnl(), ctx.position, len(ctx.account.fills)  # (27.0, 2, 208)
```

A bot is a subclass of `Agent` with `on_book`, `on_fill` or `on_timer`. The rest
of the API is in [Usage](docs/usage.md).

## Write-ups

| Topic | Pages |
|---|---|
| Quoting models | [Inventory models](docs/inventory.md) · [Strategies side by side](docs/strategies.md) · [A learned market maker](docs/learned.md) · [Adversaries and hidden regimes](docs/robust.md) |
| Adverse selection | [Informed traders and markouts](docs/adverse-selection.md) · [Queue position](docs/queue-position.md) · [Latency](docs/latency.md) · [Clustered flow](docs/hawkes.md) · [Hidden liquidity](docs/hidden-liquidity.md) |
| The real tape | [Replaying NASDAQ](docs/real-tape.md) · [Queue-reactive flow](docs/queue-reactive.md) · [Microprice and order-flow imbalance](docs/microprice.md) · [Short-term alpha](docs/alpha.md) |
| Other markets | [Pools and loss-versus-rebalancing](docs/amm.md) · [Prediction markets](docs/prediction-markets.md) · [Several correlated assets](docs/multi-asset.md) · [ETF market making](docs/etf.md) · [Options market making](docs/options.md) |
| Many agents | [An executor on the other side](docs/execution.md) · [Flash crash](docs/flash-crash.md) · [A market of agents](docs/agents.md) · [Two market makers](docs/duopoly.md) · [Learners that collude](docs/collusion.md) |
| Reference | [Usage](docs/usage.md) · [The engine](docs/engine.md) · [Browser games](docs/browser.md) |

The [index](docs/README.md) has a line on each page, and [DEVLOG.md](DEVLOG.md)
is the history.

## Layout

| Folder | Contents |
|---|---|
| `src/mmsim` | the book, the simulator, the bots and the models |
| `examples` | one script per figure or table |
| `tests` | checks against papers, exact solutions and a brute-force book |
| `web` | the browser games, plain JavaScript with no build step |

Run the tests with `python -m pytest` and `ruff check .`, and the page's with
`npm test` in `web/`.

## License

MIT
