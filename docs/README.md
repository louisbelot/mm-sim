# mm-sim: write-ups

Each page has the model, how it was checked and what it measured. Figures are in
[`img/`](img), and the script behind each one is in [`examples/`](../examples).

## Quoting models

- [Inventory models](inventory.md): Avellaneda-Stoikov rerun against the paper's tables, the same idea on a real order book, and Gueant-Lehalle-Fernandez-Tapia solved exactly.
- [Strategies side by side](strategies.md): Four market makers over 1,000 sessions each, and a tournament where they share one queue.
- [A learned market maker](learned.md): A PPO agent written in numpy, and every bot under volatility spikes, a thinning book and informed flow.
- [Adversaries and hidden regimes](robust.md): Market making as a zero-sum game, inverse RL on a bot's quotes, and a drift the maker has to infer.

## Adverse selection

- [Informed traders and markouts](adverse-selection.md): What informed flow costs a quoter, Glosten-Milgrom and Kyle, the exact P&L split, and toxic bursts.
- [Queue position](queue-position.md): What a place in the queue is worth, in simulation and on the tape, and quoting with it in mind.
- [Latency](latency.md): Slow feeds and slow orders, and six stocks replayed with latency and rebates.
- [Clustered flow](hawkes.md): Hawkes order flow, leaning on it, the full HJB with the excitation as a state, and impulse control.
- [Hidden liquidity](hidden-liquidity.md): When the quotes themselves decide what the market maker learns.

## The real tape

- [Replaying NASDAQ](real-tape.md): Bots on a real ITCH day, the fills a replay hides, order-flow memory and the race to cancel.
- [Queue-reactive flow](queue-reactive.md): Huang, Lehalle and Rosenbaum's model fitted by counting, and how it changes through the day.
- [Microprice and order-flow imbalance](microprice.md): Stoikov's microprice with extra state, checked out of sample, and a quoter built on it.
- [Short-term alpha](alpha.md): The Cartea-Jaimungal-Penalva maker with a signal, and how fast that signal goes stale.

## Other markets

- [Pools and loss-versus-rebalancing](amm.md): A Uniswap v3 style pool against a quoter on the same price path, hedged arbitrage and dynamic fees.
- [Prediction markets](prediction-markets.md): LMSR, a constant-product pool and a Glosten-Milgrom quoter on a binary event.
- [Several correlated assets](multi-asset.md): Closed-form quotes for a book of assets, against the exact HJB.
- [ETF market making](etf.md): Hedging QQQ in its components on the tape, stale NAV, creation units and the overnight position.
- [Options market making](options.md): Quoting a SPY smile with a vega limit, the Heston version, and a correction for moving vegas.

## Many agents

- [An executor on the other side](execution.md): Almgren-Chriss and Obizhaeva-Wang schedules, finding them in the tape, and executors that hide.
- [Flash crash](flash-crash.md): A volume-paced seller, stop orders, and which circuit breakers help.
- [A market of agents](agents.md): Fundamentalists, momentum traders and institutions in one book, calibrated to an ITCH day.
- [Two market makers](duopoly.md): The dynamic game between two makers on one tick grid, solved exactly.
- [Learners that collude](collusion.md): Makers that learn their quotes, where they settle, and whether any punishment could enforce it.

## Reference

- [Usage](usage.md): Installing, writing a bot, calibrating, and the API for every model.
- [The engine](engine.md): The C++ matching engine as the book, and notes on the simulator.
- [Browser games](browser.md): How the two web pages work and how they are tested against Python.
