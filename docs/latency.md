# Latency

So far a bot saw every change to the book the moment it happened, and its
orders reached the book the moment it sent them. `Latency` takes that away. It
uses the split hftbacktest uses, three legs per agent: `feed` (market data from
the exchange to the bot), `entry` (orders from the bot to the matching engine)
and `response` (acks and fill reports back to the bot), plus an optional
`jitter`, an extra exponential delay with that mean on every leg. Each leg is
first in, first out, like a TCP session, so jitter can bunch messages up but
never reorders them.

```python
from mmsim.sim import Latency

lag = Latency(feed=0.1, entry=0.05, response=0.05)  # minutes, like the rest of the clock
sim = Simulator(flow, [bot, insider], latency={bot: lag})
```

With latency, what the bot knows and what the exchange knows come apart.
`ctx.orders` is the bot's own view: an order is in it from the moment it is
sent, `acked` once the acceptance comes back and `canceling` once a cancel is on
its way. `ctx.position` changes when a fill report arrives. The exchange books
the fill in `ctx.account` when it happens and `Fill.t` is that time, so P&L and
markouts measure what actually happened. A fill on an order whose cancel was
already in flight is marked `stale`: the bot lost the race to cancel.

The delayed feed is a replica. A bot with feed latency gets its own copy of the
book, and every command that reaches the exchange (background flow, other
agents, its own orders) is replayed on that copy `feed` later. The matching
engine is deterministic, so the same commands in the same order give the same
book. A test runs an hour of flow and checks that at every update the lagged
copy equals the exchange book from `feed` earlier, five levels deep on both
sides. `ctx.book`, `ctx.bid`, `ctx.ask` and `ctx.mid` all read the copy. With
no latency the bot reads the exchange book directly and nothing is queued, and
the sessions behind the earlier tables come out the same, fill for fill.

![what latency costs](img/latency_cost.png)

The clock is in minutes and the CST flow changes the book about 38 times a
minute, once every 1.6 seconds; the mid moves every 24 seconds. Seconds of
latency would be absurd on a real exchange, where a liquid book changes every
few microseconds, but what matters is latency against the time between book
events, and 10 seconds here is about six of them. Both bots run with keep = 1
against the informed trader from before, 200 sessions of 390 minutes per row,
the same latency on all three legs:

| one-way latency | GLFT, gamma 0.3 | stale fills | GLFT, noise only | join the touch |
|-----------------|-----------------|-------------|------------------|----------------|
| 0               | 58.2 (1.9)      | 0           | 67.0 (1.3)       | -44.9 (5.3)    |
| 0.5 s           | 54.1 (1.9)      | 1.4%        | 65.5 (1.2)       | -40.9 (5.3)    |
| 1 s             | 49.0 (2.1)      | 2.9%        | 63.3 (1.5)       | -41.6 (5.1)    |
| 2 s             | 37.4 (1.9)      | 5.4%        | 60.4 (1.4)       | -51.6 (5.5)    |
| 5 s             | 22.4 (2.0)      | 11.2%       | 53.2 (1.4)       | -64.7 (5.2)    |
| 10 s            | 0.7 (2.6)       | 17.5%       | 47.6 (1.3)       | -60.6 (5.5)    |
| 20 s            | -19.5 (3.2)     | 24.5%       | 38.4 (1.7)       | -64.3 (5.2)    |
| 30 s            | -33.3 (3.8)     | 28.9%       | 36.5 (1.8)       | -58.4 (5.0)    |

Mean P&L per session in ticks (standard error). The zero row is the keep = 1
row of the queue table, rerun through the new code. Against informed flow GLFT
gives up about 10 ticks per second of latency over the first two seconds, then
about 4 per second, and is at break-even by ten seconds. Without informed flow the same ten seconds cost 19 ticks, so most
of the damage is adverse selection made worse. The stale fills are the bad
ones: up to 10 seconds of latency, five minutes later they are down 0.24 to
0.59 ticks per lot while the rest are up about 0.40. At 30 seconds one GLFT session in five goes past its 5-lot
limit at some point, because the fills that take it over are still on their way
when it decides to keep quoting. The touch quoter is already losing to the
informed trader, and the extra 15 to 20 ticks it loses is two to three standard
errors.

Which leg matters? GLFT again, with 10 seconds on one leg at a time:

| 10 s on          | informed flow | noise only  | stale fills, informed |
|------------------|---------------|-------------|-----------------------|
| nothing          | 58.2 (1.9)    | 67.0 (1.3)  | 0                     |
| feed             | 20.6 (2.6)    | 56.1 (1.4)  | 0                     |
| entry            | 21.8 (2.2)    | 51.9 (1.5)  | 21.9%                 |
| response         | 52.8 (1.8)    | 63.5 (1.4)  | 0                     |
| feed 5, entry 5  | 24.9 (2.3)    | 55.4 (1.2)  | 11.4%                 |
| all three        | 0.7 (2.6)     | 47.6 (1.3)  | 17.5%                 |

Feed and entry latency cost the same, and splitting ten seconds between them
costs about as much as putting it all on one. What matters is the time from a
change in the market to the bot's order acting on it, which is what trading
firms call tick-to-trade. Only entry latency produces stale fills: with a slow
feed the cancel goes out late but lands at once, so the loss is just as large
and the stale flag never sees it. Counting lost cancel races measures half the
problem. Response latency is cheap here, since it only delays when the bot
learns about its own fills and skews for them.

## Latency and rebates on the real tape

The replay's zero latency is impossible, so here is the six-symbol table with
latency and rebates. Feed and entry each take the same one-way delay. The rebate
columns are scenarios: 0.18 and 0.305 cents a share, the range a 2024 IEX filing
gives for Nasdaq's displayed-add tiers. I could not confirm the December 2019
schedule, and a bot this small would not reach the top tier. The bot only posts,
so the net is exact arithmetic on the same run. Cents per share, twelve 30-minute
sessions:

| symbol | one way | gross (se)     | spread | adverse | shares  | $/session | net, 0.18 | net, 0.305 |
|--------|---------|----------------|--------|---------|---------|-----------|-----------|------------|
| CSCO   | 0       | -0.117 (0.112) | 0.514  | -0.727  | 11,550  | -13.5     | 0.063     | 0.188      |
| CSCO   | 100 us  | -0.228 (0.065) | 0.357  | -0.577  | 14,029  | -32.0     | -0.048    | 0.077      |
| CSCO   | 1 ms    | -0.296 (0.071) | 0.350  | -0.593  | 13,290  | -39.3     | -0.116    | 0.009      |
| CSCO   | 10 ms   | -0.276 (0.060) | 0.346  | -0.588  | 12,684  | -35.1     | -0.096    | 0.029      |
| INTC   | 0       | -0.256 (0.055) | 0.509  | -0.718  | 20,668  | -53.0     | -0.076    | 0.049      |
| INTC   | 100 us  | -0.284 (0.057) | 0.331  | -0.699  | 23,909  | -67.8     | -0.104    | 0.021      |
| INTC   | 1 ms    | -0.271 (0.054) | 0.310  | -0.666  | 23,448  | -63.5     | -0.091    | 0.034      |
| INTC   | 10 ms   | -0.305 (0.052) | 0.299  | -0.680  | 21,966  | -66.9     | -0.125    | 0.000      |
| CMCSA  | 0       | 0.112 (0.062)  | 0.514  | -0.658  | 14,003  | 15.6      | 0.292     | 0.417      |
| CMCSA  | 100 us  | 0.061 (0.053)  | 0.362  | -0.572  | 14,743  | 9.0       | 0.241     | 0.366      |
| CMCSA  | 1 ms    | -0.089 (0.071) | 0.325  | -0.582  | 14,418  | -12.8     | 0.091     | 0.216      |
| CMCSA  | 10 ms   | -0.097 (0.086) | 0.326  | -0.599  | 13,591  | -13.2     | 0.083     | 0.208      |
| MSFT   | 0       | -0.361 (0.095) | 0.537  | -0.765  | 41,181  | -148.7    | -0.181    | -0.056     |
| MSFT   | 100 us  | -0.369 (0.115) | 0.278  | -0.585  | 52,901  | -195.2    | -0.189    | -0.064     |
| MSFT   | 1 ms    | -0.436 (0.073) | 0.220  | -0.581  | 56,323  | -245.5    | -0.256    | -0.131     |
| MSFT   | 10 ms   | -0.436 (0.076) | 0.206  | -0.600  | 54,152  | -236.2    | -0.256    | -0.131     |
| AAPL   | 0       | -0.962 (0.254) | 0.674  | -1.962  | 84,215  | -810.3    | -0.782    | -0.657     |
| AAPL   | 100 us  | -1.288 (0.156) | 0.428  | -1.742  | 99,409  | -1280.6   | -1.108    | -0.983     |
| AAPL   | 1 ms    | -1.435 (0.153) | 0.276  | -1.662  | 104,667 | -1501.6   | -1.255    | -1.130     |
| AAPL   | 10 ms   | -1.535 (0.201) | 0.175  | -1.734  | 96,385  | -1479.5   | -1.355    | -1.230     |
| QQQ    | 0       | -0.353 (0.198) | 0.529  | -0.661  | 33,529  | -118.3    | -0.173    | -0.048     |
| QQQ    | 100 us  | -0.164 (0.060) | 0.132  | -0.303  | 87,404  | -143.5    | 0.016     | 0.141      |
| QQQ    | 1 ms    | -0.184 (0.063) | 0.083  | -0.260  | 125,228 | -230.9    | -0.004    | 0.121      |
| QQQ    | 10 ms   | -0.178 (0.039) | 0.075  | -0.278  | 124,636 | -221.9    | 0.002     | 0.127      |

Read the dollars, because the cents mislead. Latency makes adverse selection look
better on every row, and QQQ's loss per share halves while its fills go up almost
fourfold. Both are accounting. A slow quote sits at a price the market has left, a
real order crosses it, and the fill is already through the mid when it happens, so
the loss lands in the spread term (0.529 down to 0.075 on QQQ) and never reaches
the markout. Dollars per session are worse at every latency on all six symbols.

On CSCO, INTC and AAPL most of the damage is done by 100 microseconds, and on MSFT,
CMCSA and QQQ by 1 ms. Going from 1 ms to 10 ms changes little anywhere. That fits
the gap measurement: a gap closes in a median of 71 microseconds, so a zero-latency
bot reprices inside the gap and anything slower reacts after the fact.

The rebate is about as large as what the bot loses. At 0.18 cents only CMCSA is
clearly positive across latencies. At 0.305 CSCO, INTC, CMCSA and, once it is slow,
QQQ are at or above zero, while MSFT and AAPL lose at every latency.
`examples/replay_costs.py` prints the table in about 4 minutes.

---

[All write-ups](README.md) · Next: [Clustered flow](hawkes.md)
