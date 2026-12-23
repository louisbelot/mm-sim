# Strategies side by side

## Four market makers, one chart

Each bot below trades alone in 1000 sessions of 60 minutes on the
zero-intelligence book, first on plain flow and then with an informed trader in
the room (market orders at 0.5 a minute whenever a private value is outside the
quotes). The sessions use the same seeds for every bot. P&L is in ticks, marked
at the close, with no inventory penalty. The PPO policy is the one trained in
[A learned market maker](learned.md#a-learned-market-maker) on calm flow only; AS and GLFT
use the gammas tuned there. `examples/strategies.py` draws it in about a minute.

![P&L per session by strategy](img/strategies.png)

| market | strategy | mean (se) | sd | 5% | median | 95% | P(loss) |
|---|---|---|---|---|---|---|---|
| calm | join the touch | 15.94 (0.55) | 17.44 | -14.0 | 18.0 | 40.5 | 0.16 |
| calm | AS, gamma 0.003 | 15.52 (0.38) | 12.09 | -6.0 | 16.0 | 34.5 | 0.09 |
| calm | GLFT, gamma 0.08 | 12.45 (0.34) | 10.62 | -6.0 | 13.0 | 29.0 | 0.10 |
| calm | PPO | 11.87 (0.28) | 9.01 | -3.5 | 12.5 | 25.0 | 0.08 |
| informed | join the touch | 10.45 (0.65) | 20.57 | -27.0 | 13.0 | 38.5 | 0.26 |
| informed | AS, gamma 0.003 | 11.05 (0.47) | 14.93 | -16.5 | 12.0 | 34.0 | 0.19 |
| informed | GLFT, gamma 0.08 | 13.13 (0.36) | 11.24 | -6.5 | 14.0 | 30.0 | 0.11 |
| informed | PPO | 10.08 (0.33) | 10.42 | -8.0 | 11.0 | 25.5 | 0.15 |

On calm flow the ranking by mean is the ranking by risk: the touch quoter makes
the most and has the widest spread of outcomes, PPO makes the least and loses
money in 8% of sessions. The informed trader takes 5.5 ticks a session from the
touch quoter and 4.5 from AS. GLFT's mean does not fall (12.45 to 13.13), and
the attribution split that would say why has not been run on this setup yet. PPO, which never saw an
informed trader in training, loses 1.8 and has the narrowest distribution in
both markets.

## A tournament

`tournament.session` puts several bots in one session against the same flow and
marks everyone at the closing mid of the tape. `standings` ranks them and pairs
each bot with its own solo run on the same seeds, so the cost of sharing the
queue is measured against the same flow instead of guessed. Seat order is
shuffled by seed. 100 sessions of 390 minutes, P&L in ticks:

| Poisson flow    | together (se) | alone | crowding (se) | sd   | mean/sd | wins | fills |
|-----------------|---------------|-------|---------------|------|---------|------|-------|
| join the touch  | 95.9 (5.5)    | 146.1 | -50.3 (14.1)  | 55.3 | 1.74    | 0.74 | 245   |
| AS, gamma 0.001 | 70.1 (1.3)    | 83.3  | -13.2 (3.0)   | 13.4 | 5.22    | 0.26 | 206   |
| GLFT            | 14.6 (1.0)    | 68.9  | -54.2 (2.0)   | 9.6  | 1.53    | 0.00 | 48    |
| GLFT + lean     | 8.5 (0.6)     | 54.6  | -46.0 (1.7)   | 5.7  | 1.49    | 0.00 | 26    |

| Hawkes flow     | together (se) | alone  | crowding (se) | sd    | mean/sd | wins | fills |
|-----------------|---------------|--------|---------------|-------|---------|------|-------|
| GLFT + lean     | 3.9 (2.7)     | -38.2  | 42.1 (7.6)    | 27.3  | 0.14    | 0.60 | 48    |
| GLFT            | -53.6 (5.1)   | -71.7  | 18.1 (9.2)    | 50.6  | -1.06   | 0.00 | 65    |
| AS, gamma 0.001 | -64.4 (6.9)   | -118.0 | 53.6 (23.9)   | 69.1  | -0.93   | 0.04 | 168   |
| join the touch  | -106.8 (23.5) | 160.0  | -266.9 (39.0) | 234.9 | -0.45   | 0.36 | 204   |

![bots alone and together on Hawkes flow](img/tournament.png)

On Poisson flow every bot makes less in company, and the two GLFT bots lose
about four fifths of their profit. Nobody has an edge there, so competition only
takes, and these two quote one tick behind the best price they see, which is now
set by the touch bot and AS. On Hawkes flow the touch bot goes from 160 alone to
-107 in company, while the leaning bot is the only one above zero and GLFT and
AS do better in company than alone. I have not
isolated why. One candidate is that the touch bot, now sharing the front of the
queue, takes the bursts that used to hit the others. The mean/sd column is per
session, not annualised.

---

[All write-ups](README.md) · Next: [A learned market maker](learned.md)
