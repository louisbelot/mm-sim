# Flash crash

On 6 May 2010 a sell program that paced itself at 9% of volume met market makers
with inventory limits. Kirilenko, Kyle, Samadi and Tuzun (2017) describe the
intermediaries buying, hitting their limits and selling to each other (the "hot
potato"), which inflated volume and made the volume-paced seller sell faster.
Gao, Vytelingum, Weston, Luk and Guo (2022, arXiv 2208.13654) rebuild the day
in an agent-based model and find the crash gets deeper as the makers' inventory
limits get larger. `crash.py` sets up the same ingredients on this book and
asks which circuit breakers stop it.

The cast, all on the zero-intelligence book:

- `Maker`: quotes size 2 one tick either side of the others' mid, skewed 0.1
  tick per share of inventory. At its limit (10 shares) it stops quoting that
  side and dumps down to 4 shares with a market order, then stays off that side
  for a minute. An optional loss limit cancels everything, flattens, and sits
  out for `rest` minutes.
- `Value`: four slow fundamental traders. Each wakes on average every 3 minutes
  and buys (or sells) floor(0.5 x gap) shares, at most 10, by market order,
  where the gap is the value (the mid when the session starts) minus the mid.
- `Stops`: stop-loss sell orders, 2 shares every second tick from 3 to 59 ticks
  below the start (58 shares in all). A print at or below a trigger turns it
  into a market order (Osler 2005 on stop-loss cascades).
- The seller: `execution.Pov`, 300 shares at participation rate r, starting at
  minute 5.

The breakers live in the book. `Guard` is a `Book` with a `Rule`:

- collar: no trade more than `band` ticks from a reference, the mean trade price
  of the last 5 minutes (as in the LULD plan). A market order becomes an IOC
  limit at the band, a limit through the band is repriced to it.
- LULD: the collar, plus a limit state when no bid (or offer) is left inside the
  band. If it lasts 15 seconds, trading pauses for 5 minutes; afterwards the
  reference restarts from the new mid.
- trip and halt (the 2010 single-stock pilot): no band, but a print 10 ticks
  from the reference halts trading for 5 minutes.

During a pause the book takes cancels and non-marketable orders and rejects
anything that would trade, with a new `Reason.HALTED`. The reopening auction
comes further down. The book has no clock events of its own, so it applies the rules
lazily: when an order arrives it first works out whether a limit state should
have turned into a pause, or a pause should have ended, at the exact time that
would have happened. A test with nothing arriving for 7 minutes checks that the
pause is still recorded as 0.25 to 5.25.

## Checks

With no rule the guarded book returns the same events as `Book` on 3000 random
submits, cancels and modifies. The collar stops a 10-share sweep at the band
and cancels the rest; the reference forgets trades older than its window; a
limit state turns into a pause on time, rejects marketable orders during it and
clears if bids come back within 15 seconds. A crash run through a subclass that
checks every print against the band at that moment finds none outside.

The stop cascade has a closed form on a static book. With d shares on every
tick below the bid, s shares of stops every tick and a sell of X shares, the
sweep reaches level m with m = ceil((X + s m) / d), and the smallest fixed point
satisfies X / (d - s) <= m < X / (d - s) + d / (d - s). When s >= d there is no
fixed point and the cascade empties the book. The simulator lands on the fixed
point for six (X, d, s) cases, including two runaways.

## Results

300 sessions of 90 minutes per cell, the same seeds in every column. A crash is
a print at least 30 ticks below the value. `examples/flash_crash.py` runs about
17,000 sessions in seven minutes.

![Flash crash](img/flash_crash.png)

| rate r | 0.15 | 0.25 | 0.30 | 0.35 | 0.40 | 0.45 | 0.50 | 0.60 |
|---|---|---|---|---|---|---|---|---|
| P(crash), no breaker | 0.00 | 0.01 | 0.03 | 0.07 | 0.31 | 0.88 | 1.00 | 1.00 |
| collar | 0.00 | 0.00 | 0.00 | 0.05 | 0.26 | 0.87 | 1.00 | 1.00 |
| LULD | 0.00 | 0.00 | 0.02 | 0.04 | 0.26 | 0.86 | 1.00 | 1.00 |
| trip and halt | 0.00 | 0.00 | 0.01 | 0.05 | 0.27 | 0.87 | 1.00 | 1.00 |

The market has a tipping point. Between r = 0.35 and 0.45 the chance of a crash
goes from 7% to 88%. None of the breakers moves that curve by more than about
two standard errors. They do
change how deep the crash goes once it starts:

| at r = 0.45 | median drop | 90% | makers' P&L | seller's cost/share | pauses | minutes halted | median recovery | pauses, no seller |
|---|---|---|---|---|---|---|---|---|
| none | 83.5 | 120.6 | -4567 | 40.85 | 0 | 0 | 21.4 | 0 |
| collar | 67.5 | 80.5 | -2620 | 34.11 | 0 | 0 | 25.4 | 0 |
| LULD | 77.0 | 101.0 | -2735 | 39.97 | 6.10 | 29.7 | 24.3 | 0.003 |
| trip and halt | 79.5 | 101.6 | -2926 | 41.28 | 6.19 | 30.1 | 26.7 | 0.003 |

The plain collar does best, and the pauses add almost nothing on top of it.
After each pause the reference restarts from the crashed mid, so the next band
starts 10 ticks lower and the price walks down a band at a time. The pauses also
fire on the way back up: a recovering stock has no offers inside its upper band
either, and a pause then blocks the value buyers, which is why recovery is a few
minutes slower with any breaker (the traced session in the top left chart shows
both). LULD keeps the stock halted for 30 of the 90 minutes.

A narrower band does cut the crash, at a price paid on calm days:

| LULD band | median drop | P(crash) | pauses, crash | pauses, no seller | minutes halted, no seller |
|---|---|---|---|---|---|
| 5 | 36.5 | 0.65 | 7.05 | 0.267 | 1.34 |
| 10 | 77.0 | 0.86 | 6.10 | 0.003 | 0.02 |
| 20 | 87.5 | 0.88 | 4.19 | 0 | 0 |
| 40 | 82.5 | 0.88 | 3.14 | 0 | 0 |

Taking ingredients out at r = 0.45, with no breaker:

| | median drop | P(crash) |
|---|---|---|
| everything | 83.5 | 0.88 |
| no stops | 19.5 | 0.03 |
| makers stop at the limit but never dump | 89.2 | 0.88 |
| no stops, no dumping | 19.5 | 0.03 |
| no makers | 59.5 | 0.81 |

The stops are what turn a heavy seller into a crash, though they add up to only
58 shares against the seller's 300. Dumping at the limit makes no difference
here. The makers as a whole make the crash deeper (59.5 ticks without them),
and the deeper the more inventory they are allowed to take:

| maker limit | 4 | 6 | 8 | 10 | 14 | 20 | 30 | 50 | none |
|---|---|---|---|---|---|---|---|---|---|
| median drop | 53.0 | 69.5 | 73.8 | 83.5 | 105.5 | 123.0 | 127.0 | 127.0 | 127.0 |
| makers' P&L | -897 | -2072 | -3123 | -4567 | -8352 | -12949 | -16729 | -17793 | -17763 |

That is the same direction as Gao et al. One mechanism that fits is the volume
feedback in Kirilenko et al.: the POV seller sells r / (1 - r) = 0.82 shares for
every share anyone else trades, and every share a maker buys on the way down is
volume. A seller on a fixed clock tests that reading in the next section.

Bug found on the way: with zero latency, two makers at their limits could dump
into each other's freshly reposted bids forever, a hot potato with no clock
running, and the limit-6 runs hung. The one-minute cool-off after a dump fixes
it; a test runs the seed that hung.

## A reopening auction, and the volume feedback

The pauses above reject anything marketable. Real halts end differently: orders
queue during the halt and the stock reopens with a single-price cross. Nasdaq's
halt cross picks the price that pairs the most shares, then the one that leaves
the smallest imbalance, then the one nearest the reference price. If that price
falls outside the auction collars, or market orders would be left unfilled, the
halt is extended by five minutes and the collar widens toward the imbalance.

`auction.py` is that rule on its own. `clearing(bids, asks, ref, lo, hi)` takes
both sides as (price, shares) with `None` for a market order, builds the demand
curve D(p) (market buys plus bids at or above p) and the supply curve S(p) from
two cumulative sums and `searchsorted`, and ranks every tick in the collar by
(-min(D, S), |D - S|, |p - ref|, p). `pairs` walks both sides in priority order
and returns who trades with whom. `extension` says whether the halt has to be
extended and which side of the collar moves.

`Guard` gets it with `Rule(auction=True)`. During a halt an order that would
cross the visible book is held aside instead of rejected; everything else rests
as usual, so the book the background flow sees stays uncrossed. Held orders can
be cancelled or modified. At the end of the halt (worked out lazily, at the exact
end time, like the pauses) the guard clears the held orders against the book,
prints every pair at the one price, puts unfilled held limits on the book and
cancels unfilled market orders. The cross price becomes the new reference. The
collar is the band (or the trip size) around the frozen reference, it widens by
one band per extension, and after six extensions the stock reopens without one.
`Guard.indicative()` is the price, size and imbalance the cross would have now.

Two things had to change around it. Agents that sell by market order sized from
their position (stops, the value traders, the executors, a maker dumping
inventory) would resend the same shares every time they woke during a halt,
because a held order has not filled yet; they now subtract what they already have
working (`Context.working`). And the cancels for unfilled held orders come out of
whatever command happens to trigger the reopen, so the simulator now routes a
cancel to the owner of the order, not to the sender of the command. The first
study run died with a KeyError on exactly that, and two tests (an agent's order,
and a background-flow order cancelled during an agent's command) fail without
the fix.

Checks: `clearing` against a brute-force loop over every price on 300 random
books with market orders and collars; two hand-worked books where the imbalance
and then the reference decide the price; `pairs` on a book with a market order
at the front. On the guard: held orders leave the visible book alone, an IOC
during a halt is cancelled, a reopen prints one price and leaves a clean book, a
market sell bigger than every bid extends the halt twice with the collar moving
down 95 then 92 and then crosses 8 shares at 90 and cancels the other 12, and on
60 random halts the cross volume equals min(D, S) at the cross price, the book
audits clean and the unfilled market shares are max(market buys - cross, 0) plus
the same for sells. A full crash session with the auction keeps every agent's
position equal to its fills.

At r = 0.45, 300 sessions a row (the first, second and fourth rows are the same
sessions as the table above, and they reproduce it exactly):

| | median drop | P(crash) | seller's cost/share | shares sold | makers' P&L | minutes halted | extensions | shares crossed | lowest cross below value |
|---|---|---|---|---|---|---|---|---|---|
| none | 83.5 | 0.88 | 40.85 | 300 | -4567 | 0 | | | |
| LULD | 77.0 | 0.86 | 39.97 | 300 | -2735 | 29.7 | | | |
| LULD + auction | 42.5 | 0.79 | 21.36 | 200 | -497 | 55.8 | 8.39 | 108.6 | 26.5 |
| trip | 79.5 | 0.87 | 41.28 | 300 | -2926 | 30.1 | | | |
| trip + auction | 56.2 | 0.85 | 28.07 | 269 | -834 | 50.2 | 6.58 | 150.2 | 41.5 |

(Shares crossed is the mean over sessions with a cross; the last column is the
median of value minus the lowest cross price.)

The auction halves the median drop under LULD and cuts the makers' loss by five.
The value buyers' orders now meet the sellers at one price instead of being
turned away, and stop orders that fire during a halt wait for the cross instead
of hitting whatever bids are left. The cost is time: the stock is halted for 56
of 90 minutes, mostly in extensions (8.4 a session), because the cross keeps
landing below the collar or leaving market sells unfilled. The seller only gets
200 of its 300 shares done, which is part of why its cost per share halves. With
no seller the auction changes nothing: same median drop, crash rate and makers'
P&L.

| rate r | 0.15 | 0.25 | 0.30 | 0.35 | 0.40 | 0.45 | 0.50 | 0.60 |
|---|---|---|---|---|---|---|---|---|
| LULD | 0.00 | 0.00 | 0.02 | 0.04 | 0.26 | 0.86 | 1.00 | 1.00 |
| LULD + auction | 0.00 | 0.00 | 0.03 | 0.07 | 0.27 | 0.79 | 0.88 | 0.92 |
| trip | 0.00 | 0.00 | 0.01 | 0.05 | 0.27 | 0.87 | 1.00 | 1.00 |
| trip + auction | 0.00 | 0.00 | 0.02 | 0.05 | 0.22 | 0.85 | 0.98 | 0.99 |

The tipping point does not move. Above it the LULD auction takes 7 to 12 points
off the crash probability, the trip rule's auction almost nothing.

![Halt auction](img/halt_auction.png)

The maker-limit curve was left with a question: is the crash deeper with bigger
limits because the makers' trades are volume, and the POV seller sells 0.82
shares for every share of volume? `crash.run(clock=...)` swaps the POV seller for
one that sells the same 300 shares on a fixed clock, in even slices every 6
seconds over 34.1 minutes (the POV seller's median finishing time at limit 10).
No breaker, same seeds:

| maker limit | 4 | 6 | 8 | 10 | 14 | 20 | 30 | 50 | none |
|---|---|---|---|---|---|---|---|---|---|
| POV median drop | 53.0 | 69.5 | 73.8 | 83.5 | 105.5 | 123.0 | 127.0 | 127.0 | 127.0 |
| POV minutes to finish | 38.8 | 36.3 | 35.4 | 34.1 | 33.6 | 33.6 | 33.7 | 33.7 | 33.7 |
| POV volume | 869 | 924 | 949 | 980 | 1031 | 1065 | 1098 | 1112 | 1112 |
| clock median drop | 83.5 | 49.8 | 47.2 | 52.2 | 64.8 | 69.5 | 69.5 | 69.5 | 69.5 |
| clock P(crash) | 0.78 | 0.64 | 0.66 | 0.71 | 0.71 | 0.71 | 0.71 | 0.71 | 0.71 |
| POV P(crash) | 0.77 | 0.84 | 0.86 | 0.88 | 0.88 | 0.88 | 0.88 | 0.88 | 0.88 |

Most of the slope is the feedback. From limit 8 to no limit the POV crash goes
from 73.8 to 127 ticks; on the fixed clock it goes from 47.2 to 69.5. Bigger
limits add 163 shares of volume and the POV seller finishes almost two minutes
sooner. A smaller rise survives on the clock, so the makers' own dumps still
deepen the crash. Limit 4 runs the other way: there the makers trade least, the
POV seller slows to 38.8 minutes, and the clock seller, which does not slow
down, crashes the price further.

Two more controls on the makers, no breaker, POV at 0.45:

| makers | median drop | P(crash) | makers' P&L | shares dumped |
|---|---|---|---|---|
| one-minute cool-off (as above) | 83.5 | 0.88 | -4567 | 31.2 |
| no cool-off, 12 ms entry latency | 69.5 | 0.82 | -3569 | 29.2 |
| 60 ms | 64.5 | 0.77 | -3157 | 26.8 |
| 300 ms | 56.5 | 0.78 | -3015 | 26.9 |
| 1.2 s | 53.5 | 0.77 | -2754 | 28.9 |

Latency alone stops the hot potato: two makers can no longer dump into each
other's reposted bids in zero time, and no run hangs. Slower makers also lose
less and the crash is shallower.

| loss limit (ticks below the peak) | none | 160 | 80 | 40 | 20 | 10 |
|---|---|---|---|---|---|---|
| median drop | 83.5 | 66.5 | 50.5 | 37.5 | 31.5 | 30.2 |
| P(crash) | 0.88 | 0.88 | 0.87 | 0.75 | 0.54 | 0.50 |
| makers' P&L | -4567 | -1973 | -1058 | -512 | -289 | -181 |
| kills a session (5 makers) | 0 | 12.8 | 17.0 | 21.1 | 26.2 | 30.4 |

A kill switch here flattens the maker and sits it out for five minutes. The
tighter it is, the earlier the makers leave and the smaller the inventory they
dump, and both the crash and the makers' losses shrink. At a 10-tick limit the
median drop (30.2) is below the no-makers case in the ingredients table (59.5);
why makers that keep stepping in and out do better than no makers at all is
still open.

`examples/halt_auction.py` runs about 21,000 sessions in 11 minutes on 16 cores.

---

[All write-ups](README.md) · Next: [A market of agents](agents.md)
