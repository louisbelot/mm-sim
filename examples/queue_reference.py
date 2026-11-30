import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from book_reference import ENTRANTS, MINUTES, SIGMA, A, K, N, Q, summary

from mmsim.book import Side
from mmsim.bots import GLFT
from mmsim.flow import CSTParams, HawkesFlow, ZeroIntelligence
from mmsim.glft import Model
from mmsim.hawkes import Hawkes
from mmsim.informed import Fundamental, InformedTrader
from mmsim.qvalue import Queue, QueueValue
from mmsim.sim import Simulator
from mmsim.sizes import Sizes

SKY = CSTParams.sky_perfect()
HAWKES = Hawkes.symmetric(SKY.mu, 0.6, 0.1, 6.0)
SIZES = Sizes.itch()
WORLDS = {
    "informed": (False, True, False),
    "hawkes": (True, False, False),
    "hawkes+informed": (True, True, False),
    "sizes": (False, False, True),
    "hawkes+sizes": (True, False, True),
}
QV = {False: (0.141, -0.039, -0.613), True: (0.156, -0.044, -0.897)}
STATES = ((0, 0), (1, 0), (3, 2), (7, 5), (60, 60))
GAMES = {**ENTRANTS, "last": {"glft": None}, "value": {"glft": None}}
STATS = ("pnl", "fills", "position", "front", "markout")


def queue_rule(sizes):
    law = SIZES if sizes else Sizes.unit()
    nu, stand, clear = QV[sizes]
    return QueueValue(Queue(law, SKY.mu / law.mean, SKY.lam[0], SKY.theta[0], nu), stand, clear)


def make(game, name, sizes):
    if game == "last":
        return GLFT(Model(SIGMA, A, K, 0.08, Q), keep=1, thin=1)
    if game == "value":
        return GLFT(Model(SIGMA, A, K, 0.08, Q), keep=1, qv=queue_rule(sizes))
    return GAMES[game][name]()


def chain(sizes):
    qv = queue_rule(sizes)
    out = qv.queue.outcomes
    return {
        "qv": dict(zip(("nu", "stand", "clear"), QV[sizes], strict=True)),
        "states": [[a, b, *(float(x[a, b]) for x in out)] for a, b in STATES],
        "rate": qv.rate(0.5, 2, 1),
    }


def flow(hawkes, sizes=False):
    if not sizes:
        return HawkesFlow(SKY, HAWKES) if hawkes else ZeroIntelligence(SKY)
    if not hawkes:
        return ZeroIntelligence(SKY, sizes=SIZES)
    h = Hawkes.symmetric(SKY.mu / SIZES.mean, 0.6, 0.1, 6.0)
    return HawkesFlow(SKY, h, sizes=SIZES)


def hawkes_only(seed):
    f = flow(True)
    sim = Simulator(f, seed=seed)
    sim.seed(10_000, 10_001)
    sim.warm_up(30)
    start, n0 = sim.tape.mid[-1], len(f.markets)
    sim.warm_up(MINUTES)
    return sim.tape.mid[-1] - start, len(f.markets) - n0


def play(args):
    world, game, seed = args
    hawkes, informed, sizes = WORLDS[world]
    names = list(GAMES[game])
    random.Random(f"seats{seed}").shuffle(names)
    agents = [make(game, n, sizes) for n in names]
    if informed:
        value = Fundamental(1.0, seed=2 * seed)
        agents.append(InformedTrader(value, 1.0, seed=2 * seed + 1))
    sim = Simulator(flow(hawkes, sizes), agents, seed=seed)
    sim.seed(10_000, 10_001)
    sim.warm_up(30)
    sim.run(MINUTES)
    close = float(sim.tape.at(sim.end))
    out = {}
    for name, ctx in zip(names, sim.contexts[: len(names)], strict=True):
        fills = ctx.account.fills
        mark = sum(
            (1 if f.side == Side.BUY else -1) * f.qty * (float(sim.tape.at(f.t + 1)) - f.price)
            for f in fills
        )
        front = sum(f.ahead == 0 for f in fills)
        out[name] = (ctx.account.value(close), len(fills), ctx.account.position, front, mark)
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        dmid, markets = np.array(list(pool.map(hawkes_only, range(N), chunksize=50))).T
        hawkes = {"dmid": summary(dmid), "markets": summary(markets)}
        print("hawkes flow", hawkes)
        games = {}
        for world in WORLDS:
            for game in ("glft", "both", "last", "value"):
                jobs = [(world, game, s) for s in range(N)]
                rows = list(pool.map(play, jobs, chunksize=50))
                games[f"{world}/{game}"] = {
                    bot: {stat: summary([r[bot][j] for r in rows]) for j, stat in enumerate(STATS)}
                    for bot in GAMES[game]
                }
                print(world, game, json.dumps(games[f"{world}/{game}"]))

    out = Path(__file__).resolve().parent.parent / "web" / "test" / "queue_reference.json"
    ref = {
        "n": N,
        "hawkes": hawkes,
        "sizes": list(SIZES.pmf),
        "chain": {"one": chain(False), "itch": chain(True)},
        "games": games,
    }
    out.write_text(json.dumps(ref, indent=1) + "\n")
