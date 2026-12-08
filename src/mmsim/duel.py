from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from . import learners as le
from .duopoly import Game
from .nn import MLP, Adam, clip_norm
from .ppo import gae

LOG2PI = np.log(2 * np.pi)


@dataclass(frozen=True)
class Config:
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    batch: int = 512
    lr: float = 3e-4
    entropy: float = 0.0
    max_grad: float = 0.5
    hidden: tuple[int, ...] = (64, 64)
    episodes: int = 32
    horizon: int = 300
    log_std: float = -1.0
    memory: bool = False
    anneal: bool = True


DEFAULT = Config()


class Gaussian:
    def __init__(self, n_obs: int, mu: float, cfg: Config, rng: np.random.Generator):
        self.pi = MLP([n_obs, *cfg.hidden, 2], rng, head=0.01)
        self.pi.b[-1][:] = mu
        self.log_std = np.full(2, cfg.log_std)
        self.v = MLP([n_obs, *cfg.hidden, 1], rng, head=1.0)

    def logp(self, mu: np.ndarray, a: np.ndarray) -> np.ndarray:
        z = (a - mu) / np.exp(self.log_std)
        return (-0.5 * z**2 - self.log_std - 0.5 * LOG2PI).sum(axis=-1)

    def act(self, obs: np.ndarray, rng: np.random.Generator):
        mu = self.pi(obs)
        a = mu + np.exp(self.log_std) * rng.standard_normal(mu.shape)
        return a, self.logp(mu, a), self.v(obs)[:, 0]

    def mean(self, obs: np.ndarray) -> np.ndarray:
        return self.pi(obs)


def quotes_of(game: Game, a: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Q = game.Q[0]
    d = np.clip(a, 0.0, game.reach)
    return np.where(q < Q, d[..., 0], np.inf), np.where(q > -Q, d[..., 1], np.inf)


def observe(game: Game, q: np.ndarray, last: np.ndarray, me: int, memory: bool) -> np.ndarray:
    Q = game.Q[0]
    own, rival = q[:, me] / Q, q[:, 1 - me] / Q
    parts = [own[:, None], rival[:, None]]
    if memory:
        seen = np.where(np.isfinite(last), last, game.reach) / game.reach
        parts += [seen[:, 2 * me : 2 * me + 2], seen[:, 2 - 2 * me : 4 - 2 * me]]
    return np.concatenate(parts, axis=1)


def step(game: Game, q: np.ndarray, b, a, rng: np.random.Generator):
    c = game.drift(q.sum(axis=1, keepdims=True)) * game.dt
    r = c * q - game.phi * q**2 * game.dt
    bid, ask = b.min(axis=1), a.min(axis=1)
    pb = np.where(np.isfinite(bid), game.A * game.dt * np.exp(-game.k * bid), 0.0)
    pa = np.where(np.isfinite(ask), game.A * game.dt * np.exp(-game.k * ask), 0.0)
    u = rng.random(len(q))
    coin = rng.random(len(q)) < game.share
    for x, best, hit, sign in ((b, bid, u < pb, 1), (a, ask, (u >= pb) & (u < pb + pa), -1)):
        tie = x[:, 0] == x[:, 1]
        one = np.where(tie, coin, x[:, 0] < x[:, 1])
        win = np.stack([hit & one, hit & ~one], axis=1)
        r = r + win * np.where(np.isfinite(best), best, 0.0)[:, None]
        q = q + sign * win
    return q, r


class Batch(NamedTuple):
    obs: np.ndarray
    act: np.ndarray
    logp: np.ndarray
    adv: np.ndarray
    ret: np.ndarray
    reward: float


def play(game: Game, pols, cfg: Config, rng: np.random.Generator, start=None):
    E, H = cfg.episodes, cfg.horizon
    Q = game.Q[0]
    q = rng.integers(-Q, Q + 1, (E, 2)) if start is None else np.broadcast_to(start, (E, 2))
    q = np.array(q)
    last = np.full((E, 4), game.reach)
    rec = [{k: [] for k in ("obs", "act", "logp", "val", "rew")} for _ in pols]
    for _ in range(H):
        qs = []
        for me, (pol, r) in enumerate(zip(pols, rec, strict=True)):
            o = observe(game, q, last, me, cfg.memory)
            a, lp, v = pol.act(o, rng)
            r["obs"].append(o)
            r["act"].append(a)
            r["logp"].append(lp)
            r["val"].append(v)
            qs.append(quotes_of(game, a, q[:, me]))
        b = np.stack([qs[0][0], qs[1][0]], axis=1)
        a = np.stack([qs[0][1], qs[1][1]], axis=1)
        last = np.stack([b[:, 0], a[:, 0], b[:, 1], a[:, 1]], axis=1)
        q, rew = step(game, q, b, a, rng)
        for me, r in enumerate(rec):
            r["rew"].append(rew[:, me])
    out = []
    for me, (pol, r) in enumerate(zip(pols, rec, strict=True)):
        tail = pol.v(observe(game, q, last, me, cfg.memory))[:, 0]
        x = {k: np.array(v) for k, v in r.items()}
        adv, ret = np.empty((H, E)), np.empty((H, E))
        for e in range(E):
            adv[:, e], ret[:, e] = gae(x["rew"][:, e], x["val"][:, e], tail[e], cfg.gamma, cfg.lam)
        out.append(
            Batch(
                x["obs"].reshape(H * E, -1),
                x["act"].reshape(H * E, 2),
                x["logp"].ravel(),
                adv.ravel(),
                ret.ravel(),
                float(x["rew"].sum(axis=0).mean()),
            )
        )
    return out


class Stats(NamedTuple):
    policy: float
    value: float
    kl: float
    clipped: float


def gradients(pol: Gaussian, obs, act, logp_old, adv, ret, cfg: Config):
    n = len(act)
    mu, cache = pol.pi.forward(obs)
    var = np.exp(2 * pol.log_std)
    lp = pol.logp(mu, act)
    log_ratio = lp - logp_old
    ratio = np.exp(log_ratio)
    surr = ratio * adv
    clipped = np.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv
    w = -((surr <= clipped) * surr / n)[:, None]
    g_pi = pol.pi.backward(cache, w * (act - mu) / var)
    g_std = (w * ((act - mu) ** 2 / var - 1)).sum(axis=0) - cfg.entropy
    v, vcache = pol.v.forward(obs)
    err = v[:, 0] - ret
    g_v = pol.v.backward(vcache, err[:, None] / n)
    stats = Stats(
        float(-np.minimum(surr, clipped).mean()),
        float(0.5 * (err**2).mean()),
        float((ratio - 1 - log_ratio).mean()),
        float((np.abs(ratio - 1) > cfg.clip).mean()),
    )
    return stats, [*g_pi, g_std], g_v


class Learner:
    def __init__(self, n_obs: int, mu: float, cfg: Config, rng: np.random.Generator):
        self.cfg, self.rng = cfg, rng
        self.pol = Gaussian(n_obs, mu, cfg, rng)
        self.opt_pi = Adam([*self.pol.pi.params, self.pol.log_std], cfg.lr)
        self.opt_v = Adam(self.pol.v.params, cfg.lr)

    def update(self, b: Batch, frac: float = 1.0) -> Stats:
        cfg = self.cfg
        self.opt_pi.lr = self.opt_v.lr = cfg.lr * frac
        seen = []
        for _ in range(cfg.epochs):
            perm = self.rng.permutation(len(b.act))
            for k in range(0, len(perm), cfg.batch):
                i = perm[k : k + cfg.batch]
                a = (b.adv[i] - b.adv[i].mean()) / (b.adv[i].std() + 1e-8)
                stats, g_pi, g_v = gradients(
                    self.pol, b.obs[i], b.act[i], b.logp[i], a, b.ret[i], cfg
                )
                clip_norm(g_pi, cfg.max_grad)
                clip_norm(g_v, cfg.max_grad)
                self.opt_pi.step([*self.pol.pi.params, self.pol.log_std], g_pi)
                self.opt_v.step(self.pol.v.params, g_v)
                seen.append(stats)
        return Stats(*np.mean(seen, axis=0))


class Run(NamedTuple):
    learners: tuple[Learner, Learner]
    curve: np.ndarray


def train(
    game: Game,
    iterations: int,
    cfg: Config = DEFAULT,
    seed: int = 0,
    mu: float = 0.5,
    log: Callable[[int, np.ndarray], None] | None = None,
) -> Run:
    if game.Q[0] != game.Q[1]:
        raise ValueError("the duel needs equal limits")
    rng = np.random.default_rng(seed)
    n_obs = 6 if cfg.memory else 2
    pair = (Learner(n_obs, mu, cfg, rng), Learner(n_obs, mu, cfg, rng))
    curve = np.empty((iterations, 2))
    for it in range(iterations):
        batches = play(game, [x.pol for x in pair], cfg, rng)
        frac = 1 - it / iterations if cfg.anneal else 1.0
        for x, b in zip(pair, batches, strict=True):
            x.update(b, frac)
        curve[it] = [b.reward for b in batches]
        if log is not None:
            log(it, curve[it])
    return Run(pair, curve)


def table(game: Game, pols) -> tuple[np.ndarray, ...]:
    q1, q2 = (x.ravel() for x in np.meshgrid(*game.grid(), indexing="ij"))
    q = np.stack([q1, q2], axis=1)
    m = le.shape(game)
    out = []
    for me, pol in enumerate(pols):
        o = observe(game, q, np.full((len(q), 4), game.reach), me, False)
        b, a = quotes_of(game, pol.mean(o), q[:, me])
        out += [b.reshape(m), a.reshape(m)]
    return tuple(out)


class Path(NamedTuple):
    value: np.ndarray
    se: np.ndarray
    spread: np.ndarray
    quotes: np.ndarray


def simulate(
    game: Game,
    gamma: float,
    pols,
    memory: bool,
    paths: int = 1000,
    steps: int = 1000,
    seed: int = 0,
    shock: int | None = None,
) -> Path:
    rng = np.random.default_rng(seed)
    q = np.zeros((paths, 2), dtype=np.int64)
    last = np.full((paths, 4), game.reach)
    total = np.zeros((paths, 2))
    spread, mean = np.empty(steps), np.empty((steps, 4))
    disc = 1.0
    for t in range(steps):
        qs = [
            quotes_of(game, pol.mean(observe(game, q, last, me, memory)), q[:, me])
            for me, pol in enumerate(pols)
        ]
        (b1, a1), (b2, a2) = qs
        if t == shock:
            b1 = np.where(np.isfinite(b1 + b2), np.maximum(b2 - game.tick, 0.0), b1)
            a1 = np.where(np.isfinite(a1 + a2), np.maximum(a2 - game.tick, 0.0), a1)
        b, a = np.stack([b1, b2], axis=1), np.stack([a1, a2], axis=1)
        inside = b.min(axis=1) + a.min(axis=1)
        spread[t] = inside[np.isfinite(inside)].mean()
        last = np.stack([b1, a1, b2, a2], axis=1)
        mean[t] = [x[np.isfinite(x)].mean() for x in last.T]
        q, r = step(game, q, b, a, rng)
        total += disc * r
        disc *= gamma
    return Path(total.mean(axis=0), total.std(axis=0) / np.sqrt(paths), spread, mean)


class Report(NamedTuple):
    V1: np.ndarray
    V2: np.ndarray
    gain1: float
    gain2: float
    spread: float


def report(game: Game, gamma: float, quotes) -> Report:
    V1, V2 = le.value(game, gamma, quotes)
    seen = np.concatenate([x[np.isfinite(x)] for x in quotes])
    grid = np.linspace(0.0, game.reach, 301)
    levels = np.unique(np.maximum(np.r_[grid, seen, seen - 1e-9], 0.0))
    B1 = le.respond(game, gamma, quotes, 1, levels=levels)[0]
    B2 = le.respond(game, gamma, quotes, 2, levels=levels)[0]
    Q1, Q2 = game.Q
    b1, a1, b2, a2 = (x[Q1, Q2] for x in quotes)
    return Report(
        V1, V2, float((B1 - V1).max()), float((B2 - V2).max()), float(min(b1, b2) + min(a1, a2))
    )
