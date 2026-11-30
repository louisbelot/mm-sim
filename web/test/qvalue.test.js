import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import { test } from "node:test"

import { BUY, Book, SELL } from "../js/book.js"
import { Touch } from "../js/bots.js"
import { zetaSizes } from "../js/cst.js"
import { Live, QV, makers, queueRule, world } from "../js/live.js"
import { session } from "../js/market.js"
import { Queue, QueueValue } from "../js/qvalue.js"
import { mulberry32 } from "../js/rng.js"

const ref = JSON.parse(readFileSync(new URL("./queue_reference.json", import.meta.url)))

const close = (a, b, tol, what) =>
  assert.ok(Math.abs(a - b) <= tol * Math.max(1, Math.abs(b)), `${what}: ${a} vs ${b}`)

test("chain matches python to rounding", () => {
  for (const [key, sizes] of [
    ["one", false],
    ["itch", true],
  ]) {
    const want = ref.chain[key]
    assert.deepEqual(QV[key], want.qv)
    const qv = queueRule(sizes)
    for (const [a, b, ...x] of want.states) {
      qv.queue.at(a, b).forEach((v, i) => close(v, x[i], 1e-12, `${key} (${a}, ${b}) ${i}`))
    }
    close(qv.rate(0.5, 2, 1), want.rate, 1e-12, `${key} rate`)
  }
})

test("one-lot prints with nobody joining is a product of stage odds", () => {
  const [mu, th, nu] = [0.9, 0.7, 0.3]
  const q = new Queue({ pmf: [1], mu, lam: 0, theta: th, nu })
  for (let a = 0; a < 6; a++) {
    let p = mu / (mu + nu)
    for (let j = 1; j <= a; j++) p *= (mu + th * j) / (mu + th * j + nu)
    close(q.at(a, 0)[1], p, 1e-12, `clear ${a}`)
    assert.equal(q.at(a, 0)[0], 0)
  }
})

function fakeCtx() {
  const book = new Book()
  book.submit(1, BUY, 99, 5)
  book.submit(2, SELL, 102, 5)
  const sent = []
  let n = 100
  return {
    book,
    owner: 9,
    bid: 99,
    ask: 102,
    mid: 100.5,
    position: 0,
    orders: new Map(),
    sent,
    submit: (side, px) => {
      sent.push([side, px])
      return n++
    },
    cancel: () => {},
  }
}

const rule = (nu, clear) =>
  new QueueValue(new Queue({ pmf: zetaSizes(2.7, 20).pmf, mu: 0.35, lam: 1.85, theta: 0.71, nu }), -0.04, clear)

test("rule takes the better rate of improving and joining", () => {
  const seen = new Set()
  for (const [nu, clear] of [
    [1, 0],
    [1, -0.9],
    [0.15, 0],
  ]) {
    const qv = rule(nu, clear)
    const improve = qv.rate(0.5, 0, 0) > qv.rate(1.5, 5, 0)
    const ctx = fakeCtx()
    new Touch({ qv }).requote(ctx)
    assert.deepEqual(ctx.sent, improve ? [[BUY, 100], [SELL, 101]] : [[BUY, 99], [SELL, 102]])
    seen.add(improve)
  }
  assert.equal(seen.size, 2)
})

test("rule never goes behind the best", () => {
  const ctx = fakeCtx()
  new Touch({ qv: rule(0.15, -3), back: 3 }).requote(ctx)
  assert.deepEqual(ctx.sent, [
    [BUY, 99],
    [SELL, 102],
  ])
})

test("place counts others around the own order", () => {
  const ctx = fakeCtx()
  const bot = new Touch({ qv: rule(0.15, -3) })
  ctx.book.submit(50, BUY, 99, 1, { owner: 9 })
  bot.ids[BUY] = 50
  ctx.book.submit(51, BUY, 99, 1)
  ctx.book.submit(52, BUY, 99, 2)
  assert.deepEqual(bot.place(ctx, BUY, 99), [0, 5, 3])
  assert.deepEqual(bot.place(ctx, BUY, 100), [0, 0, 0])
  assert.deepEqual(bot.place(ctx, BUY, 98), [8, 0, 0])
})

test("frame by frame equals one shot with the queue value rule", () => {
  const cfg = { glft: 0.08, as: 0.003, hawkes: true, informed: false, sizes: true, thin: "value" }
  for (const seed of [3, 41]) {
    const live = new Live(seed, cfg)
    while (!live.done) live.step()
    const { flow, crowd } = world(cfg, seed)
    const { results } = session(flow, makers(cfg), mulberry32(seed), { crowd })
    for (const name of live.names) assert.deepEqual(live.ctx[name].fills, results[name].ctx.fills)
    assert.ok(live.ctx.glft.fills.length > 0)
  }
})
