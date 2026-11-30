export class Queue {
  constructor({ pmf, mu, lam, theta, nu, n = 60 }) {
    Object.assign(this, { pmf, mu, lam, theta, nu, n })
    const tail = new Float64Array(pmf.length + 2)
    for (let j = pmf.length; j >= 1; j--) tail[j] = tail[j + 1] + pmf[j - 1]
    this.tailAt = (j) => (j <= 1 ? 1 : j > pmf.length ? 0 : tail[j])
    this.solve()
  }

  solve() {
    const { n, mu, lam, theta: th, nu, pmf } = this
    const m = n + 1
    const x = Array.from({ length: m }, () => Array.from({ length: m }, () => [0, 0, 0]))
    const c = new Float64Array(m)
    const d = Array.from({ length: m }, () => [0, 0, 0])
    for (let a = 0; a <= n; a++) {
      const fill = this.tailAt(a + 1)
      for (let b = 0; b <= n; b++) {
        const clear = this.tailAt(a + 1 + b)
        const r = [mu * (fill - clear), mu * clear, 1]
        for (let k = 1; k <= Math.min(a, pmf.length); k++) {
          for (let i = 0; i < 3; i++) r[i] += mu * pmf[k - 1] * x[a - k][b][i]
        }
        if (a) for (let i = 0; i < 3; i++) r[i] += th * a * x[a - 1][b][i]
        const up = b < n ? lam : 0
        const lo = b > 0 ? -th * b : 0
        const diag = mu + th * (a + b) + up + nu - (b > 0 ? lo * c[b - 1] : 0)
        c[b] = -up / diag
        for (let i = 0; i < 3; i++) d[b][i] = (r[i] - (b > 0 ? lo * d[b - 1][i] : 0)) / diag
      }
      for (let b = n; b >= 0; b--) {
        for (let i = 0; i < 3; i++) x[a][b][i] = d[b][i] - (b < n ? c[b] * x[a][b + 1][i] : 0)
      }
    }
    this.x = x
  }

  at(ahead, behind = 0) {
    return this.x[Math.min(ahead, this.n)][Math.min(behind, this.n)]
  }
}

export class QueueValue {
  constructor(queue, stand, clear) {
    Object.assign(this, { queue, stand, clear })
  }

  value(edge, ahead, behind = 0) {
    const [s, c] = this.queue.at(ahead, behind)
    return (edge + this.stand) * s + (edge + this.clear) * c
  }

  rate(edge, ahead, behind = 0) {
    return this.value(edge, ahead, behind) / this.queue.at(ahead, behind)[2]
  }
}
