// Online serving tier in JS: mirrors streamrec/service.py using the exported artefacts.
(() => {
  const M = window.MODEL;
  const NI = M.items.length, F = M.V[0].length, NG = M.genres.length;
  const G = M.items.map((it) => { const v = new Float32Array(NG); it.g.forEach((g) => (v[g] = 1)); return v; });
  const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
  const VtV = (() => { const A = Array.from({ length: F }, () => new Float64Array(F)); for (const v of M.V) for (let i = 0; i < F; i++) for (let j = 0; j < F; j++) A[i][j] += v[i] * v[j]; return A; })();

  function solve(A, b) { // Gaussian elimination with partial pivoting
    const n = b.length, a = A.map((r, i) => [...r, b[i]]);
    for (let c = 0; c < n; c++) {
      let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(a[r][c]) > Math.abs(a[p][c])) p = r;
      [a[c], a[p]] = [a[p], a[c]];
      for (let r = c + 1; r < n; r++) { const f = a[r][c] / a[c][c]; for (let k = c; k <= n; k++) a[r][k] -= f * a[c][k]; }
    }
    const x = new Float64Array(n);
    for (let r = n - 1; r >= 0; r--) { let s = a[r][n]; for (let k = r + 1; k < n; k++) s -= a[r][k] * x[k]; x[r] = s / a[r][r]; }
    return x;
  }
  // ALS fold-in: (VᵀV + Vᵢᵀ(C−I)Vᵢ + λI) x = Vᵢᵀ C p
  function foldIn(items) {
    if (!items.length) return new Float64Array(F);
    const c = 1 + M.alpha, A = VtV.map((r) => Float64Array.from(r)), b = new Float64Array(F);
    for (const i of items) { const v = M.V[i]; for (let p = 0; p < F; p++) { b[p] += c * v[p]; for (let q = 0; q < F; q++) A[p][q] += (c - 1) * v[p] * v[q]; } }
    for (let p = 0; p < F; p++) A[p][p] += M.reg;
    return solve(A, b);
  }

  class User {
    constructor(history = []) { this.history = []; this.session = []; this.genreCounts = new Float32Array(NG); this.vec = new Float64Array(F); history.forEach((i) => this.watch(i, false)); this.vec = foldIn(this.history); }
    watch(i, refold = true) { this.history.push(i); this.session.push(i); if (this.session.length > 5) this.session.shift(); G[i].forEach((v, g) => (this.genreCounts[g] += v)); if (refold) this.vec = foldIn(this.history); }
    affinity() { const s = this.genreCounts.reduce((a, b) => a + b, 0); return s ? this.genreCounts.map((x) => x / s) : this.genreCounts; }
    sessionGenres() { const v = new Float32Array(NG); this.session.forEach((i) => G[i].forEach((x, g) => (v[g] += x))); const s = v.reduce((a, b) => a + b, 0); return s ? v.map((x) => x / s) : v; }
  }

  const VARIANTS = {
    popularity: { sources: ["popular"], rank: false, diversity: 0 },
    als: { sources: ["als"], rank: false, diversity: 0 },
    two_stage: { sources: ["als", "covisit", "popular"], rank: true, diversity: 0 },
    two_stage_diverse: { sources: ["als", "covisit", "popular"], rank: true, diversity: 0.15 },
  };
  const popOrder = [...M.pop.keys()].sort((a, b) => M.pop[b] - M.pop[a]);

  function recommend(user, k, variant) {
    const t0 = performance.now(); const cfg = VARIANTS[variant]; const seen = new Set(user.history);
    const cands = new Map(); const add = (i, s) => { if (seen.has(i)) return; if (!cands.has(i)) cands.set(i, new Set()); cands.get(i).add(s); };
    const als = M.V.map((v) => dot(v, user.vec)); const cov = new Map();
    if (cfg.sources.includes("als")) [...als.keys()].sort((a, b) => als[b] - als[a]).slice(0, M.n_candidates.als + seen.size).forEach((i) => add(i, "als"));
    if (cfg.sources.includes("covisit")) [...user.session].reverse().forEach((src, rec) => M.covisit[src].slice(0, M.n_candidates.covisit / 2).forEach(([j, c]) => { if (!seen.has(j)) { add(j, "covisit"); cov.set(j, (cov.get(j) || 0) + c / (1 + rec)); } }));
    if (cfg.sources.includes("popular")) popOrder.slice(0, M.n_candidates.popular + seen.size).forEach((i) => add(i, "popular"));
    const t1 = performance.now();
    const items = [...cands.keys()]; const aff = user.affinity(), sg = user.sessionGenres(), act = Math.log1p(user.history.length);
    const R = M.ranker; let feats = null, scores;
    if (cfg.rank) {
      feats = items.map((i) => { const g = G[i], gs = g.reduce((a, b) => a + b, 0) || 1, src = cands.get(i);
        return [als[i], Math.log1p(cov.get(i) || 0), M.pop[i], dot(aff, g) / gs, dot(sg, g) / gs, act, +src.has("als"), +src.has("covisit"), +src.has("popular")]; });
      scores = feats.map((x) => 1 / (1 + Math.exp(-(x.reduce((s, v, j) => s + ((v - R.mu[j]) / R.sigma[j]) * R.w[j], 0) + R.b))));
    } else scores = items.map((i) => (cfg.sources[0] === "popular" ? M.pop[i] : als[i]));
    const t2 = performance.now();
    let order;
    if (cfg.diversity > 0) {
      const mn = Math.min(...scores), rg = Math.max(...scores) - mn || 1, s = scores.map((x) => (x - mn) / rg);
      const covered = new Float32Array(NG); const pool = new Set(items.keys()); order = [];
      while (pool.size && order.length < k) { let best = -1, bv = -Infinity; for (const j of pool) { const v = s[j] - (cfg.diversity * dot(G[items[j]], covered)) / Math.max(order.length, 1); if (v > bv) { bv = v; best = j; } } order.push(best); pool.delete(best); G[items[best]].forEach((x, g) => (covered[g] += x)); }
    } else order = [...scores.keys()].sort((a, b) => scores[b] - scores[a]).slice(0, k);
    const recs = order.map((j) => {
      const i = items[j], src = cands.get(i);
      const contrib = feats ? Object.fromEntries(M.features.map((f, q) => [f, ((feats[j][q] - R.mu[q]) / R.sigma[q]) * R.w[q]])) : null;
      let reason = "Trending now";
      if (src.has("covisit") && user.session.length) { const best = user.session.reduce((b, s) => ((M.covisit[s].find(([x]) => x === i) || [0, 0])[1] > (M.covisit[b].find(([x]) => x === i) || [0, 0])[1] ? s : b), user.session[0]); if (M.covisit[best].some(([x]) => x === i)) reason = `Because you watched “${M.items[best].t}”`; else if (src.has("als") && user.history.length) reason = `Matches your taste for ${M.items[i].g.map((g) => M.genres[g]).join(", ")}`; }
      else if (src.has("als") && user.history.length) reason = `Matches your taste for ${M.items[i].g.map((g) => M.genres[g]).join(", ")}`;
      return { item: i, score: scores[j], sources: [...src], reason, contrib };
    });
    return { recs, meta: { candidates: items.length, timings: { retrieve: t1 - t0, rank: t2 - t1, rerank: performance.now() - t2 } } };
  }

  function similar(i, k = 6) {
    const v = M.V[i], n = Math.sqrt(dot(v, v)) || 1;
    return M.V.map((w, j) => [j, j === i ? -1 : dot(v, w) / (n * (Math.sqrt(dot(w, w)) || 1))]).sort((a, b) => b[1] - a[1]).slice(0, k);
  }

  function assignVariant(uid) { // FNV-1a stand-in for the server's sha256 bucketing
    let h = 0x811c9dc5; for (const ch of `ranker_v2:${uid}`) { h ^= ch.charCodeAt(0); h = Math.imul(h, 16777619); } return (h >>> 0) / 4294967296 < 0.5 ? "two_stage" : "two_stage_diverse";
  }

  window.REC = { User, recommend, similar, assignVariant, VARIANTS, G };
})();
