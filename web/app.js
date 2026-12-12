(() => {
  const M = window.MODEL, $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const HUES = [8, 45, 210, 265, 0, 330, 160, 95, 285, 125];
  const SRC = { als: "ALS", covisit: "Co-visit", popular: "Trending" };
  let user, uid, events = 0, prevSlate = [];

  // Personas
  const opts = M.personas.map((p, i) => `<option value="${i}">User #${p.id}: ${esc(p.label)}</option>`);
  opts.push(`<option value="new">New visitor (cold start)</option>`);
  $("persona").innerHTML = opts.join("");

  function poster(i) {
    const it = M.items[i], h = HUES[it.g[0]], h2 = HUES[it.g[1] ?? it.g[0]];
    return `background:linear-gradient(150deg,hsl(${h} 70% 38%),hsl(${h2} 65% 18%))`;
  }
  const genreTags = (i) => M.items[i].g.map((g) => `<span class="g" style="--h:${HUES[g]}">${M.genres[g]}</span>`).join("");

  function load() {
    const v = $("persona").value;
    if (v === "new") { uid = 100000 + Math.floor(Math.random() * 1e5); user = new REC.User([]); }
    else { const p = M.personas[+v]; uid = p.id; user = new REC.User(p.history); }
    events = 0; prevSlate = []; render();
  }

  function render() {
    const sel = $("variant").value, variant = sel === "ab" ? REC.assignVariant(uid) : sel;
    const { recs, meta } = REC.recommend(user, +$("k").value, variant);
    $("variantTag").textContent = `· variant: ${variant}${sel === "ab" ? " (A/B bucket)" : ""}`;
    const t = meta.timings;
    $("pipe").innerHTML = [
      ["candidates", `${meta.candidates} from ${REC.VARIANTS[variant].sources.map((s) => SRC[s]).join(" + ")}`],
      ["retrieve", `${t.retrieve.toFixed(1)} ms`], ["rank", REC.VARIANTS[variant].rank ? `${t.rank.toFixed(1)} ms` : "skipped"],
      ["diversify", REC.VARIANTS[variant].diversity ? `MMR λ=${REC.VARIANTS[variant].diversity}` : "off"],
    ].map(([k, v]) => `<div><span>${k}</span><b>${v}</b></div>`).join("");
    $("recs").innerHTML = recs.map((r, n) => {
      const it = M.items[r.item], isNew = prevSlate.length && !prevSlate.includes(r.item);
      const c = r.contrib ? Object.entries(r.contrib).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 3)
        .map(([f, v]) => `<span class="${v >= 0 ? "pos" : "neg"}">${f.replace(/_/g, " ")} ${v >= 0 ? "+" : ""}${v.toFixed(2)}</span>`).join("") : "";
      return `<div class="tile ${isNew ? "fresh" : ""}" data-i="${r.item}" title="Click to watch">
        <div class="poster" style="${poster(r.item)}"><span class="rank">${n + 1}</span><span class="t">${esc(it.t)}</span><span class="yr">${it.y}</span></div>
        <div class="body"><div class="tags">${genreTags(r.item)}</div><div class="why">${esc(r.reason)}</div>
        <div class="src">${r.sources.map((s) => `<i class="s-${s}">${SRC[s]}</i>`).join("")}<em>${(r.score).toFixed(3)}</em></div>
        ${c ? `<div class="contrib">${c}</div>` : ""}</div></div>`;
    }).join("");
    prevSlate = recs.map((r) => r.item);
    $("session").innerHTML = user.session.length ? [...user.session].reverse().map((i) => `<div class="mini"><i style="${poster(i)}"></i>${esc(M.items[i].t)}</div>`).join("") : `<p class="muted small">No activity yet. Click a title to start a session.</p>`;
    const aff = user.affinity(); const order = [...aff.keys()].sort((a, b) => aff[b] - aff[a]).filter((g) => aff[g] > 0).slice(0, 6);
    $("taste").innerHTML = order.length ? order.map((g) => `<div class="bar"><span>${M.genres[g]}</span><div><i style="width:${(aff[g] / aff[order[0]]) * 100}%;background:hsl(${HUES[g]} 70% 55%)"></i></div><em>${Math.round(aff[g] * 100)}%</em></div>`).join("") : `<p class="muted small">Cold start: trending items fill the slate until you interact.</p>`;
    $("histN").textContent = `(${user.history.length})`;
    $("history").innerHTML = [...user.history].reverse().slice(0, 40).map((i) => `<span style="${poster(i)}" title="${esc(M.items[i].t)}"></span>`).join("");
    $("stats").innerHTML = [["titles", M.train.items], ["training users", M.train.users.toLocaleString()], ["training events", M.train.events.toLocaleString()],
      ["ranker AUC", M.train.auc], ["live events", events]].map(([k, v]) => `<div><b>${v}</b><span>${k}</span></div>`).join("");
  }

  $("recs").addEventListener("click", (e) => { const tile = e.target.closest(".tile"); if (!tile) return; user.watch(+tile.dataset.i); events++; render(); });
  ["persona"].forEach((id) => $(id).addEventListener("change", load));
  ["variant", "k"].forEach((id) => $(id).addEventListener("change", () => { prevSlate = []; render(); }));

  // Offline eval table + weights
  const NAMES = { popularity: "Popularity baseline", als: "ALS only (1-stage)", two_stage: "Two-stage ranker", two_stage_diverse: "Two-stage + MMR diversity" };
  const best = Math.max(...Object.values(M.eval).map((r) => r["recall@10"]));
  $("evalTbl").querySelector("tbody").innerHTML = Object.entries(M.eval).map(([v, r]) => `<tr class="${r["recall@10"] === best ? "best" : ""}"><td>${NAMES[v]}</td><td>${r["recall@10"].toFixed(3)}</td><td>${r["ndcg@10"].toFixed(3)}</td><td>${r["hit@10"].toFixed(3)}</td><td>${(r.coverage * 100).toFixed(1)}%</td><td>${r.diversity.toFixed(3)}</td><td>${r.p50_ms.toFixed(1)} ms</td></tr>`).join("");
  const e = M.eval; const lift = (a, b) => Math.round(((e[a]["recall@10"] / e[b]["recall@10"]) - 1) * 100);
  $("evalNote").textContent = `Two-stage ranking lifts Recall@10 by +${lift("two_stage", "als")}% over ALS alone and +${lift("two_stage", "popularity")}% over popularity. The diversity variant trades ${Math.abs(lift("two_stage_diverse", "two_stage"))}% recall for +${Math.round((e.two_stage_diverse.diversity / e.two_stage.diversity - 1) * 100)}% slate diversity, which is the kind of trade-off an online A/B test settles.`;
  const W = M.ranker.w, mx = Math.max(...W.map(Math.abs));
  $("weights").innerHTML = M.features.map((f, j) => `<div class="bar"><span>${f.replace(/_/g, " ")}</span><div class="mid"><i class="${W[j] >= 0 ? "p" : "n"}" style="width:${(Math.abs(W[j]) / mx) * 50}%"></i></div><em>${W[j].toFixed(3)}</em></div>`).join("");

  load();
})();
