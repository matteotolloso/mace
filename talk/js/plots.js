/* Animated versions of the paper's Figs. 2-6 (and three schematics), drawn with D3.
 *
 * Data: window.PAPER_DATA, written by scripts/extract_data.py with the paper's own loaders
 * and statistics; nothing is recomputed here except the layout. Styling follows
 * papers/iclr27/figures/common.py: protocol colours, signal markers and line styles, faded
 * AU/EU in calibration panels (CAL_ALPHA), log axes for RMSE and ENCE.
 *
 * Every figure is a list of steps. Step 0 plays when its slide opens; step k plays when the
 * k-th `.fragment.step` placeholder of the slide is shown (see index.html). Result figures are
 * laid out 900 units wide, to sit next to the numbered findings.
 */
(function () {
  "use strict";
  const D = window.PAPER_DATA;
  const PROTOCOLS = ["HF-only", "LF→HF"];
  const SIGNALS = ["AU", "EU", "TU"];
  const PCOL = { "HF-only": "#009099", "LF→HF": "#c0443d" };
  const SCOL = { AU: "#2f6fc0", EU: "#e8952f", TU: "#1d6b3a" };
  const KCOL = { system: "#6f4e9c", energy: "#a6761d" };
  const DASH = { AU: "10,4", EU: "2.5,4", TU: null };
  const CAL = { AU: 0.35, EU: 0.35, TU: 1 };
  const INK = "#222222", MUTED = "#6b6b6b", GRID = "#e6e6e6", FAINT = "#f4f4f2", DIM = 0.14;
  const FS = { tick: 19, label: 21, title: 21, legend: 19, letter: 24 };
  const fmt = d3.format("~g");
  let UID = 0;
  const uid = (p) => `${p}-${++UID}`;

  // ------------------------------------------------------------------ helpers

  function tr(sel, anim, dur = 700, delay = 0, ease = d3.easeCubicOut) {
    return anim ? sel.transition().duration(dur).delay(delay).ease(ease) : sel.interrupt();
  }

  function text(g, x, y, str, o = {}) {
    return g.append("text").attr("x", x).attr("y", y).text(str)
      .attr("font-size", o.size || FS.label).attr("fill", o.color || INK)
      .attr("text-anchor", o.anchor || "start").attr("font-weight", o.weight || 400)
      .attr("dominant-baseline", o.baseline || "auto").attr("font-style", o.italic ? "italic" : null)
      .attr("transform", o.rotate ? `rotate(${o.rotate},${x},${y})` : null);
  }

  const halo = (t) => t.attr("paint-order", "stroke").attr("stroke", "white").attr("stroke-width", 7).attr("stroke-linejoin", "round");

  function title(g, x, y, letter, str, size = FS.title) {
    const t = g.append("text").attr("x", x).attr("y", y).attr("fill", INK);
    if (letter) t.append("tspan").text(letter + " ").attr("font-weight", 800).attr("font-size", FS.letter);
    t.append("tspan").text(str).attr("font-size", size).attr("font-weight", 500);
    return t;
  }

  function xAxis(g, X, y, ticks, format = fmt) {
    g.append("g").attr("class", "ax").attr("transform", `translate(0,${y})`)
      .call(d3.axisBottom(X).tickValues(ticks).tickSize(6).tickPadding(6).tickFormat(format));
  }

  function yAxis(g, Y, x, ticks, format = fmt) {
    g.append("g").attr("class", "ax").attr("transform", `translate(${x},0)`)
      .call(d3.axisLeft(Y).tickValues(ticks).tickSize(6).tickPadding(6).tickFormat(format));
  }

  function grid(g, scale, ticks, a, b, vertical) {
    g.append("g").selectAll("line").data(ticks).join("line")
      .attr(vertical ? "x1" : "y1", (d) => scale(d)).attr(vertical ? "x2" : "y2", (d) => scale(d))
      .attr(vertical ? "y1" : "x1", a).attr(vertical ? "y2" : "x2", b)
      .attr("stroke", GRID).attr("stroke-width", 1.1);
  }

  function sym(sig, ms) {
    if (sig === "AU") return { d: d3.symbol(d3.symbolCircle, Math.PI * (ms / 2) ** 2)(), rot: 0 };
    if (sig === "EU") return { d: d3.symbol(d3.symbolSquare, (ms * 0.86) ** 2)(), rot: 0 };
    return { d: d3.symbol(d3.symbolSquare, (ms * 0.8) ** 2)(), rot: 45 };
  }

  function marker(g, sig, x, y, ms, color, o = {}) {
    const s = sym(sig, ms);
    const outer = g.append("g").attr("transform", `translate(${x},${y})`);
    const path = outer.append("path").attr("d", s.d)
      .attr("transform", `rotate(${s.rot}) scale(${o.scale ?? 1})`)
      .attr("fill", o.hollow ? "white" : color).attr("stroke", o.hollow ? color : "white")
      .attr("stroke-width", o.hollow ? 2.4 : 1.2);
    return { outer, path, rot: s.rot };
  }

  const grow = (m, anim, delay = 0, dur = 550) =>
    tr(m.path, anim, dur, delay, d3.easeBackOut.overshoot(1.6)).attr("transform", `rotate(${m.rot}) scale(1)`);

  function legend(svg, items, cx, y, size = FS.legend, gap = 24) {
    const g = svg.append("g");
    let x = 0;
    for (const it of items) {
      const gi = g.append("g").attr("transform", `translate(${x},0)`);
      let w = 0;
      if (it.line) {
        gi.append("line").attr("x1", 0).attr("x2", 32).attr("stroke", it.color)
          .attr("stroke-width", it.width || 3).attr("stroke-dasharray", it.dash || null);
        w = 39;
      } else if (it.patch) {
        gi.append("rect").attr("x", 0).attr("y", -9).attr("width", 28).attr("height", 18)
          .attr("fill", it.color).attr("opacity", it.opacity ?? 1);
        w = 35;
      } else if (it.sig) {
        marker(gi, it.sig, 9, 0, 15, it.color, { hollow: it.hollow });
        w = 24;
      }
      gi.append("text").attr("x", w).attr("dominant-baseline", "central").attr("font-size", size)
        .attr("fill", INK).text(it.label);
      x += w + it.label.length * size * 0.56 + gap;
    }
    g.attr("transform", `translate(${cx - (x - gap) / 2},${y})`);
    return g;
  }

  function logTicks(lo, hi, max = 5) {
    const all = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500];
    let t = all.filter((v) => v >= lo && v <= hi);
    if (t.length > max) t = t.filter((v) => [0.01, 0.1, 1, 10, 100, 1000].includes(v) || ([0.2, 2, 20].includes(v) && t.length <= max + 2));
    if (t.length > max) t = t.filter((v) => [0.01, 0.1, 1, 10, 100].includes(v));
    return t;
  }

  /* Epoch sweep: panels whose data group is clipped up to the current epoch. */
  function sweepPanel(g, X, top, bottom) {
    const id = uid("clip");
    const rect = g.append("clipPath").attr("id", id).append("rect")
      .attr("x", X.range()[0] - 12).attr("y", top - 40).attr("height", bottom - top + 80).attr("width", 0);
    const data = g.append("g").attr("clip-path", `url(#${id})`);
    const cursor = g.append("line").attr("y1", top).attr("y2", bottom).attr("stroke", "#8a8a8a")
      .attr("stroke-width", 1.4).attr("opacity", 0);
    return {
      g, data,
      set(e, moving) {
        const x = Math.min(X(e), X.range()[1] + 12);
        rect.attr("width", Math.max(0, x - (X.range()[0] - 12)));
        cursor.attr("x1", X(e)).attr("x2", X(e)).attr("opacity", moving ? 1 : 0);
      },
    };
  }

  function sweeper(panels, label, describe) {
    const set = (e, moving) => {
      panels.forEach((p) => p.set(e, moving));
      if (label) label.text(describe(e));
    };
    return (from, to, dur, anim, delay = 0) => {
      if (!anim) { set(to, false); return; }
      set(from, false);
      (label || panels[0].data).transition(uid("sweep")).delay(delay).duration(dur).ease(d3.easeLinear)
        .tween("epoch", () => (t) => set(from + (to - from) * t, t < 1))
        .on("end", () => set(to, false));
    };
  }

  /* One smoothed series with its band; returns the group (for focusing). */
  function series(parent, X, Y, ser, style, splitAt) {
    const g = parent.append("g").attr("opacity", style.alpha);
    const pts = ser.epoch.map((e, i) => ({ e, m: ser.mean[i], lo: ser.lo[i], hi: ser.hi[i] }));
    const parts = splitAt == null ? [pts] : [pts.filter((p) => p.e < splitAt), pts.filter((p) => p.e >= splitAt)];
    const ok = (v) => Number.isFinite(v) && (Y.base ? v > 0 : true);
    for (const part of parts) {
      if (!part.length) continue;
      g.append("path").datum(part)
        .attr("d", d3.area().defined((p) => ok(p.lo) && ok(p.hi)).x((p) => X(p.e)).y0((p) => Y(p.lo)).y1((p) => Y(p.hi)))
        .attr("fill", style.color).attr("opacity", 0.13);
      g.append("path").datum(part)
        .attr("d", d3.line().defined((p) => ok(p.m)).x((p) => X(p.e)).y((p) => Y(p.m)))
        .attr("fill", "none").attr("stroke", style.color).attr("stroke-width", style.width)
        .attr("stroke-dasharray", style.dash).attr("stroke-linecap", "round");
    }
    return g;
  }

  function arrowDefs(svg, color) {
    const id = uid("arrow");
    svg.append("defs").append("marker").attr("id", id).attr("viewBox", "0 0 10 10").attr("refX", 8)
      .attr("refY", 5).attr("markerWidth", 7).attr("markerHeight", 7).attr("orient", "auto-start-reverse")
      .append("path").attr("d", "M0,0 L10,5 L0,10 z").attr("fill", color);
    return `url(#${id})`;
  }

  function rng(seed) {
    return function () {
      seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const normal = (r) => Math.sqrt(-2 * Math.log(r() || 1e-12)) * Math.cos(2 * Math.PI * r());

  const FIGS = {};

  // ------------------------------------------------------------------ paper Fig. 2

  FIGS.final = {
    w: 900, h: 640,
    build(svg) {
      const F = D.final, H = 640, tests = ["System-ID", "System-OOD", "Energy-ID", "Energy-OOD"];
      const slot = {}, bands = [];
      let y = 0;
      for (const t of tests) {
        const ys = [];
        for (const p of PROTOCOLS) {
          for (const s of SIGNALS) { slot[t + p + s] = y; ys.push(y); y -= 0.42; }
          y -= 0.25;
        }
        bands.push({ t, c: d3.mean(ys), top: ys[0] + 0.3, bot: ys[ys.length - 1] - 0.3 });
        y -= 0.45;
      }
      const base = H - 36;
      const Y = d3.scaleLinear().domain([bands[3].bot - 0.1, bands[0].top + 0.1]).range([base, 84]);
      legend(svg, [
        { sig: "AU", color: PCOL["HF-only"], label: "HF-only" }, { sig: "AU", color: PCOL["LF→HF"], label: "LF→HF" },
        { sig: "AU", color: MUTED, label: "AU" }, { sig: "EU", color: MUTED, label: "EU" }, { sig: "TU", color: MUTED, label: "TU" },
      ], 500, 14);
      bands.forEach((b) => text(svg, 128, Y(b.c), b.t, { anchor: "end", baseline: "central", size: 21, color: "#333" }));
      const L = 138, gap = 16, ratios = [0.95, 1, 1.2], avail = 900 - L - 4 - 2 * gap;
      const cols = [
        { m: "RMSE", letter: "a", title: "RMSE ←", log: true, dom: [4.5, 110], ticks: [5, 10, 20, 50, 100] },
        { m: "AUSE", letter: "b", title: "AUSE ← ranking", log: false, dom: [0.125, 0.425], ticks: [0.2, 0.3, 0.4] },
        { m: "ENCE", letter: "c", title: "ENCE ← calibration", log: true, dom: [0.14, 19], ticks: [0.2, 0.5, 1, 2, 5, 10] },
      ];
      const groups = {};
      let x0 = L, highlight = null;
      cols.forEach((c, i) => {
        const w = (avail * ratios[i]) / 3.15;
        const X = (c.log ? d3.scaleLog() : d3.scaleLinear()).domain(c.dom).range([x0, x0 + w]);
        const g = svg.append("g");
        bands.forEach((b, j) => {
          if (j % 2 === 0) g.append("rect").attr("x", x0).attr("width", w).attr("y", Y(b.top))
            .attr("height", Y(b.bot) - Y(b.top)).attr("fill", FAINT);
        });
        grid(g, X, c.ticks, Y(bands[0].top + 0.1), base, true);
        xAxis(g, X, base, c.ticks);
        title(g, x0, 64, c.letter, c.title);
        const els = [];
        tests.forEach((t, ti) => PROTOCOLS.forEach((p, pi) => {
          (c.m === "RMSE" ? [null] : SIGNALS).forEach((s, si) => {
            const v = c.m === "RMSE" ? F[t][p].RMSE : F[t][p][c.m][s];
            const yy = c.m === "RMSE" ? Y(d3.mean(SIGNALS, (q) => slot[t + p + q])) : Y(slot[t + p + s]);
            const alpha = c.m === "ENCE" ? CAL[s] : 1;
            const gg = g.append("g").attr("opacity", 0);
            const line = gg.append("line").attr("x1", X(v[0])).attr("x2", X(v[0])).attr("y1", yy).attr("y2", yy)
              .attr("stroke", PCOL[p]).attr("stroke-width", 2.4);
            const ms = c.m === "RMSE" || (c.m === "ENCE" && s === "TU") ? 15 : 12;
            const mk = marker(gg, s || "AU", X(v[0]), yy, ms, PCOL[p], { scale: 0.001 });
            els.push({ gg, line, mk, X, v, s, alpha, delay: ti * 120 + pi * 55 + si * 30 });
          });
        }));
        groups[c.m] = els;
        if (c.m === "ENCE") {
          const b = bands[3];
          highlight = g.append("rect").attr("x", X(1.08)).attr("width", X(5.3) - X(1.08))
            .attr("y", Y(b.top) + 3).attr("height", Y(b.bot) - Y(b.top) - 6).attr("rx", 8)
            .attr("fill", "none").attr("stroke", "#e05a2b").attr("stroke-width", 3)
            .attr("stroke-dasharray", "8,5").attr("opacity", 0);
        }
        x0 += w + gap;
      });
      const show = (m, anim, extra = 0) => groups[m].forEach((e) => {
        tr(e.gg, anim, 250, e.delay + extra).attr("opacity", e.alpha);
        grow(e.mk, anim, e.delay + extra);
        tr(e.line, anim, 650, e.delay + extra + 120).attr("x1", e.X(e.v[1])).attr("x2", e.X(e.v[2]));
      });
      return [
        (anim) => show("RMSE", anim),
        (anim) => show("AUSE", anim),
        (anim) => groups.AUSE.forEach((e) => tr(e.gg, anim, 500).attr("opacity", e.s === "EU" ? 1 : DIM)),
        (anim) => {
          groups.AUSE.forEach((e) => tr(e.gg, anim, 500).attr("opacity", 1));
          show("ENCE", anim);
          tr(highlight, anim, 600, 1300).attr("opacity", 1);
        },
      ];
    },
  };

  // ------------------------------------------------------------------ paper Fig. 3 (script fig4)

  FIGS.rankcal = {
    w: 900, h: 620,
    build(svg) {
      const F = D.final, H = 620, top = 84, base = H - 72, L = 92, gap = 24, w = (900 - L - 6 - gap) / 2;
      const Y = d3.scaleLinear().domain([0.1, 0.42]).range([base, top]);
      const yt = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4];
      legend(svg, [
        { line: true, color: PCOL["HF-only"], label: "HF-only" }, { line: true, color: PCOL["LF→HF"], label: "LF→HF" },
        { sig: "AU", color: MUTED, label: "AU" }, { sig: "EU", color: MUTED, label: "EU" }, { sig: "TU", color: MUTED, label: "TU" },
        { sig: "AU", color: MUTED, hollow: true, label: "ID" }, { sig: "AU", color: MUTED, label: "OOD" },
      ], 470, 14, FS.legend, 20);
      const panels = {};
      [["system", "System shift", "a", "System"], ["energy", "Energy shift", "b", "Energy"]].forEach(([kind, name, letter, pre], k) => {
        const x0 = L + k * (w + gap);
        const X = d3.scaleLog().domain([0.15, 25]).range([x0, x0 + w]);
        const xt = [0.2, 0.5, 1, 2, 5, 10, 20];
        const g = svg.append("g");
        grid(g, X, xt, top, base, true);
        grid(g, Y, yt, x0, x0 + w, false);
        xAxis(g, X, base, xt);
        if (k === 0) {
          yAxis(g, Y, x0, yt, d3.format(".2f"));
          text(g, 22, (top + base) / 2, "AUSE  ← (ranking)", { rotate: -90, anchor: "middle" });
        } else {
          g.append("line").attr("x1", x0).attr("x2", x0).attr("y1", top).attr("y2", base).attr("stroke", "#444").attr("stroke-width", 1.3);
        }
        text(g, x0 + w / 2, H - 8, "ENCE  ← (calibration)", { anchor: "middle" });
        title(g, x0, 64, letter, name);
        text(g, x0 + 12, base - 12, "better", { italic: true, color: MUTED, size: 18 });
        const items = [];
        for (const s of SIGNALS) for (const p of PROTOCOLS) {
          const id = F[`${pre}-ID`][p], ood = F[`${pre}-OOD`][p];
          const a = [X(id.ENCE[s][0]), Y(id.AUSE[s][0])], b = [X(ood.ENCE[s][0]), Y(ood.AUSE[s][0])];
          const fade = CAL[s], ms = s === "TU" ? 19 : 14, color = PCOL[p];
          const grp = g.append("g").attr("opacity", fade);
          const line = grp.append("line").attr("x1", a[0]).attr("y1", a[1]).attr("x2", a[0]).attr("y2", a[1])
            .attr("stroke", color).attr("stroke-width", s === "TU" ? 3.2 : 1.8).attr("opacity", 0.75);
          const hollow = marker(grp, s, a[0], a[1], ms, color, { hollow: true, scale: 0.001 });
          const gfill = grp.append("g").attr("opacity", 0);
          const filled = marker(gfill, s, a[0], a[1], ms, color);
          const delay = (s === "TU" ? 2 : s === "EU" ? 1 : 0) * 120 + PROTOCOLS.indexOf(p) * 60;
          items.push({ s, p, grp, line, hollow, gfill, filled, a, b, fade, delay, ratio: ood.ENCE[s][0] / id.ENCE[s][0] });
        }
        const showID = (anim, d0 = 0) => items.forEach((it) => grow(it.hollow, anim, d0 + it.delay));
        const travel = (anim, d0 = 0) => items.forEach((it) => {
          tr(it.gfill, anim, 200, d0 + it.delay).attr("opacity", 1);
          tr(it.filled.outer, anim, 1500, d0 + it.delay, d3.easeCubicInOut).attr("transform", `translate(${it.b[0]},${it.b[1]})`);
          tr(it.line, anim, 1500, d0 + it.delay, d3.easeCubicInOut).attr("x2", it.b[0]).attr("y2", it.b[1]);
        });
        panels[kind] = { g, items, showID, travel };
      });
      // ENCE growth of TU from ID to OOD, annotated next to the energy-shift arrows
      const notes = panels.energy.items.filter((it) => it.s === "TU").map((it) =>
        text(panels.energy.g, it.b[0] + 16, it.b[1] + (it.p === "HF-only" ? -6 : 6), `×${it.ratio.toFixed(1)}`,
          { size: 24, weight: 800, color: PCOL[it.p], baseline: "central" }).attr("opacity", 0));
      return [
        (anim) => panels.system.showID(anim),
        (anim) => panels.system.travel(anim),
        (anim) => { panels.energy.showID(anim); panels.energy.travel(anim, 900); },
        (anim) => {
          for (const k of ["system", "energy"]) panels[k].items.forEach((it) => tr(it.grp, anim, 500).attr("opacity", it.s === "TU" ? 1 : 0.1));
          notes.forEach((n) => tr(n, anim, 500, 300).attr("opacity", 1));
        },
      ];
    },
  };

  // ------------------------------------------------------------------ paper Fig. 4 (script fig5)

  FIGS.decomposition = {
    w: 900, h: 760,
    build(svg) {
      const R = D.decomposition, H = 760, L = 92, gapX = 74, gapY = 76, top = 88, bottomPad = 58;
      const w = (900 - L - 8 - gapX) / 2, h = (H - top - bottomPad - 2 * gapY) / 3;
      legend(svg, [
        { line: true, color: KCOL.system, label: "System split" }, { line: true, color: KCOL.energy, label: "Energy split" },
        { line: true, color: MUTED, dash: DASH.AU, width: 2.4, label: "AU" }, { line: true, color: MUTED, dash: DASH.EU, width: 2.4, label: "EU" },
        { line: true, color: MUTED, label: "TU" },
      ], 300, 14);
      const label = text(svg, 900, 14, "", { anchor: "end", size: 20, color: MUTED, baseline: "central", weight: 700 });
      const panels = [], byKey = {};
      const rows = [["train", "Train set"], ["id", "ID test set"], ["ood", "OOD test set"]];
      const cols = [["AUSE", "ranking", false, "AUSE ←"], ["ENCE", "calibration", true, "ENCE ←"]];
      const letters = "abcdef";
      rows.forEach(([test, tname], r) => cols.forEach(([metric, what, log, ylab], c) => {
        const x0 = L + c * (w + gapX), y0 = top + r * (h + gapY), key = letters[2 * r + c];
        const X = d3.scaleLinear().domain([0, 400]).range([x0, x0 + w]);
        const all = [];
        for (const kind of ["system", "energy"]) for (const s of SIGNALS) all.push(...R[kind][test][metric][s].lo, ...R[kind][test][metric][s].hi);
        const fin = all.filter((v) => Number.isFinite(v) && (!log || v > 0));
        let Y, yt;
        if (log) {
          const lo = d3.min(fin) / 1.25, hi = d3.max(fin) * 1.25;
          Y = d3.scaleLog().domain([lo, hi]).range([y0 + h, y0]);
          yt = logTicks(lo, hi, 4);
        } else {
          const lo = d3.min(fin), hi = d3.max(fin), pad = (hi - lo) * 0.06;
          Y = d3.scaleLinear().domain([lo - pad, hi + pad]).range([y0 + h, y0]);
          yt = Y.ticks(3);
        }
        const g = svg.append("g");
        g.append("rect").attr("x", X(297.5)).attr("width", X(400) - X(297.5)).attr("y", y0).attr("height", h).attr("fill", "#efefec");
        grid(g, Y, yt, x0, x0 + w, false);
        g.append("line").attr("x1", X(297.5)).attr("x2", X(297.5)).attr("y1", y0).attr("y2", y0 + h)
          .attr("stroke", MUTED).attr("stroke-width", 1.1).attr("stroke-dasharray", "4,4");
        xAxis(g, X, y0 + h, [0, 100, 200, 300, 400]);
        yAxis(g, Y, x0, yt, log ? fmt : d3.format(".2~f"));
        title(g, x0, y0 - 12, key, `${tname}: ${what}`, 20);
        text(g, x0 - 60, y0 + h / 2, ylab, { rotate: -90, anchor: "middle", size: 18, color: "#444" });
        if (r === 2) text(g, x0 + w / 2, H - 4, "epoch", { anchor: "middle", size: 20 });
        if (r === 0) {
          text(g, X(150), y0 + 18, "DFT pretraining", { anchor: "middle", size: 15, color: MUTED });
          text(g, X(349), y0 + 18, "CC fine-tune", { anchor: "middle", size: 15, color: MUTED });
        }
        const p = sweepPanel(g, X, y0, y0 + h);
        const sers = [];
        for (const kind of ["system", "energy"]) for (const s of SIGNALS) {
          const alpha = metric === "ENCE" ? CAL[s] : 1;
          sers.push({ s, alpha, g: series(p.data, X, Y, R[kind][test][metric][s],
            { color: KCOL[kind], alpha, dash: DASH[s], width: metric === "ENCE" && s === "TU" ? 3.2 : 2.1 }, 300) });
        }
        panels.push(p);
        byKey[key] = { g, sers };
      }));
      const run = sweeper(panels, label, (e) => e < 299.5 ? `DFT pretraining · epoch ${Math.round(e)}` : `CC fine-tuning · epoch ${Math.round(e)}`);
      run(0, 0, 0, false);
      label.text("");
      /* Focus some panels (others dimmed); optionally emphasise one signal inside them. */
      const focus = (keys, sig) => (anim) => Object.entries(byKey).forEach(([k, v]) => {
        const on = !keys || keys.includes(k);
        tr(v.g, anim, 500).attr("opacity", on ? 1 : DIM);
        v.sers.forEach((q) => tr(q.g, anim, 500).attr("opacity", on && sig ? (q.s === sig ? 1 : 0.12) : q.alpha));
      });
      return [
        (anim) => run(0, 299.5, 5200, anim, 600),
        (anim) => run(299.5, 400, 3400, anim),
        focus(["a", "b"]), focus(["c", "e"]), focus(["d", "f"]), focus(["d", "f"], "AU"), focus(["d", "f"], "EU"), focus(null),
      ];
    },
  };

  // ------------------------------------------------------------------ paper Fig. 5 (script fig3)

  FIGS.hfstage = {
    w: 900, h: 700,
    build(svg) {
      const R = D.hf_dynamics, H = 700, L = 96, gapX = 26, gapY = 34, top = 84, bottomPad = 62;
      const w = (900 - L - 8 - gapX) / 2, h = (H - top - bottomPad - gapY) / 2;
      legend(svg, [
        { line: true, color: PCOL["HF-only"], label: "HF-only" }, { line: true, color: PCOL["LF→HF"], label: "LF→HF" },
        { line: true, color: MUTED, dash: DASH.AU, width: 2.4, label: "AU" }, { line: true, color: MUTED, dash: DASH.EU, width: 2.4, label: "EU" },
        { line: true, color: MUTED, label: "TU" },
      ], 290, 14);
      const label = text(svg, 900, 14, "", { anchor: "end", size: 20, color: MUTED, baseline: "central", weight: 700 });
      const rowsP = [[], []];
      const cols = [["system", "System-OOD", ["a", "c"]], ["energy", "Energy-OOD", ["b", "d"]]];
      const rows = [["AUSE", false, "AUSE ← (ranking)"], ["ENCE", true, "ENCE ← (calibration)"]];
      const doms = {};
      for (const [metric, log] of rows) {
        const all = [];
        for (const [kind] of cols) for (const p of PROTOCOLS) for (const s of SIGNALS) all.push(...R[kind][p][metric][s].lo, ...R[kind][p][metric][s].hi);
        const fin = all.filter((v) => Number.isFinite(v) && v > 0);
        doms[metric] = log ? [d3.min(fin) / 1.2, d3.max(fin) * 1.2] : [Math.min(0.1, d3.min(fin)), d3.max(fin) * 1.03];
      }
      cols.forEach(([kind, name, letters], c) => rows.forEach(([metric, log, ylab], r) => {
        const x0 = L + c * (w + gapX), y0 = top + r * (h + gapY);
        const X = d3.scaleLinear().domain([-5, 300]).range([x0, x0 + w]);
        const Y = (log ? d3.scaleLog() : d3.scaleLinear()).domain(doms[metric]).range([y0 + h, y0]);
        const yt = log ? [0.2, 1, 5, 20, 100].filter((v) => v >= doms[metric][0] && v <= doms[metric][1]) : [0.2, 0.4, 0.6];
        const g = svg.append("g");
        grid(g, Y, yt, x0, x0 + w, false);
        xAxis(g, X, y0 + h, r === 1 ? [0, 100, 200, 300] : [], fmt);
        if (c === 0) yAxis(g, Y, x0, yt, log ? fmt : d3.format(".1f"));
        else g.append("line").attr("x1", x0).attr("x2", x0).attr("y1", y0).attr("y2", y0 + h).attr("stroke", "#444").attr("stroke-width", 1.3);
        if (r === 0) title(g, x0, y0 - 12, letters[0], name);
        else text(g, x0 + 10, y0 + 24, letters[1], { size: FS.letter, weight: 800 });
        if (c === 0) text(g, 22, y0 + h / 2, ylab, { rotate: -90, anchor: "middle", size: 20 });
        if (r === 1) text(g, x0 + w / 2, H - 6, "epoch on accurate labels", { anchor: "middle", size: 20 });
        const p = sweepPanel(g, X, y0, y0 + h);
        for (const prot of PROTOCOLS) for (const s of SIGNALS) {
          series(p.data, X, Y, R[kind][prot][metric][s],
            { color: PCOL[prot], alpha: log ? CAL[s] : 1, dash: DASH[s], width: s === "TU" ? 3.4 : 2.3 }, null);
        }
        rowsP[r].push(p);
      }));
      const runTop = sweeper(rowsP[0], label, (e) => `epoch ${Math.max(0, Math.round(e))}`);
      const runBottom = sweeper(rowsP[1], label, (e) => `epoch ${Math.max(0, Math.round(e))}`);
      runTop(-5, -5, 0, false); runBottom(-5, -5, 0, false);
      label.text("");
      return [(anim) => runTop(-5, 300, 5000, anim, 600), (anim) => runBottom(-5, 300, 5000, anim)];
    },
  };

  // ------------------------------------------------------------------ paper Fig. 6

  FIGS.acquisition = {
    w: 900, h: 620,
    build(svg, onlyA = false) {
      const A = D.acquisition, H = 620;
      const ax0 = 86, ax1 = 470, top = 64, base = H - 104;
      const Y = d3.scaleLinear().domain([-0.3, 3.4]).range([base, top]);
      // Slide version (onlyA): AU and EU only, no TU (user 2026-12-12)
      const sigs = onlyA ? ["AU", "EU"] : SIGNALS;
      const xs = onlyA ? { "HF-only": [0, 1], "LF→HF": [2.6, 3.6] } : { "HF-only": [0, 1, 2], "LF→HF": [3.45, 4.45, 5.45] };
      const X = d3.scaleLinear().domain(onlyA ? [-0.7, 4.3] : [-0.6, 6.05]).range([ax0, ax1]);
      const g = svg.append("g");
      grid(g, Y, [0, 0.5, 1, 1.5, 2, 2.5, 3], ax0, ax1, false);
      yAxis(g, Y, ax0, [0, 1, 2, 3], d3.format("~g"));
      g.append("line").attr("x1", ax0).attr("x2", ax1).attr("y1", base).attr("y2", base).attr("stroke", "#444").attr("stroke-width", 1.3);
      g.append("line").attr("x1", ax0).attr("x2", ax1).attr("y1", Y(0)).attr("y2", Y(0)).attr("stroke", "#555").attr("stroke-width", 1.5);
      title(g, ax0 - 30, top - 26, onlyA ? "" : "a", "Held-out Energy-OOD");
      text(g, 22, (top + base) / 2, onlyA ? "gain over random acquisition (meV/atom)  →" : "gain over random (meV/atom)  →", { rotate: -90, anchor: "middle", size: 19 });
      const steps = { "HF-only": [], "LF→HF": [] };
      PROTOCOLS.forEach((p) => {
        sigs.forEach((s, i) => {
          const v = A.gains[p][s], x = X(xs[p][i]);
          text(g, x, base + 30, s, { anchor: "middle", size: 20, color: "#444" });
          // Slide version (onlyA): means only, no split dots and no intervals (user 2026-12-12)
          const dots = onlyA ? [] : v.splits.map((sv, j) => g.append("circle").attr("cx", X(xs[p][i] + (j - 2) * 0.075))
            .attr("cy", Y(0)).attr("r", 4.5).attr("fill", "#9a9a9a").attr("stroke", "white").attr("stroke-width", 0.8).attr("opacity", 0));
          const ci = onlyA ? null : g.append("line").attr("x1", x).attr("x2", x).attr("y1", Y(0)).attr("y2", Y(0))
            .attr("stroke", PCOL[p]).attr("stroke-width", 3).attr("opacity", 0);
          const gm = g.append("g").attr("opacity", 0);
          const mk = marker(gm, s, x, Y(0), 17, PCOL[p]);
          const d = i * 160;
          steps[p].push((anim) => {
            dots.forEach((dot, j) => tr(dot, anim, 700, d + j * 40).attr("opacity", 1).attr("cy", Y(v.splits[j])));
            tr(gm, anim, 200, d).attr("opacity", 1);
            tr(mk.outer, anim, 800, d, d3.easeBackOut).attr("transform", `translate(${x},${Y(v.mean)})`);
            if (ci) tr(ci, anim, 700, d + 300).attr("opacity", 1).attr("y1", Y(v.lo)).attr("y2", Y(v.hi));
          });
        });
        text(g, X(d3.mean(xs[p])), base + 66, p, { anchor: "middle", size: 22, weight: 700, color: PCOL[p] });
        // starting model's in-distribution error (Fig. 2, Energy-ID RMSE), user 2026-12-12
        if (onlyA) text(g, X(d3.mean(xs[p])), Y(0.3), `starting error: ${D.final["Energy-ID"][p].RMSE[0].toFixed(1)}`, { anchor: "middle", size: 17, weight: 600, color: PCOL[p] });
      });
      if (onlyA) return [(anim) => steps["HF-only"].forEach((f) => f(anim)), (anim) => steps["LF→HF"].forEach((f) => f(anim))];
      // (b) energy quantiles of the selected configurations, one panel per protocol
      const bx0 = 580, bx1 = 892, Q = A.quantiles, edges = Q.bins;
      const XB = d3.scaleLinear().domain([0.55, 1.0]).range([bx0, bx1]);
      const ph = 196, tops = [top, top + ph + 40];
      const stepPath = (Yb, vals) => {
        let d = `M${XB(edges[0])},${Yb(0)}`;
        vals.forEach((v, i) => { d += `L${XB(edges[i])},${Yb(v)}L${XB(edges[i + 1])},${Yb(v)}`; });
        return d + `L${XB(edges[edges.length - 1])},${Yb(0)}`;
      };
      const growPath = (sel, Yb, vals, anim, delay) => {
        if (!anim) { sel.interrupt().attr("d", stepPath(Yb, vals)).attr("opacity", 1); return; }
        sel.attr("opacity", 1).transition().delay(delay).duration(900).ease(d3.easeCubicOut)
          .attrTween("d", () => (t) => stepPath(Yb, vals.map((v) => v * t)));
      };
      const hist = [];
      PROTOCOLS.forEach((p, k) => {
        const t0 = tops[k], Yb = d3.scaleLinear().domain([0, 0.37]).range([t0 + ph, t0]);
        const gb = svg.append("g");
        grid(gb, Yb, [0, 0.1, 0.2, 0.3], bx0, bx1, false);
        yAxis(gb, Yb, bx0, [0, 0.1, 0.2, 0.3], d3.format(".1f"));
        xAxis(gb, XB, t0 + ph, k === 1 ? [0.6, 0.7, 0.8, 0.9, 1.0] : [], d3.format(".1f"));
        text(gb, bx0 - 58, t0 + ph / 2, "fraction", { rotate: -90, anchor: "middle", size: 18 });
        text(gb, bx0 + 10, t0 + 22, p, { size: 21, weight: 700, color: PCOL[p] });
        if (k === 0) title(gb, bx0 - 30, top - 26, "b", "Selected configurations");
        const rnd = gb.append("path").attr("fill", "#e9e9e7").attr("stroke", "#8c8c8c").attr("stroke-width", 1.8).attr("opacity", 0);
        const lines = SIGNALS.map((s) => gb.append("path").attr("fill", "none").attr("stroke", SCOL[s])
          .attr("stroke-width", 3).attr("stroke-dasharray", s === "EU" ? "7,4" : null).attr("opacity", 0));
        hist.push((anim) => {
          growPath(rnd, Yb, Q.random, anim, k * 300);
          SIGNALS.forEach((s, i) => growPath(lines[i], Yb, Q[p][s], anim, k * 300 + 300 + i * 150));
        });
      });
      text(svg, (bx0 + bx1) / 2, H - 52, "energy quantile within molecule", { anchor: "middle", size: 19 });
      const lg = legend(svg, [{ patch: true, color: "#d9d9d6", label: "random" }, { line: true, color: SCOL.AU, label: "AU" },
        { line: true, color: SCOL.EU, dash: "7,4", label: "EU" }, { line: true, color: SCOL.TU, label: "TU" }], 736, H - 16, 18, 14);
      lg.attr("opacity", 0);
      return [(anim) => steps["HF-only"].forEach((f) => f(anim)), (anim) => steps["LF→HF"].forEach((f) => f(anim)),
        (anim) => { hist.forEach((f) => f(anim)); tr(lg, anim, 500).attr("opacity", 1); }];
    },
  };

  // ------------------------------------------------------------------ schematics (synthetic)

  FIGS.metrics = {
    w: 1460, h: 470,
    build(svg) {
      const r = rng(7), n = 3000, err = [], unc = [];
      for (let i = 0; i < n; i++) {
        const sigma = Math.exp(0.6 * normal(r));
        err.push(Math.abs(normal(r) * sigma));
        unc.push(sigma * Math.exp(0.55 * normal(r)));
      }
      const meanErr = d3.mean(err), fr = d3.range(0, 0.985, 0.015);
      const curve = (key) => {
        const order = d3.range(n).sort((a, b) => key[a] - key[b]), pre = [0];
        order.forEach((i) => pre.push(pre[pre.length - 1] + err[i]));
        return fr.map((f) => { const k = n - Math.floor(f * n); return [f, pre[k] / k / meanErr]; });
      };
      const oracle = curve(err), byUnc = curve(unc);
      const top = 60, base = 390, lx0 = 130, lx1 = 650;
      const X = d3.scaleLinear().domain([0, 1]).range([lx0, lx1]), Y = d3.scaleLinear().domain([0, 1.05]).range([base, top]);
      const g = svg.append("g");
      grid(g, Y, [0, 0.25, 0.5, 0.75, 1], lx0, lx1, false);
      xAxis(g, X, base, [0, 0.25, 0.5, 0.75, 1]);
      yAxis(g, Y, lx0, [0, 0.25, 0.5, 0.75, 1]);
      title(g, lx0, top - 24, null, "Ranking: sparsification curve", 27);
      text(g, (lx0 + lx1) / 2, base + 64, "fraction of configurations removed", { anchor: "middle", size: 24 });
      text(g, 34, (top + base) / 2, "error of the rest", { rotate: -90, anchor: "middle", size: 24 });
      const p = sweepPanel(g, X, top, base);
      const area = p.data.append("path").datum(d3.zip(oracle, byUnc))
        .attr("d", d3.area().x((d) => X(d[0][0])).y0((d) => Y(d[0][1])).y1((d) => Y(d[1][1])))
        .attr("fill", SCOL.AU).attr("opacity", 0);
      p.data.append("path").datum(oracle).attr("d", d3.line().x((d) => X(d[0])).y((d) => Y(d[1])))
        .attr("fill", "none").attr("stroke", INK).attr("stroke-width", 3.6);
      const unl = p.data.append("path").datum(byUnc).attr("d", d3.line().x((d) => X(d[0])).y((d) => Y(d[1])))
        .attr("fill", "none").attr("stroke", SCOL.AU).attr("stroke-width", 3.6).attr("opacity", 0);
      const labs = [text(g, X(0.06), Y(0.12), "oracle: largest errors first", { size: 24 }).attr("opacity", 0),
        text(g, X(0.98), Y(0.9), "most uncertain first", { size: 24, color: SCOL.AU, anchor: "end" }).attr("opacity", 0),
        text(g, X(0.47), Y(0.55), "AUSE", { size: 32, weight: 800, color: "#1f4f8f", anchor: "middle" }).attr("opacity", 0)];
      const run = sweeper([p], null, null);
      const vp = unc.map((u) => (0.55 * u) ** 2), order = d3.range(n).sort((a, b) => vp[a] - vp[b]);
      const bins = d3.range(15).map((b) => order.slice(Math.floor((b * n) / 15), Math.floor(((b + 1) * n) / 15)));
      const pts = bins.map((b) => [d3.mean(b, (i) => vp[i]), d3.mean(b, (i) => err[i] ** 2)]);
      const lo = d3.min(pts.flat()) * 0.6, hi = d3.max(pts.flat()) * 1.6;
      const rx0 = 880, rx1 = 1360;
      const XR = d3.scaleLog().domain([lo, hi]).range([rx0, rx1]), YR = d3.scaleLog().domain([lo, hi]).range([base, top]);
      const gr = svg.append("g");
      gr.append("line").attr("x1", rx0).attr("x2", rx0).attr("y1", top).attr("y2", base).attr("stroke", "#444").attr("stroke-width", 1.3);
      gr.append("line").attr("x1", rx0).attr("x2", rx1).attr("y1", base).attr("y2", base).attr("stroke", "#444").attr("stroke-width", 1.3);
      title(gr, rx0, top - 24, null, "Calibration: reliability diagram", 27);
      text(gr, (rx0 + rx1) / 2, base + 40, "predicted variance (15 bins)", { anchor: "middle", size: 24 });
      text(gr, rx0 - 24, (top + base) / 2, "observed squared error", { rotate: -90, anchor: "middle", size: 24 });
      const shade = gr.append("path").attr("d", `M${rx0},${base}L${rx1},${top}L${rx0},${top}Z`).attr("fill", PCOL["LF→HF"]).attr("opacity", 0);
      const diag = gr.append("line").attr("x1", rx0).attr("y1", base).attr("x2", rx0).attr("y2", base)
        .attr("stroke", "#8a8a8a").attr("stroke-width", 2).attr("stroke-dasharray", "7,5");
      const rl = [text(gr, rx0 + 18, top + 34, "overconfident: error > predicted", { size: 24, color: PCOL["LF→HF"] }).attr("opacity", 0),
        text(gr, rx1 - 8, base - 16, "conservative", { size: 24, color: MUTED, anchor: "end" }).attr("opacity", 0)];
      const dots = pts.map((q) => gr.append("circle").attr("cx", XR(q[0])).attr("cy", YR(q[1])).attr("r", 0).attr("fill", SCOL.TU).attr("stroke", "white").attr("stroke-width", 1.4));
      return [
        (anim) => {
          run(0, 0.985, 1600, anim, 300);
          tr(labs[0], anim, 500, 900).attr("opacity", 1);
          tr(unl, anim, 600, 1700).attr("opacity", 1);
          tr(area, anim, 800, 2000).attr("opacity", 0.18);
          tr(labs[1], anim, 500, 1900).attr("opacity", 1);
          tr(labs[2], anim, 500, 2300).attr("opacity", 1);
        },
        (anim) => {
          tr(diag, anim, 900).attr("x2", rx1).attr("y2", top);
          tr(shade, anim, 700, 500).attr("opacity", 0.06);
          rl.forEach((t) => tr(t, anim, 500, 700).attr("opacity", 1));
          dots.forEach((d, i) => tr(d, anim, 400, 900 + i * 70, d3.easeBackOut).attr("r", 9));
        },
      ];
    },
  };

  FIGS.ensemble = {
    w: 920, h: 470,
    build(svg) {
      const mus = [-0.95, -0.35, 0.05, 0.55, 1.05], sds = [0.62, 0.78, 0.55, 0.7, 0.6];
      const xs = d3.range(-3.3, 3.41, 0.02), gauss = (m, s) => xs.map((x) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI)));
      const X = d3.scaleLinear().domain([-3.3, 3.4]).range([20, 900]), Y = d3.scaleLinear().domain([-0.17, 0.86]).range([420, 20]);
      const shades = ["#7aa6d8", "#5b8fcc", "#3f78bf", "#2f6fc0", "#24599c"];
      const g = svg.append("g");
      g.append("line").attr("x1", 20).attr("x2", 900).attr("y1", Y(-0.17)).attr("y2", Y(-0.17)).attr("stroke", "#444").attr("stroke-width", 1.3);
      text(g, 460, 462, "predicted energy of one structure", { anchor: "middle", size: 26 });
      const curvePath = (ys, f) => d3.line().x((d, i) => X(xs[i])).y((d) => Y(d * f))(ys);
      const areaPath = (ys, f) => d3.area().x((d, i) => X(xs[i])).y0(Y(0)).y1((d) => Y(d * f))(ys);
      const members = mus.map((m, k) => {
        const ys = gauss(m, sds[k]);
        const a = g.append("path").attr("fill", shades[k]).attr("opacity", 0.07).attr("d", areaPath(ys, 0));
        const l = g.append("path").attr("fill", "none").attr("stroke", shades[k]).attr("stroke-width", 3).attr("d", curvePath(ys, 0));
        return { ys, a, l };
      });
      const mixYs = xs.map((_, i) => d3.mean(members, (m) => m.ys[i]));
      const eu = g.append("g").attr("opacity", 0), au = g.append("g").attr("opacity", 0), tu = g.append("g").attr("opacity", 0);
      const mean = d3.mean(mus);
      eu.append("line").attr("x1", X(mean)).attr("x2", X(mean)).attr("y1", Y(0)).attr("y2", Y(0.78)).attr("stroke", INK).attr("stroke-width", 1.8).attr("stroke-dasharray", "6,5");
      text(eu, X(mean), Y(0.8), "mean Ē", { anchor: "middle", size: 26 });
      mus.forEach((m) => eu.append("circle").attr("cx", X(m)).attr("cy", Y(-0.06)).attr("r", 8).attr("fill", SCOL.EU).attr("stroke", "white").attr("stroke-width", 1.2));
      const arrEU = arrowDefs(svg, SCOL.EU), arrAU = arrowDefs(svg, "#1f4f8f");
      eu.append("line").attr("x1", X(mus[0])).attr("x2", X(mus[4])).attr("y1", Y(-0.12)).attr("y2", Y(-0.12)).attr("stroke", SCOL.EU)
        .attr("stroke-width", 2.6).attr("marker-start", arrEU).attr("marker-end", arrEU);
      text(eu, X(mus[4]) + 22, Y(-0.09), "EU", { size: 36, weight: 800, color: "#c0700f", baseline: "central" });
      const yAU = d3.max(gauss(0.05, 0.55)) * 0.6065;
      au.append("line").attr("x1", X(0.05 - 0.55)).attr("x2", X(0.05 + 0.55)).attr("y1", Y(yAU)).attr("y2", Y(yAU))
        .attr("stroke", "#1f4f8f").attr("stroke-width", 2.6).attr("marker-start", arrAU).attr("marker-end", arrAU);
      text(au, X(-0.6), Y(yAU), "AU", { size: 36, weight: 800, color: "#1f4f8f", anchor: "end", baseline: "central" });
      const mixL = tu.append("path").attr("fill", "none").attr("stroke", SCOL.TU).attr("stroke-width", 5).attr("d", curvePath(mixYs, 0));
      const mixA = tu.append("path").attr("fill", SCOL.TU).attr("opacity", 0.1).attr("d", areaPath(mixYs, 0));
      text(tu, X(2.0), Y(d3.max(mixYs) * 0.55), "TU", { size: 36, weight: 800, color: SCOL.TU, baseline: "central" });
      const growCurve = (sel, ys, path, anim, delay) => {
        if (!anim) { sel.interrupt().attr("d", path(ys, 1)); return; }
        sel.transition().delay(delay).duration(900).ease(d3.easeCubicOut).attrTween("d", () => (t) => path(ys, t));
      };
      return [
        (anim) => members.forEach((m, k) => { growCurve(m.l, m.ys, curvePath, anim, 300 + k * 220); growCurve(m.a, m.ys, areaPath, anim, 300 + k * 220); }),
        (anim) => tr(eu, anim, 600).attr("opacity", 1),
        (anim) => tr(au, anim, 600).attr("opacity", 1),
        (anim) => { tr(tu, anim, 200).attr("opacity", 1); growCurve(mixL, mixYs, curvePath, anim, 0); growCurve(mixA, mixYs, areaPath, anim, 0); },
      ];
    },
  };

  FIGS.mechanism = {
    w: 860, h: 620,
    build(svg) {
      const t = d3.range(0, 100.1, 0.5);
      const train = t.map((x) => 0.12 + 0.88 * Math.exp(-x / 22)), test = t.map((x) => 0.72 + 0.28 * Math.exp(-x / 10));
      const au = t.map((x) => 0.14 + 0.86 * Math.exp(-x / 24));
      const X = d3.scaleLinear().domain([0, 100]).range([60, 840]), Y = d3.scaleLinear().domain([0, 1.05]).range([560, 20]);
      const g = svg.append("g");
      g.append("line").attr("x1", 60).attr("x2", 60).attr("y1", 20).attr("y2", 560).attr("stroke", "#444").attr("stroke-width", 1.3);
      g.append("line").attr("x1", 60).attr("x2", 840).attr("y1", 560).attr("y2", 560).attr("stroke", "#444").attr("stroke-width", 1.3);
      text(g, 450, 604, "training on accurate labels →", { anchor: "middle", size: 26 });
      text(g, 32, 290, "size", { rotate: -90, anchor: "middle", size: 26 });
      const line = (ys) => d3.line().x((d, i) => X(t[i])).y((d) => Y(d))(ys);
      const pa = sweepPanel(g, X, 20, 560), pb = sweepPanel(g, X, 20, 560);
      pa.data.append("path").attr("d", line(train)).attr("fill", "none").attr("stroke", "#555").attr("stroke-width", 4);
      pa.data.append("path").attr("d", line(au)).attr("fill", "none").attr("stroke", SCOL.AU).attr("stroke-width", 4).attr("stroke-dasharray", DASH.AU);
      text(pa.data, 836, Y(0.07), "error², training data", { anchor: "end", size: 25, color: "#555" });
      text(pa.data, 836, Y(0.25), "AU (predicted variance)", { anchor: "end", size: 25, color: SCOL.AU });
      const gap = g.append("path").attr("d", d3.area().x((d, i) => X(t[i])).y0((d, i) => Y(au[i])).y1((d) => Y(d))(test))
        .attr("fill", PCOL["LF→HF"]).attr("opacity", 0);
      pb.data.append("path").attr("d", line(test)).attr("fill", "none").attr("stroke", PCOL["LF→HF"]).attr("stroke-width", 4);
      text(pb.data, 836, Y(0.77), "error², unseen data", { anchor: "end", size: 25, color: PCOL["LF→HF"] });
      const gl = text(g, X(62), Y(0.47), "error bars too small", { anchor: "middle", size: 28, weight: 700, color: PCOL["LF→HF"] }).attr("opacity", 0);
      const ra = sweeper([pa], null, null), rb = sweeper([pb], null, null);
      return [(anim) => ra(0, 100, 2200, anim, 400), (anim) => rb(0, 100, 2200, anim),
        (anim) => { tr(gap, anim, 700).attr("opacity", 0.13); tr(gl, anim, 700, 200).attr("opacity", 1); }];
    },
  };

  // ------------------------------------------------------------------ opening schematics (illustrations)

  const ELC = { C: "#4a4a4a", H: "#f4f4f4", O: "#d9412b", N: "#3466c2" };
  const MOLS = {
    ethanol: { atoms: [["C", 0, 0], ["C", 0.95, 0.45], ["O", 1.9, 0], ["H", -0.45, 0.85], ["H", -0.6, -0.55], ["H", 0.15, -0.95],
      ["H", 0.65, 1.35], ["H", 1.35, 1.3], ["H", 2.7, 0.45]], bonds: [[0, 1], [1, 2], [0, 3], [0, 4], [0, 5], [1, 6], [1, 7], [2, 8]] },
    formaldehyde: { atoms: [["C", 0, 0], ["O", 1.1, 0], ["H", -0.6, 0.8], ["H", -0.6, -0.8]], bonds: [[0, 1, 2], [0, 2], [0, 3]] },
    methylamine: { atoms: [["C", 0, 0], ["N", 1.05, 0], ["H", -0.5, 0.85], ["H", -0.5, -0.85], ["H", -0.98, 0], ["H", 1.55, 0.85], ["H", 1.55, -0.85]],
      bonds: [[0, 1], [0, 2], [0, 3], [0, 4], [1, 5], [1, 6]] },
    water: { atoms: [["O", 0, 0], ["H", 0.8, 0.6], ["H", -0.8, 0.6]], bonds: [[0, 1], [0, 2]] },
    hcn: { atoms: [["H", 0, 0], ["C", 0.85, 0], ["N", 1.95, 0]], bonds: [[0, 1], [1, 2, 3]] },
    formamide: { atoms: [["N", 0, 0], ["C", 1, 0.45], ["O", 2, 0], ["H", -0.5, 0.85], ["H", -0.5, -0.85], ["H", 1, 1.45]],
      bonds: [[0, 1], [1, 2, 2], [0, 3], [0, 4], [1, 5]] },
    acetaldehyde: { atoms: [["C", 0, 0], ["C", 1, 0.45], ["O", 2, 0], ["H", -0.45, 0.85], ["H", -0.55, -0.6], ["H", 0.2, -0.95], ["H", 1, 1.45]],
      bonds: [[0, 1], [1, 2, 2], [0, 3], [0, 4], [0, 5], [1, 6]] },
  };

  /* Ball-and-stick glyph of a small molecule, centred at (cx, cy); s = pixels per bond length. */
  function mol(g, name, cx, cy, s, stretch = null) {
    const m = MOLS[name], grp = g.append("g").attr("transform", `translate(${cx},${cy})`);
    let pts = m.atoms.map(([e, x, y]) => [e, x, y]);
    if (stretch) pts = pts.map(([e, x, y], i) => [e, x + (stretch[i] || [0, 0])[0], y + (stretch[i] || [0, 0])[1]]);
    const mx = d3.mean(pts, (p) => p[1]), my = d3.mean(pts, (p) => p[2]);
    const P = pts.map(([e, x, y]) => [e, (x - mx) * s, -(y - my) * s]);
    for (const [i, j, order = 1] of m.bonds) {
      const [, x1, y1] = P[i], [, x2, y2] = P[j], L = Math.hypot(x2 - x1, y2 - y1), nx = -(y2 - y1) / L, ny = (x2 - x1) / L;
      const offs = order === 1 ? [0] : order === 2 ? [-0.09, 0.09] : [-0.13, 0, 0.13];
      for (const o of offs) grp.append("line").attr("x1", x1 + nx * o * s).attr("y1", y1 + ny * o * s)
        .attr("x2", x2 + nx * o * s).attr("y2", y2 + ny * o * s).attr("stroke", "#7d8589").attr("stroke-width", Math.max(2, s * 0.07));
    }
    for (const [e, x, y] of P) grp.append("circle").attr("cx", x).attr("cy", y).attr("r", (e === "H" ? 0.2 : 0.31) * s)
      .attr("fill", ELC[e]).attr("stroke", e === "H" ? "#9aa0a3" : "white").attr("stroke-width", 1.6);
    return grp;
  }

  // Shared 1-D energy landscape: reference (double well) and a model that is right near its
  // training data and has a spurious deep minimum far from it. Synthetic, for illustration.
  const sig = (z) => 1 / (1 + Math.exp(-z));
  const E_REF = (x) => 0.9 * (x * x - 1) ** 2 - 0.25 * x;
  const E_MOD = (x) => E_REF(x) - 4.4 * sig((x - 0.6) / 0.1) * Math.exp(-(((x - 1.35) / 0.32) ** 2));
  const DATA_X = d3.range(-1.45, -0.3, 0.085);
  const HOLE = 1.33;

  function landscape(svg, x0, x1, top, base, ydom) {
    const X = d3.scaleLinear().domain([-1.75, 1.95]).range([x0, x1]), Y = d3.scaleLinear().domain(ydom).range([base, top]);
    const g = svg.append("g"), id = uid("clipL");
    g.append("clipPath").attr("id", id).append("rect").attr("x", x0).attr("y", top - 10).attr("width", x1 - x0).attr("height", base - top + 10);
    const arr = arrowDefs(svg, "#444");
    g.append("line").attr("x1", x0).attr("x2", x0).attr("y1", base).attr("y2", top - 14).attr("stroke", "#444").attr("stroke-width", 1.6).attr("marker-end", arr);
    g.append("line").attr("x1", x0).attr("x2", x1 + 14).attr("y1", base).attr("y2", base).attr("stroke", "#444").attr("stroke-width", 1.6).attr("marker-end", arr);
    text(g, x0 - 16, (top + base) / 2, "energy", { rotate: -90, anchor: "middle", size: 24 });
    text(g, (x0 + x1) / 2, base + 38, "atomic configuration", { anchor: "middle", size: 24 });
    const xs = d3.range(-1.75, 1.951, 0.01);
    const path = (f) => d3.line().x((x) => X(x)).y((x) => Y(f(x)))(xs);
    const plot = g.append("g").attr("clip-path", `url(#${id})`);
    return { X, Y, g, plot, xs, path };
  }

  function refCurve(L, anim, delay = 0) {
    const p = L.plot.append("path").attr("d", L.path(E_REF)).attr("fill", "none").attr("stroke", INK).attr("stroke-width", 3.4);
    const len = p.node().getTotalLength();
    p.attr("stroke-dasharray", `${len} ${len}`).attr("stroke-dashoffset", anim ? len : 0);
    if (anim) p.transition().delay(delay).duration(1400).ease(d3.easeCubicInOut).attr("stroke-dashoffset", 0);
    return p;
  }

  function dataDots(L, anim, delay = 0) {
    return DATA_X.map((x, i) => {
      const c = L.plot.append("circle").attr("cx", L.X(x)).attr("cy", L.Y(E_REF(x))).attr("r", anim ? 0 : 7)
        .attr("fill", "#13897d").attr("stroke", "white").attr("stroke-width", 1.4);
      if (anim) c.transition().delay(delay + i * 50).duration(400).ease(d3.easeBackOut).attr("r", 7);
      return c;
    });
  }

  function modelCurve(L, anim, delay = 0) {
    const p = L.plot.append("path").attr("d", L.path(E_MOD)).attr("fill", "none").attr("stroke", "#e05a2b").attr("stroke-width", 4);
    const len = p.node().getTotalLength();
    p.attr("stroke-dasharray", `${len} ${len}`).attr("stroke-dashoffset", anim ? len : 0);
    if (anim) p.transition().delay(delay).duration(1800).ease(d3.easeCubicInOut).attr("stroke-dashoffset", 0);
    return p;
  }

  /* Formaldehyde with element letters, drawn so that the atoms can move (forces, dynamics).
     xy in bond lengths (y up); s = pixels per bond length. Returns {set(xy), px(xy)}. */
  const FORM = { el: ["C", "O", "H", "H"], xy: [[0, 0], [1.2, 0], [-0.62, 0.85], [-0.62, -0.85]], bonds: [[0, 1, 2], [0, 2], [0, 3]] };
  const FORM_C = [d3.mean(FORM.xy, (p) => p[0]), d3.mean(FORM.xy, (p) => p[1])];

  function bigMol(g, cx, cy, s) {
    const grp = g.append("g").attr("transform", `translate(${cx},${cy})`);
    const bl = grp.append("g"), al = grp.append("g");
    const px = (xy) => xy.map(([x, y]) => [cx + (x - FORM_C[0]) * s, cy - (y - FORM_C[1]) * s]);
    const atoms = FORM.el.map((e) => {
      const a = al.append("g"), r = (e === "H" ? 0.2 : 0.31) * s;
      a.append("circle").attr("r", r).attr("fill", ELC[e]).attr("stroke", e === "H" ? "#9aa0a3" : "white").attr("stroke-width", 2);
      a.append("text").text(e).attr("text-anchor", "middle").attr("dominant-baseline", "central")
        .attr("font-size", r * 0.95).attr("font-weight", 700).attr("fill", e === "H" ? "#4a4a4a" : "white");
      return a;
    });
    const set = (xy) => {
      const P = px(xy).map(([x, y]) => [x - cx, y - cy]);
      bl.selectAll("*").remove();
      for (const [i, j, order = 1] of FORM.bonds) {
        const [x1, y1] = P[i], [x2, y2] = P[j], L = Math.hypot(x2 - x1, y2 - y1), nx = -(y2 - y1) / L, ny = (x2 - x1) / L;
        const offs = order === 1 ? [0] : [-0.1, 0.1];
        for (const o of offs) bl.append("line").attr("x1", x1 + nx * o * s).attr("y1", y1 + ny * o * s)
          .attr("x2", x2 + nx * o * s).attr("y2", y2 + ny * o * s).attr("stroke", "#7d8589").attr("stroke-width", s * 0.07);
      }
      atoms.forEach((a, i) => a.attr("transform", `translate(${P[i][0]},${P[i][1]})`));
    };
    set(FORM.xy);
    return { grp, set, px };
  }

  /* "(x_i, y_i)" with real subscripts. */
  function coordLabel(g, x, y, i, size = 22) {
    const t = g.append("text").attr("x", x).attr("y", y).attr("text-anchor", "middle").attr("font-size", size).attr("fill", MUTED);
    t.append("tspan").text("(x");
    t.append("tspan").text(i).attr("baseline-shift", "sub").attr("font-size", size * 0.7);
    t.append("tspan").text(", y");
    t.append("tspan").text(i).attr("baseline-shift", "sub").attr("font-size", size * 0.7);
    t.append("tspan").text(")");
    return t;
  }

  /* Slide 2: positions in, energy out. */
  FIGS.pes_model = {
    w: 940, h: 340,
    build(svg) {
      const g = svg.append("g"), arr = arrowDefs(svg, "#444"), s = 105, cy = 175;
      const m = bigMol(g, 175, cy, s);
      m.grp.attr("opacity", 0);
      const P = m.px(FORM.xy);
      const labs = g.append("g").attr("opacity", 0);
      coordLabel(labs, P[0][0] + 30, P[0][1] - 44, 1);
      coordLabel(labs, P[1][0], P[1][1] + 66, 2);
      coordLabel(labs, P[2][0], P[2][1] - 34, 3);
      coordLabel(labs, P[3][0], P[3][1] + 50, 4);
      const a1 = g.append("line").attr("x1", 350).attr("x2", 350).attr("y1", cy).attr("y2", cy).attr("stroke", "#444").attr("stroke-width", 2.6).attr("marker-end", arr).attr("opacity", 0);
      const box = g.append("g").attr("opacity", 0);
      box.append("rect").attr("x", 420).attr("y", cy - 60).attr("width", 190).attr("height", 120).attr("rx", 16).attr("fill", "#e9f1f0").attr("stroke", "#13897d").attr("stroke-width", 2.4);
      text(box, 515, cy - 8, "ML model", { anchor: "middle", size: 27, weight: 700 });
      text(box, 515, cy + 28, "(MACE)", { anchor: "middle", size: 22, color: MUTED });
      const a2 = g.append("line").attr("x1", 620).attr("x2", 620).attr("y1", cy).attr("y2", cy).attr("stroke", "#444").attr("stroke-width", 2.6).attr("marker-end", arr).attr("opacity", 0);
      const eLab = g.append("g").attr("opacity", 0);
      text(eLab, 790, cy + 22, "E", { anchor: "middle", size: 72, weight: 800, color: "#13897d" });
      text(eLab, 790, cy + 72, "energy of the", { anchor: "middle", size: 23, color: MUTED });
      text(eLab, 790, cy + 100, "specific configuration", { anchor: "middle", size: 23, color: MUTED });
      return [(anim) => {
        tr(m.grp, anim, 500, 200).attr("opacity", 1); tr(labs, anim, 500, 600).attr("opacity", 1);
        // arrows hidden while zero-length (else the arrowhead floats where the box appears)
        tr(a1, anim, 500, 1000).attr("x2", 408).attr("opacity", 1);
        tr(box, anim, 500, 1300).attr("opacity", 1);
        tr(a2, anim, 500, 1700).attr("x2", 690).attr("opacity", 1);
        tr(eLab, anim, 500, 2100).attr("opacity", 1);
      }];
    },
  };

  /* Slide 3: the same molecule with a force on every atom; then it moves along them (MD). */
  FIGS.forces = {
    w: 760, h: 520,
    build(svg) {
      const g = svg.append("g"), s = 130, cx = 360, cy = 265;
      // two vibration modes (bond lengths); force = -(w^2 D cos) per mode, a harmonic illustration
      const D1 = [[0.02, 0.05], [0, -0.08], [-0.13, -0.09], [-0.12, 0.1]];
      const D2 = [[0.03, 0], [-0.02, 0], [0.035, -0.05], [-0.035, -0.05]];
      const w1 = 2 * Math.PI * 3, w2 = 2 * Math.PI * 5;
      const posAt = (t) => FORM.xy.map(([x, y], i) => [x + D1[i][0] * Math.cos(w1 * t) + D2[i][0] * Math.cos(w2 * t + 1),
        y + D1[i][1] * Math.cos(w1 * t) + D2[i][1] * Math.cos(w2 * t + 1)]);
      const forceAt = (t) => FORM.xy.map((_, i) => [0, 1].map((k) => -(w1 * w1 * D1[i][k] * Math.cos(w1 * t) + w2 * w2 * D2[i][k] * Math.cos(w2 * t + 1))));
      const f0 = d3.max(forceAt(0), (f) => Math.hypot(...f)), K = 120 / f0;
      const trails = g.append("g");
      const tpaths = FORM.el.map((e) => trails.append("path").attr("fill", "none").attr("stroke", ELC[e] === "#f4f4f4" ? "#9aa0a3" : ELC[e])
        .attr("stroke-width", 3).attr("stroke-linejoin", "round").attr("opacity", 0.45));
      const m = bigMol(g, cx, cy, s);
      const arrF = arrowDefs(svg, "#e05a2b");
      const arrows = FORM.el.map(() => g.append("line").attr("stroke", "#e05a2b").attr("stroke-width", 6).attr("stroke-linecap", "round").attr("marker-end", arrF));
      const fLab = g.append("g").attr("opacity", 0);
      const place = (t, grow = 1) => {
        const xy = posAt(t), P = m.px(xy), F = forceAt(t);
        m.set(xy);
        arrows.forEach((a, i) => {
          const r = (FORM.el[i] === "H" ? 0.2 : 0.31) * s, L = Math.hypot(...F[i]) * K * grow, ux = F[i][0] / Math.hypot(...F[i]), uy = -F[i][1] / Math.hypot(...F[i]);
          a.attr("x1", P[i][0] + ux * r).attr("y1", P[i][1] + uy * r).attr("x2", P[i][0] + ux * (r + L)).attr("y2", P[i][1] + uy * (r + L))
            .attr("opacity", L > 10 ? 1 : 0);
        });
        return P;
      };
      place(0, 1);
      const tip = [+arrows[2].attr("x2"), +arrows[2].attr("y2")];
      place(0, 0);
      halo(text(fLab, tip[0] + 14, tip[1] - 6, "force", { size: 27, weight: 700, color: "#e05a2b", baseline: "central" }));
      /* Static (user, 2026-12-12): forces and a full MD period of trails shown together, no animation. */
      const T = 1;
      return [() => {
        const hist = FORM.el.map(() => []);
        for (let k = 0; k <= 250; k++) { const P = place((k / 250) * T); P.forEach((pt, i) => hist[i].push(pt)); }
        tpaths.forEach((pa, i) => pa.attr("d", d3.line()(hist[i])));
        place(0, 1);
        fLab.attr("opacity", 1);
      }];
    },
  };

  /* Slide 4: one configuration, two quantum-chemistry methods, labels for the ML model. */
  FIGS.fidelity = {
    w: 1320, h: 500,
    build(svg) {
      const g = svg.append("g"), arr = arrowDefs(svg, "#444");
      const mg = g.append("g").attr("opacity", 0);
      mol(mg, "ethanol", 115, 250, 44);
      text(mg, 115, 345, "configuration", { anchor: "middle", size: 23, color: MUTED });
      const meter = (p, x, y, label, k, color) => {
        text(p, x, y, label, { size: 21, color: MUTED, baseline: "central" });
        for (let i = 0; i < 5; i++) p.append("circle").attr("cx", x + 113 + i * 26).attr("cy", y).attr("r", 9)
          .attr("fill", i < k ? color : "white").attr("stroke", color).attr("stroke-width", 2);
      };
      const path = (y, o) => {
        const p = g.append("g").attr("opacity", 0), y0 = y - 75;
        p.append("path").attr("d", `M215,250 C260,250 260,${y} 320,${y}`).attr("fill", "none").attr("stroke", "#444").attr("stroke-width", 2.4).attr("marker-end", arr);
        p.append("rect").attr("x", 330).attr("y", y0).attr("width", 570).attr("height", 150).attr("rx", 16).attr("fill", o.fill).attr("stroke", o.stroke).attr("stroke-width", 2.4);
        text(p, 356, y0 + 48, o.name, { size: 32, weight: 700 });
        text(p, 356, y0 + 84, o.method, { size: 22, color: MUTED });
        text(p, 356, y0 + 116, o.method2, { size: 22, color: MUTED });
        meter(p, 665, y0 + 46, "accuracy", o.acc, "#13897d");
        meter(p, 665, y0 + 86, "cost", o.cost, "#e05a2b");
        p.append("line").attr("x1", 908).attr("x2", 950).attr("y1", y).attr("y2", y).attr("stroke", "#444").attr("stroke-width", 2.4).attr("marker-end", arr);
        const e = p.append("text").attr("x", 958).attr("y", y).attr("dominant-baseline", "central").attr("font-size", 44).attr("font-weight", 800).attr("font-style", "italic").attr("fill", INK);
        e.append("tspan").text("E");
        e.append("tspan").text(o.sub).attr("baseline-shift", "sub").attr("font-size", 24).attr("font-style", "normal");
        // curve from E to a junction left of the box; the LF group also draws the shared stem + arrowhead
        p.append("path").attr("d", `M1036,${y} C1064,${y} 1040,250 1066,250`).attr("fill", "none").attr("stroke", "#444").attr("stroke-width", 2.4);
        if (o.stem) p.append("line").attr("x1", 1064).attr("x2", 1092).attr("y1", 250).attr("y2", 250).attr("stroke", "#444").attr("stroke-width", 2.4).attr("marker-end", arr);
        return p;
      };
      const lf = path(130, { fill: "#f7f5d4", stroke: "#b8b06a", name: "Low fidelity", method: "e.g. DFT", method2: "density functional theory", acc: 3, cost: 1, sub: "LF", stem: true });
      const hf = path(370, { fill: "#d9f1cc", stroke: "#74ab5f", name: "High fidelity", method: "e.g. CCSD(T)", method2: "coupled cluster", acc: 5, cost: 5, sub: "HF" });
      const box = g.append("g").attr("opacity", 0);
      box.append("rect").attr("x", 1100).attr("y", 185).attr("width", 215).attr("height", 130).attr("rx", 16).attr("fill", "#e9f1f0").attr("stroke", "#13897d").attr("stroke-width", 2.4);
      text(box, 1207, 240, "training data", { anchor: "middle", size: 26, weight: 700 });
      text(box, 1207, 276, "for the ML model", { anchor: "middle", size: 22, color: MUTED });
      return [
        (anim) => { tr(mg, anim, 500, 200).attr("opacity", 1); tr(lf, anim, 600, 700).attr("opacity", 1); tr(box, anim, 500, 1300).attr("opacity", 1); },
        (anim) => tr(hf, anim, 600).attr("opacity", 1),
      ];
    },
  };

  /* Slide 6: model right near its data, wrong far from it; a trajectory falls into a spurious minimum.
     Static (user, 2026-12-11): the slide shows the final state directly, no animation. */
  FIGS.failure = {
    w: 960, h: 600,
    build(svg) {
      const L = landscape(svg, 80, 920, 40, 540, [-4.7, 3.6]);
      let ref, dots, model;
      const leg = svg.append("g").attr("opacity", 0);
      const leg2 = svg.append("g").attr("opacity", 0);
      leg.append("line").attr("x1", 120).attr("x2", 160).attr("y1", 440).attr("y2", 440).attr("stroke", INK).attr("stroke-width", 3.4);
      text(leg, 170, 440, "reference (quantum chemistry)", { size: 22, baseline: "central" });
      leg.append("circle").attr("cx", 140).attr("cy", 476).attr("r", 7).attr("fill", "#13897d");
      text(leg, 170, 476, "training data", { size: 22, baseline: "central" });
      leg2.append("line").attr("x1", 120).attr("x2", 160).attr("y1", 512).attr("y2", 512).attr("stroke", "#e05a2b").attr("stroke-width", 4);
      text(leg2, 170, 512, "ML model", { size: 22, baseline: "central", color: "#e05a2b" });
      const ball = L.g.append("circle").attr("r", 15).attr("fill", "#2f6fc0").attr("stroke", "white").attr("stroke-width", 2).attr("opacity", 0);
      const trail = L.g.append("path").attr("fill", "none").attr("stroke", "#2f6fc0").attr("stroke-width", 3).attr("stroke-dasharray", "3,6");
      const xh = L.X(HOLE), arrE = arrowDefs(svg, "#c0443d");
      const err = L.g.append("g").attr("opacity", 0);
      err.append("line").attr("x1", xh + 34).attr("x2", xh + 34).attr("y1", L.Y(E_MOD(HOLE)) - 10).attr("y2", L.Y(E_REF(HOLE)) + 10)
        .attr("stroke", "#c0443d").attr("stroke-width", 3).attr("marker-start", arrE).attr("marker-end", arrE);
      halo(text(err, xh + 46, L.Y((E_MOD(HOLE) + E_REF(HOLE)) / 2), "error", { size: 24, weight: 700, color: "#c0443d", baseline: "central" }));
      const hl = halo(text(L.g, xh - 30, L.Y(E_MOD(HOLE)) + 6, "spurious minimum", { size: 24, weight: 700, color: "#c0443d", anchor: "end", baseline: "central" })).attr("opacity", 0);
      const place = (x) => ball.attr("cx", L.X(x)).attr("cy", L.Y(E_MOD(x)) - 17);
      const parts = [
        (anim) => { ref = refCurve(L, anim, 200); dots = dataDots(L, anim, 900); tr(leg, anim, 500, 300).attr("opacity", 1); },
        (anim) => { model = modelCurve(L, anim); tr(leg2, anim, 500).attr("opacity", 1); },
        (anim) => {
          const x0 = -1.1, ease = d3.easeCubicIn, at = (t) => x0 + (HOLE - x0) * ease(t), pts = [];
          const draw = () => trail.attr("d", d3.line().x((x) => L.X(x)).y((x) => L.Y(E_MOD(x)) - 17)(pts));
          if (!anim) { for (let t = 0; t <= 1; t += 0.01) pts.push(at(t)); draw(); place(HOLE); ball.attr("opacity", 1); err.attr("opacity", 1); hl.attr("opacity", 1); return; }
          place(x0);
          ball.transition().duration(300).attr("opacity", 1).transition().duration(2600).tween("md", () => (t) => { const x = at(t); pts.push(x); place(x); draw(); });
          tr(hl, anim, 500, 2900).attr("opacity", 1);
          tr(err, anim, 500, 3300).attr("opacity", 1);
        },
      ];
      return [(anim) => parts.forEach((f) => f(false))];
    },
  };

  /* Slide 4: the same model with an error bar that grows away from the data. */
  FIGS.wish = {
    w: 960, h: 600,
    build(svg) {
      const L = landscape(svg, 80, 920, 40, 540, [-4.7, 3.6]);
      const sd = (x) => { const d = Math.max(0, x + 0.3, -1.45 - x); return 0.1 + 1.86 * d ** 1.7; };
      const band = L.plot.append("path").attr("fill", "#e05a2b").attr("opacity", 0.16);
      const bandAt = (k) => band.attr("d", d3.area().x((x) => L.X(x)).y0((x) => L.Y(E_MOD(x) - k * sd(x))).y1((x) => L.Y(E_MOD(x) + k * sd(x)))(L.xs));
      bandAt(0);
      refCurve(L, false); dataDots(L, false); modelCurve(L, false);
      const lab = text(L.g, L.X(-0.45), L.Y(2.6), "uncertainty grows away from the data", { size: 23, color: "#c0443d", anchor: "middle", weight: 600 }).attr("opacity", 0);
      const xh = L.X(HOLE), arrE = arrowDefs(svg, "#c0443d"), arrB = arrowDefs(svg, "#e05a2b");
      const cal = L.g.append("g").attr("opacity", 0);
      cal.append("line").attr("x1", xh + 44).attr("x2", xh + 44).attr("y1", L.Y(E_MOD(HOLE)) - 10).attr("y2", L.Y(E_REF(HOLE)) + 10)
        .attr("stroke", "#c0443d").attr("stroke-width", 3).attr("marker-start", arrE).attr("marker-end", arrE);
      halo(text(cal, xh + 56, L.Y((E_MOD(HOLE) + E_REF(HOLE)) / 2), "error", { size: 23, weight: 700, color: "#c0443d", baseline: "central" }));
      cal.append("line").attr("x1", xh - 44).attr("x2", xh - 44).attr("y1", L.Y(E_MOD(HOLE)) - 10).attr("y2", L.Y(E_MOD(HOLE) + sd(HOLE)) + 10)
        .attr("stroke", "#e05a2b").attr("stroke-width", 3).attr("marker-start", arrB).attr("marker-end", arrB);
      halo(text(cal, xh - 56, L.Y(E_MOD(HOLE) + sd(HOLE) / 2), "error bar", { size: 23, weight: 700, color: "#e05a2b", baseline: "central", anchor: "end" }));
      return [
        (anim) => {
          if (!anim) bandAt(1);
          else band.transition().delay(300).duration(1500).ease(d3.easeCubicOut).tween("b", () => (t) => bandAt(t));
          tr(lab, anim, 500, 1200).attr("opacity", 1);
        },
        (anim) => tr(cal, anim, 600).attr("opacity", 1),
      ];
    },
  };

  /* Slide 12 recap: one box per paper result figure (Figs. 2-6), each a reduced, quickly animated version.
     Box k appears at step k-1 (box 1 on slide entry); real data from D, as in the full figures. */
  const MW = 460, MH = 230, ML = 62, MR = 446, MT = 18, MB = 178;
  function miniBox(k, play) {
    return {
      w: MW, h: MH,
      build(svg) {
        const g = svg.append("g"), run = play(g, svg);
        return d3.range(5).map((i) => (i === k - 1 ? run : () => {}));
      },
    };
  }
  const miniYLabel = (g, str) => text(g, 16, (MT + MB) / 2, str, { rotate: -90, anchor: "middle", size: 18, color: MUTED });

  /* Fig. 2: TU ranking error on the four test sets, HF-only then LF→HF. */
  FIGS.mini2 = miniBox(1, (g) => {
    const F = D.final, tests = ["System-ID", "System-OOD", "Energy-ID", "Energy-OOD"];
    const labs = ["system ID", "system OOD", "energy ID", "energy OOD"];
    const X = d3.scalePoint().domain(tests).range([ML + 45, MR - 30]);
    const Y = d3.scaleLinear().domain([0.1, 0.36]).range([MB, MT]);
    grid(g, Y, [0.1, 0.2, 0.3], ML, MR, false);
    yAxis(g, Y, ML, [0.1, 0.2, 0.3], d3.format(".1f"));
    miniYLabel(g, "ranking error ←");
    tests.forEach((t, i) => text(g, X(t), MB + 26, labs[i], { anchor: "middle", size: 17, color: MUTED }));
    const items = [];
    PROTOCOLS.forEach((pr, pi) => tests.forEach((t, ti) => {
      const v = F[t][pr].AUSE.TU, x = X(t) + (pi ? 13 : -13);
      const ci = g.append("line").attr("x1", x).attr("x2", x).attr("y1", Y(v[0])).attr("y2", Y(v[0])).attr("stroke", PCOL[pr]).attr("stroke-width", 2.4);
      const m = marker(g, "TU", x, Y(v[0]), 15, PCOL[pr], { scale: 0.001 });
      items.push({ ci, m, v, Y, d: pi * 900 + ti * 120 });
    }));
    return (anim) => items.forEach((it) => {
      grow(it.m, anim, it.d);
      tr(it.ci, anim, 500, it.d + 200).attr("y1", it.Y(it.v[1])).attr("y2", it.Y(it.v[2]));
    });
  });

  /* Fig. 3: TU from in- to out-of-distribution, ranking vs calibration, for both shifts. */
  FIGS.mini3 = miniBox(2, (g) => {
    const F = D.final, pw = 180, gap = 22, items = [];
    const Y = d3.scaleLinear().domain([0.1, 0.38]).range([MB, MT + 18]);
    miniYLabel(g, "ranking error ←");
    [["System", "new molecules"], ["Energy", "higher energies"]].forEach(([pre, name], k) => {
      const x0 = ML + k * (pw + gap), X = d3.scaleLog().domain([0.2, 5]).range([x0, x0 + pw]);
      g.append("rect").attr("x", x0).attr("y", MT + 8).attr("width", pw).attr("height", MB - MT - 8).attr("fill", "none").attr("stroke", "#bbb");
      text(g, x0 + pw / 2, MT, name, { anchor: "middle", size: 18, weight: 600 });
      PROTOCOLS.forEach((pr, pi) => {
        const id = F[`${pre}-ID`][pr], ood = F[`${pre}-OOD`][pr];
        const a = [X(id.ENCE.TU[0]), Y(id.AUSE.TU[0])], b = [X(ood.ENCE.TU[0]), Y(ood.AUSE.TU[0])];
        const line = g.append("line").attr("x1", a[0]).attr("y1", a[1]).attr("x2", a[0]).attr("y2", a[1]).attr("stroke", PCOL[pr]).attr("stroke-width", 2.6);
        const h = marker(g, "TU", a[0], a[1], 15, PCOL[pr], { hollow: true, scale: 0.001 });
        const gf = g.append("g").attr("opacity", 0), f = marker(gf, "TU", a[0], a[1], 15, PCOL[pr]);
        items.push({ line, h, gf, f, a, b, d: k * 1100 + pi * 150 });
      });
    });
    text(g, ML + pw + gap / 2, MB + 24, "calibration error ←", { anchor: "middle", size: 17, color: MUTED });
    text(g, ML + pw + gap / 2, MB + 46, "◇ in distribution  →  ◆ out of distribution", { anchor: "middle", size: 16, color: MUTED });
    return (anim) => items.forEach((it) => {
      grow(it.h, anim, it.d);
      tr(it.gf, anim, 200, it.d + 400).attr("opacity", 1);
      tr(it.f.outer, anim, 1100, it.d + 400, d3.easeCubicInOut).attr("transform", `translate(${it.b[0]},${it.b[1]})`);
      tr(it.line, anim, 1100, it.d + 400, d3.easeCubicInOut).attr("x2", it.b[0]).attr("y2", it.b[1]);
    });
  });

  /* Fig. 4: LF→HF calibration of AU, EU, TU on the energy-shift OOD test set, whole run (pretraining, then fine-tuning). */
  FIGS.mini4 = miniBox(3, (g) => {
    const S = D.decomposition.energy.ood.ENCE;
    const X = d3.scaleLinear().domain([0, 400]).range([ML, MR]), Y = d3.scaleLog().domain([0.3, 300]).range([MB, MT]);
    g.append("rect").attr("x", X(300)).attr("y", MT).attr("width", X(400) - X(300)).attr("height", MB - MT).attr("fill", FAINT);
    grid(g, Y, [1, 10, 100], ML, MR, false);
    yAxis(g, Y, ML, [1, 10, 100]);
    xAxis(g, X, MB, [0, 100, 200, 300, 400]);
    miniYLabel(g, "calibration error ←");
    text(g, X(150), MT + 16, "pretraining (cheap)", { anchor: "middle", size: 17, color: MUTED });
    text(g, X(350), MT + 16, "fine-tune", { anchor: "middle", size: 17, color: MUTED });
    text(g, MR, MB + 44, "epoch", { anchor: "end", size: 17, color: MUTED });
    const P = sweepPanel(g, X, MT, MB);
    ["AU", "EU", "TU"].forEach((k) => series(P.data, X, Y, S[k], { color: SCOL[k], width: k === "TU" ? 3.2 : 2.6, dash: DASH[k], alpha: 1 }, 300));
    const lg = g.append("g");
    [["AU", 0], ["EU", 52], ["TU", 104]].forEach(([k, dx]) => {
      lg.append("line").attr("x1", ML + 10 + dx).attr("x2", ML + 30 + dx).attr("y1", MB + 40).attr("y2", MB + 40).attr("stroke", SCOL[k]).attr("stroke-width", 3).attr("stroke-dasharray", DASH[k]);
      text(lg, ML + 34 + dx, MB + 40, k, { size: 16, baseline: "central" });
    });
    const run = sweeper([P], null, null);
    return (anim) => run(0, 400, 2600, anim, 200);
  });

  /* Fig. 5: AU calibration on the energy-shift OOD test set, accurate-label epochs only, both recipes. */
  FIGS.mini5 = miniBox(4, (g) => {
    const H = D.hf_dynamics.energy;
    const X = d3.scaleLinear().domain([0, 300]).range([ML, MR]), Y = d3.scaleLog().domain([1, 300]).range([MB, MT]);
    grid(g, Y, [1, 10, 100], ML, MR, false);
    yAxis(g, Y, ML, [1, 10, 100]);
    xAxis(g, X, MB, [0, 100, 200, 300]);
    miniYLabel(g, "AU calibration error ←");
    text(g, MR, MB + 44, "epochs on accurate labels", { anchor: "end", size: 17, color: MUTED });
    const P = sweepPanel(g, X, MT, MB);
    PROTOCOLS.forEach((pr) => series(P.data, X, Y, H[pr].ENCE.AU, { color: PCOL[pr], width: 3, dash: null, alpha: 1 }));
    PROTOCOLS.forEach((pr, i) => text(g, X(165) + i * 100, MB - 16, pr, { size: 17, weight: 700, color: PCOL[pr], baseline: "central" }));
    const run = sweeper([P], null, null);
    return (anim) => run(0, 300, 2400, anim, 200);
  });

  /* Fig. 6a: acquisition gain over random picks, by signal, for both recipes. */
  FIGS.mini6 = miniBox(5, (g) => {
    const A = D.acquisition.gains, xs = { "HF-only": [0, 1, 2], "LF→HF": [3.6, 4.6, 5.6] };
    const X = d3.scaleLinear().domain([-0.7, 6.3]).range([ML, MR]), Y = d3.scaleLinear().domain([0, 3.3]).range([MB, MT]);
    grid(g, Y, [0, 1, 2, 3], ML, MR, false);
    yAxis(g, Y, ML, [0, 1, 2, 3]);
    miniYLabel(g, "gain over random →");
    const items = [];
    PROTOCOLS.forEach((pr, pi) => {
      SIGNALS.forEach((sg, i) => {
        const v = A[pr][sg], x = X(xs[pr][i]);
        text(g, x, MB + 22, sg, { anchor: "middle", size: 16, color: MUTED });
        const ci = g.append("line").attr("x1", x).attr("x2", x).attr("y1", Y(0)).attr("y2", Y(0)).attr("stroke", PCOL[pr]).attr("stroke-width", 2.6).attr("opacity", 0);
        const gm = g.append("g").attr("opacity", 0), m = marker(gm, sg, x, Y(0), 15, PCOL[pr]);
        items.push({ ci, gm, m, v, x, d: pi * 900 + i * 140 });
      });
      text(g, X(d3.mean(xs[pr])), MB + 44, pr, { anchor: "middle", size: 18, weight: 700, color: PCOL[pr] });
    });
    return (anim) => items.forEach((it) => {
      tr(it.gm, anim, 150, it.d).attr("opacity", 1);
      tr(it.m.outer, anim, 700, it.d, d3.easeBackOut).attr("transform", `translate(${it.x},${Y(it.v.mean)})`);
      tr(it.ci, anim, 500, it.d + 300).attr("opacity", 1).attr("y1", Y(it.v.lo)).attr("y2", Y(it.v.hi));
    });
  });

  /* System shift: molecules never seen in training. */
  FIGS.shift_system = {
    w: 680, h: 360,
    build(svg) {
      const gl = svg.append("g").attr("transform", "translate(0,-100)");
      const train = [["ethanol", 110, 190], ["formaldehyde", 290, 190], ["methylamine", 110, 350], ["water", 290, 350]];
      const tg = train.map(([n, x, y]) => mol(gl, n, x, y, 46).attr("opacity", 0));
      text(gl, 200, 450, "training", { size: 24, anchor: "middle", weight: 700, color: "#13897d" });
      gl.append("rect").attr("x", 20).attr("y", 112).attr("width", 360).attr("height", 305).attr("rx", 18).attr("fill", "none").attr("stroke", "#13897d").attr("stroke-width", 2.4);
      const test = gl.append("g").attr("opacity", 0);
      test.append("rect").attr("x", 430).attr("y", 112).attr("width", 230).attr("height", 305).attr("rx", 18).attr("fill", "none").attr("stroke", "#e05a2b").attr("stroke-width", 2.4).attr("stroke-dasharray", "8,6");
      mol(test, "formamide", 545, 190, 46); mol(test, "hcn", 545, 350, 46);
      text(test, 545, 450, "test: new molecules", { size: 24, anchor: "middle", weight: 700, color: "#e05a2b" });
      return [(anim) => { tg.forEach((t, i) => tr(t, anim, 400, 200 + i * 150).attr("opacity", 1)); tr(test, anim, 500, 1000).attr("opacity", 1); }];
    },
  };

  /* Energy shift: known molecules, higher-energy shapes. */
  FIGS.shift_energy = {
    w: 680, h: 360,
    build(svg) {
      const gr = svg.append("g").attr("transform", "translate(-780,-90)");
      const x0 = 800, x1 = 1440, top = 110, base = 410;
      const X = d3.scaleLinear().domain([-1.6, 1.6]).range([x0 + 20, x1 - 20]), Y = d3.scaleLinear().domain([0, 2.7]).range([base, top]);
      const f = (x) => x * x, cut = 1.0;
      gr.append("rect").attr("x", x0).attr("width", x1 - x0).attr("y", Y(2.7)).attr("height", Y(cut) - Y(2.7)).attr("fill", "#e05a2b").attr("opacity", 0.07);
      gr.append("rect").attr("x", x0).attr("width", x1 - x0).attr("y", Y(cut)).attr("height", Y(0) - Y(cut)).attr("fill", "#13897d").attr("opacity", 0.07);
      gr.append("line").attr("x1", x0).attr("x2", x1).attr("y1", Y(cut)).attr("y2", Y(cut)).attr("stroke", "#8a8a8a").attr("stroke-width", 1.6).attr("stroke-dasharray", "7,5");
      gr.append("path").attr("d", d3.line().x((x) => X(x)).y((x) => Y(f(x)))(d3.range(-1.6, 1.601, 0.02))).attr("fill", "none").attr("stroke", INK).attr("stroke-width", 3.2);
      const arr = arrowDefs(svg, "#444");
      gr.append("line").attr("x1", x0).attr("x2", x0).attr("y1", base).attr("y2", top - 14).attr("stroke", "#444").attr("stroke-width", 1.6).attr("marker-end", arr);
      text(gr, x0 - 14, (top + base) / 2, "energy", { rotate: -90, anchor: "middle", size: 23 });
      const pts = d3.range(-1.55, 1.56, 0.1).map((x) => [x, f(x)]);
      const dots = pts.map(([x, y]) => gr.append("circle").attr("cx", X(x)).attr("cy", Y(y)).attr("r", 0)
        .attr("fill", y <= cut ? "#13897d" : "#e05a2b").attr("stroke", "white").attr("stroke-width", 1.3));
      text(gr, X(0), Y(cut) + 30, "training: low-energy shapes", { size: 22, anchor: "middle", color: "#13897d", weight: 700 });
      const hi = gr.append("g").attr("opacity", 0);
      text(hi, X(0), Y(2.45), "test: higher-energy shapes", { size: 22, anchor: "middle", color: "#e05a2b", weight: 700 });
      mol(gr, "formaldehyde", X(0), Y(0.42), 30);
      mol(hi, "formaldehyde", X(0), Y(1.75), 30, [[0, 0], [0.55, 0], [-0.1, 0.45], [-0.25, -0.1]]);
      return [(anim) => {
        dots.forEach((d, i) => { const low = pts[i][1] <= cut; tr(d, anim, 300, (low ? 200 : 1300) + i * 30).attr("r", 7); });
        tr(hi, anim, 500, 1500).attr("opacity", 1);
      }];
    },
  };

  /* Slide 8: seven predictions, their actual error and their error bar, all drawn at once. Calibration: error bar = error.
     Then the error bars become too small but keep the order: sorting by them still sorts the errors. */
  FIGS.jobs = {
    w: 960, h: 600,
    build(svg) {
      const names = ["ethanol", "formaldehyde", "methylamine", "water", "hcn", "formamide", "acetaldehyde"];
      const err = [1.9, 0.6, 2.6, 1.1, 0.35, 2.2, 3.4];
      const wig = [1.0, 0.93, 1.06, 0.95, 1.1, 0.97, 1.04];
      const small = err.map((e, i) => 0.38 * e * wig[i]);
      const base = 440, Y = d3.scaleLinear().domain([0, 3.9]).range([base, 80]), cxs = d3.range(7).map((k) => 160 + k * 115);
      const order = d3.range(7).sort((a, b) => small[a] - small[b]), slot = [];
      order.forEach((i, k) => { slot[i] = k; });
      const g = svg.append("g");
      g.append("line").attr("x1", 80).attr("x2", 920).attr("y1", base).attr("y2", base).attr("stroke", "#444").attr("stroke-width", 1.6);
      text(g, 60, (base + 80) / 2, "size", { rotate: -90, anchor: "middle", size: 24, color: MUTED });
      legend(svg, [{ patch: true, color: "#9aa0a3", label: "actual error" }, { patch: true, color: "#e05a2b", label: "error bar (uncertainty)" }], 500, 30, 22);
      const cols = err.map((e, i) => {
        const c = g.append("g").attr("transform", `translate(${cxs[i]},0)`);
        const eb = c.append("rect").attr("x", -31).attr("width", 29).attr("y", base).attr("height", 0).attr("fill", "#9aa0a3");
        const ub = c.append("rect").attr("x", 2).attr("width", 29).attr("y", base).attr("height", 0).attr("fill", "#e05a2b");
        const mg = c.append("g").attr("opacity", 0);
        mol(mg, names[i], 0, 505, names[i] === "ethanol" || names[i] === "acetaldehyde" || names[i] === "formamide" ? 24 : 28);
        return { c, eb, ub, mg };
      });
      const setU = (sel, v, anim, delay) => tr(sel, anim, 700, delay).attr("y", Y(v)).attr("height", base - Y(v));
      const tooSmall = g.append("g").attr("opacity", 0);
      const kt = order[6], xt = cxs[6];
      const arrS = arrowDefs(svg, "#c0443d");
      tooSmall.append("line").attr("x1", xt + 44).attr("x2", xt + 44).attr("y1", Y(err[kt]) + 4).attr("y2", Y(small[kt]) - 4)
        .attr("stroke", "#c0443d").attr("stroke-width", 2.6).attr("marker-start", arrS).attr("marker-end", arrS);
      halo(text(tooSmall, xt + 4, Y(err[kt]) - 22, "too small", { size: 23, weight: 700, color: "#c0443d", anchor: "middle" }));
      return [
        (anim) => {
          cols.forEach((o, i) => {
            tr(o.mg, anim, 400, 100).attr("opacity", 1);
            setU(o.eb, err[i], anim, 200); setU(o.ub, err[i], anim, 200);
          });
        },
        (anim) => {
          cols.forEach((o, i) => {
            setU(o.ub, small[i], anim, 200);
            tr(o.c, anim, 900, 1300, d3.easeCubicInOut).attr("transform", `translate(${cxs[slot[i]]},0)`);
          });
          tr(tooSmall, anim, 500, 2400).attr("opacity", 1);
        },
      ];
    },
  };

  /* Slide 9: a 1-D toy with the classical definitions. A gap in the data (lack of knowledge: EU) and a
     noisy region (inherent randomness: AU). One prediction, no ensemble (the decomposition is shown as theory under it, slide 8). */
  FIGS.sources = {
    w: 960, h: 560,
    build(svg) {
      const x0 = 80, x1 = 920, top = 40, base = 480;
      const X = d3.scaleLinear().domain([0, 10]).range([x0, x1]), Y = d3.scaleLinear().domain([-2.4, 2.8]).range([base, top]);
      const f = (x) => 0.9 * Math.sin(0.7 * x + 0.3) + 0.1 * x - 0.3;
      const noise = (x) => 0.06 + 0.5 / (1 + Math.exp(-(x - 6) / 0.35));
      const r = rng(11), pts = [];
      for (const x of d3.range(0.4, 3.45, 0.2)) pts.push([x + 0.06 * normal(r), 0]);
      for (const x of d3.range(6.6, 9.65, 0.2)) pts.push([x + 0.06 * normal(r), 0]);
      pts.forEach((p) => { p[1] = f(p[0]) + noise(p[0]) * normal(r); });
      const gap = (x) => Math.exp(-(((x - 5) / 1.25) ** 2)), amp = [-1.05, -0.5, 0.05, 0.5, 1.0], tilt = [0.3, -0.2, 0.1, -0.3, 0.2];
      const member = (k) => (x) => f(x) + amp[k] * gap(x) + 0.05 * tilt[k] * (x - 5) * (1 - gap(x)) * 0.3;
      const xs = d3.range(0, 10.001, 0.04), mean = (x) => d3.mean(amp.map((_, k) => member(k)(x)));
      const g = svg.append("g"), arr = arrowDefs(svg, "#444");
      g.append("line").attr("x1", x0).attr("x2", x0).attr("y1", base).attr("y2", top - 14).attr("stroke", "#444").attr("stroke-width", 1.6).attr("marker-end", arr);
      g.append("line").attr("x1", x0).attr("x2", x1 + 14).attr("y1", base).attr("y2", base).attr("stroke", "#444").attr("stroke-width", 1.6).attr("marker-end", arr);
      text(g, x0 - 16, (top + base) / 2, "energy", { rotate: -90, anchor: "middle", size: 24 });
      text(g, (x0 + x1) / 2, base + 38, "atomic configuration", { anchor: "middle", size: 24 });
      const euBand = g.append("path").datum(xs).attr("fill", SCOL.EU).attr("opacity", 0)
        .attr("d", d3.area().x((x) => X(x)).y0((x) => Y(d3.min(amp, (_, k) => member(k)(x)) - 0.03)).y1((x) => Y(d3.max(amp, (_, k) => member(k)(x)) + 0.03)));
      const auBand = g.append("path").datum(xs).attr("fill", SCOL.AU).attr("opacity", 0)
        .attr("d", d3.area().x((x) => X(x)).y0((x) => Y(mean(x) - 2.2 * noise(x))).y1((x) => Y(mean(x) + 2.2 * noise(x))));
      const pred = g.append("path").datum(xs).attr("d", d3.line().x((x) => X(x)).y((x) => Y(mean(x)))).attr("fill", "none")
        .attr("stroke", "#1f2d33").attr("stroke-width", 3.4);
      const plen = pred.node().getTotalLength();
      pred.attr("stroke-dasharray", `${plen} ${plen}`).attr("stroke-dashoffset", plen);
      const dots = pts.map(([x, y]) => g.append("circle").attr("cx", X(x)).attr("cy", Y(y)).attr("r", 0).attr("fill", "#1f2d33").attr("stroke", "white").attr("stroke-width", 1.3));
      const eu = g.append("g").attr("opacity", 0), au = g.append("g").attr("opacity", 0);
      halo(text(eu, X(4.6), Y(2.25), "no data here:", { size: 24, anchor: "middle", color: "#a85d0c" }));
      halo(text(eu, X(4.6), Y(1.75), "lack of knowledge", { size: 27, weight: 800, anchor: "middle", color: "#a85d0c" }));
      halo(text(au, X(8.4), Y(2.45), "noisy data:", { size: 24, anchor: "middle", color: "#1f4f8f" }));
      halo(text(au, X(8.4), Y(1.95), "inherent randomness", { size: 27, weight: 800, anchor: "middle", color: "#1f4f8f" }));
      return [
        (anim) => {
          dots.forEach((d, i) => tr(d, anim, 400, 200 + i * 35, d3.easeBackOut).attr("r", 6.5));
          tr(pred, anim, 1400, 1500, d3.easeCubicInOut).attr("stroke-dashoffset", 0);
        },
        (anim) => { tr(euBand, anim, 800).attr("opacity", 0.24); tr(eu, anim, 500, 400).attr("opacity", 1); },
        (anim) => { tr(auBand, anim, 800).attr("opacity", 0.18); tr(au, anim, 500, 400).attr("opacity", 1); },
      ];
    },
  };

  /* Slide 10: both shifts side by side, the second on click. */
  FIGS.shifts = {
    w: 1420, h: 370,
    build(svg) {
      const a = svg.append("g"), b = svg.append("g").attr("opacity", 0);
      const sa = FIGS.shift_system.build(a);
      const sb = FIGS.shift_energy.build(b.append("g").attr("transform", "translate(740,0)"));
      return [sa[0], (anim) => { tr(b, anim, 300).attr("opacity", 1); sb[0](anim); }];
    },
  };

  /* Variants of the ensemble and error-band figures. */
  /* Former slide 10 (removed from the main slides 2026-12-10; unused): hidden until "Practice" (click 1: members + AU), then EU, then TU. */
  FIGS.ensemble_dec = {
    w: 920, h: 470,
    build(svg) {
      const g = svg.append("g").attr("opacity", 0), s = FIGS.ensemble.build(g);
      return [() => {}, (anim) => {
        tr(g, anim, 300).attr("opacity", 1); s[0](anim);
        if (anim) setTimeout(() => s[2](true), 1500); else s[2](false);
      }, s[1], s[3]];
    },
  };
  /* Slide 9 (user 2026-12-12): data, prediction and the EU band in one step (the click that shows the content), then AU. */
  FIGS.sources_eu = {
    w: 960, h: 560,
    build(svg) {
      const g = svg.append("g"), s = FIGS.sources.build(g);
      return [(anim) => {
        s[0](anim);
        if (!anim) { s[1](false); return; }
        setTimeout(() => { if (g.node().isConnected) s[1](true); }, 2700);
      }, s[2]];
    },
  };
  /* Paper Fig. 6a only (teaser 2 in the 10-minute talk): 0 HF-only gains · 1 LF→HF gains. */
  FIGS.acquisition_a = { w: 500, h: 620, build(svg) { return FIGS.acquisition.build(svg, true); } };
  FIGS.wish_band = { w: 960, h: 600, build(svg) { const s = FIGS.wish.build(svg); return [s[0]]; } };

  /* Paper Fig. 2 without the EU-focus step (teaser in the 10-minute talk). */
  FIGS.final_short = {
    w: 900, h: 640,
    build(svg) { const s = FIGS.final.build(svg); return [s[0], s[1], s[3]]; },
  };

  // ------------------------------------------------------------------ controller

  class Figure {
    constructor(el) {
      this.el = el;
      this.spec = FIGS[el.dataset.fig];
      if (!this.spec) throw new Error(`unknown figure ${el.dataset.fig}`);
      this.n = -1;
    }
    rebuild() {
      d3.select(this.el).selectAll("*").interrupt();
      this.el.innerHTML = "";
      const svg = d3.select(this.el).append("svg").attr("viewBox", `0 0 ${this.spec.w} ${this.spec.h}`)
        .attr("role", "img").attr("aria-label", this.el.dataset.fig);
      this.steps = this.spec.build(svg);
      /* data-fold="k": steps 0..k play together on slide entry (item 1 of the findings is visible from the
         start, user 2026-12-12), chained by data-fold-delays (ms after each step); later steps shift down. */
      const k = +(this.el.dataset.fold || 0);
      if (k > 0) {
        const steps = this.steps, delays = (this.el.dataset.foldDelays || "").split(",").map(Number), node = svg.node();
        const first = (anim) => {
          if (!anim) { for (let i = 0; i <= k; i++) steps[i](false); return; }
          steps[0](true);
          let t = 0;
          for (let i = 1; i <= k; i++) {
            t += delays[i - 1] || 1200;
            setTimeout(() => { if (node.isConnected) steps[i](true); }, t);
          }
        };
        this.steps = [first, ...steps.slice(k + 1)];
      }
    }
    /* Show step n: animate only when advancing by one, otherwise jump there. */
    goto(n, anim) {
      n = Math.min(n, (this.steps ? this.steps.length : 99) - 1);
      if (this.steps && n === this.n && n > 0) return;
      if (anim && this.steps && n === this.n + 1) this.steps[n](true);
      else {
        this.rebuild();
        n = Math.min(n, this.steps.length - 1);
        if (anim && n === 0) this.steps[0](true);
        else for (let k = 0; k <= n; k++) this.steps[k](false);
      }
      this.n = n;
    }
    replay() {
      const n = Math.max(this.n, 0);
      if (n === 0) { this.n = -1; this.goto(0, true); return; }
      this.goto(n - 1, false);
      this.goto(n, true);
    }
    last() { this.goto(99, false); }
  }

  window.UQFigures = { Figure, FIGS };
})();
