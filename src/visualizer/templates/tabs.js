(function (global) {
  "use strict";
  const $ = (s) => document.querySelector(s);
  const make = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text !== undefined) n.textContent = text; return n; };
  const STATUS = global.PolishMLBase?.STATUS || { g: "Corrected", y: "Low confidence Correct Base", r: "Low confidence Error", n: "Unchanged" };
  const MIN_READS = 3, MIN_FRACTION = 0.5;   // support needed to trust an insertion
  const TRACKS = global.PolishMLBase?.TRACKS || [["Predicted errors", "#ff4d4f"], ["Changed", "#2ecc71"], ["Low confidence", "#ffd60a"]];

  // // ---- tabs: existing nodes are moved, not duplicated ----
  // document.addEventListener("DOMContentLoaded", () => {
  //   const align = $(".lazy-alignment")?.closest(".panel") || $(".dash > section.panel");
  //   const nav = make("nav", "tabs");
  //   const panes = ["Overview", "Genome browser", "Error summary"].map(() => make("div", "pane"));
  //   $(".dash-header").after(nav, ...panes);
  //   const density = make("section", "panel");
  //   density.innerHTML = '<h2>Error density</h2><div id="density"></div>';
  //   const legend = make("div", "status-legend");
  //   Object.entries(STATUS).forEach(([k, v]) => legend.append(make("span", `st st-${k}`, v)));
  //   align.querySelector("h2").after(legend);
  //   panes[0].append(density);
  //   panes[1].append($(".metric-row"), $(".triple-row"));
  //   const show = (i) => {
  //     panes.forEach((p, n) => { p.hidden = n !== i; nav.children[n].setAttribute("aria-selected", n === i); });
  //     if (i === 0) panes[0].append(align);
  //     if (i === 1) panes[1].insertBefore(align, $(".triple-row"));
  //     if (i === 1 && global.Plotly && $("#shap-chart").data) Plotly.Plots.resize($("#shap-chart"));
  //   };
  //   ["Overview", "Genome browser", "Error summary"].forEach((label, i) => {
  //     const b = make("button", "", label); b.type = "button"; b.onclick = () => show(i); nav.append(b);
  //   });
  //   show(0);
  //   fetch("overview.json").then((r) => r.json()).then((d) => { drawDensity(d); drawSummary(panes[2], d); })
  //     .catch((e) => { $("#density").textContent = `Overview unavailable: ${e.message}`; });
  // });

  // ---- single page: density and summary under the header ----
  
  document.addEventListener("DOMContentLoaded", () => {
    const top = make("div", "");
    const density = make("section", "panel");
    
    density.innerHTML = '<h2>Overview of Draft Assembly vs Polished Assmebly. </h2><div id="density1"></div>';

    // right-hand column for the selected-base cards
    const header = $(".dash-header"), cards = $(".metric-row");
    const layout = make("div", "layout"), main = make("div", "main"), side = make("aside", "side");
    const rest = [...$(".dash").children].filter((n) => n !== header && n !== cards);
    header.after(layout);
    layout.append(main, side);
    main.append(...rest);
    side.setAttribute("aria-label", "Selected base");
    side.append(make("h2", "side-title", "Selected base"), cards);
    // ["metric-decision", "metric-p-error", "metric-assembly-base", "metric-corrected-base"].forEach((id, i) => {
    //   const card = document.getElementById(id).parentElement;
    //   card.querySelector(".metric-index").textContent = i + 1;
    //   cards.append(card);
    // });
    
    const support = make("div", "metric-card");
    support.id = "support-card"; support.hidden = true;
    support.innerHTML = '<div class="metric-value"></div><div class="metric-label"></div>';
    cards.append(support);
    window.addEventListener("polishml:base-selected", () => { support.hidden = true; });  // clear stale info
    ["metric-decision", "metric-p-error", "support-card", "metric-assembly-base", "metric-corrected-base"].forEach((id) => {
      const node = document.getElementById(id);
      const card = node.classList.contains("metric-card") ? node : node.parentElement;
      cards.append(card);
    });

    fetch("overview.json")
      .then((r) => r.json())
      .then((d) => { drawSummary(top, d); drawDensity(d); })
      .catch((e) => { $("#density").textContent = `Overview unavailable: ${e.message}`; });
 
    density.innerHTML = '<h2>Error density</h2><div id="density"></div>';
    const densityLegend = make("div", "status-legend");
    TRACKS.forEach(([text, colour]) => {
      const item = make("span", "st", text);
      item.style.setProperty("--s", colour);
      densityLegend.append(item);
    });
    density.querySelector("h2").after(densityLegend);
    top.append(density);
    $(".dash-header").after(top);

    const legend = make("div", "status-legend");
    Object.entries(STATUS).forEach(([k, v]) => legend.append(make("span", `st st-${k}`, v)));
    // $(".lazy-alignment").closest(".panel").querySelector("h2").after(legend);
    $(".lazy-alignment").closest(".panel").querySelector(".legend").after(legend);
  });

  // function drawDensity(contigs) {
  //   contigs.forEach((c) => {
  //     $("#density").append(make("div", "density-name", c.name));
  //     [["Real errors", c.real], ["Predicted errors", c.predicted], ["Changed", c.changed]].forEach(([label, bins]) => {
  //       const row = make("div", "density-row");
  //       row.append(make("span", "align-label", label));
  //       if (!bins) { row.append(make("span", "muted", label === "Real errors" ? "No truth labels (add an is_true_error column)" : "No predictions")); }
  //       else {
  //         const cv = make("canvas"); cv.width = bins.length; cv.height = 18;
  //         const ctx = cv.getContext("2d"), max = Math.max(1, ...bins);
  //         ctx.fillStyle = label === "Changed" ? "#2ecc71" : "#605858";
  //         bins.forEach((v, x) => { if (v) { ctx.globalAlpha = 0.25 + 0.75 * v / max; ctx.fillRect(x, 0, 1, 18); } });
  //         cv.onclick = (ev) => global.dispatchEvent(new CustomEvent("polishml:location-requested", {
  //           detail: { contig: c.name, position: Math.max(1, Math.round(ev.offsetX / cv.clientWidth * c.length)) } }));
  //         row.append(cv);
  //       }
  //       $("#density").append(row);
  //     });
  //   });
  // }

  // function drawDensity(contigs) {
  //   contigs.forEach((c) => {
  //     $("#density").append(make("div", "density-name", c.name));
  //     [["Predicted errors", c.predicted, "#ff4d4f"], ["Changed", c.changed, "#2ecc71"]].forEach(([label, bins, colour]) => {
  //       const row = make("div", "density-row");
  //       row.append(make("span", "align-label", label));
  //       if (!bins) row.append(make("span", "muted", "No predictions"));
  //       else {
  //         const cv = make("canvas"); cv.width = bins.length; cv.height = 18;
  //         const ctx = cv.getContext("2d");
  //         bins.forEach((v, x) => { ctx.fillStyle = v ? colour : "#6b7280"; ctx.fillRect(x, 0, 1, 18); });
  //         cv.onclick = (ev) => global.dispatchEvent(new CustomEvent("polishml:location-requested", {
  //           detail: { contig: c.name, position: Math.max(1, Math.round(ev.offsetX / cv.clientWidth * c.length)) } }));
  //         row.append(cv);
  //       }
  //       $("#density").append(row);
  //     });
  //   });
  // }

  // calls move(fraction of the width) on horizontal scroll or drag
  function scrollable(node, move) {
    let x = null, dragged = false;
    node.classList.add("scrollable");
    node.addEventListener("wheel", (e) => {
      const d = e.shiftKey ? e.deltaX || e.deltaY : e.deltaX;
      if (!d || (!e.shiftKey && Math.abs(d) < Math.abs(e.deltaY))) return;
      e.preventDefault();
      move(d / node.clientWidth);
    }, { passive: false });
    node.addEventListener("pointerdown", (e) => { x = e.clientX; dragged = false; });
    node.addEventListener("pointermove", (e) => {
      if (x === null || !e.buttons || (!dragged && Math.abs(e.clientX - x) < 4)) return;
      if (!dragged) node.setPointerCapture(e.pointerId);
      dragged = true;
      move((x - e.clientX) / node.clientWidth);
      x = e.clientX;
    });
    node.addEventListener("pointerup", () => { x = null; });
    node.addEventListener("click", (e) => { if (dragged) { e.stopPropagation(); dragged = false; } }, true);
  }

  function drawDensity(contigs) {
    const W = 1000;
    contigs.forEach((c) => {
      const n = c.changed.length;            // number of bins
      let lo = 0, hi = n;                    // visible bin range
      const draws = [];
      const head = make("div", "density-name", c.name);
      const info = make("span", "muted");
      const render = () => {
        draws.forEach((d) => d());
        info.textContent = ` ${Math.floor(lo / n * c.length + 1).toLocaleString()} to ${Math.ceil(hi / n * c.length).toLocaleString()} bp`;
      };
      const view = (start, size) => {
        size = Math.round(Math.max(Math.min(20, n), Math.min(n, size)));
        lo = Math.round(Math.max(0, Math.min(n - size, start)));
        hi = lo + size;
        render();
      };
      [["Zoom in", () => view(lo + (hi - lo) / 4, (hi - lo) / 2)],
       ["Zoom out", () => view(lo - (hi - lo) / 2, (hi - lo) * 2)],
       ["◀", () => view(lo - (hi - lo) / 2, hi - lo)],
       ["▶", () => view(lo + (hi - lo) / 2, hi - lo)],
       ["Reset", () => view(0, n)]].forEach(([text, action]) => {
        const b = make("button", "density-btn", text); b.type = "button"; b.onclick = action; head.append(b);
        if (text === "◀" || text === "▶") b.setAttribute("aria-label", text === "◀" ? "Pan left" : "Pan right");
      });
      head.append(info);
      $("#density").append(head);
      const ruler = make("div", "density-row"), ticks = make("div", "density-ruler");
      ruler.append(make("span", "align-label", "Position (bp)"), ticks);
      $("#density").append(ruler);
      // const slider = make("input", "genome-slider"); slider.type = "range"; slider.min = 0;
      // slider.oninput = () => view(Number(slider.value), hi - lo);
      draws.push(() => {
        const a = lo / n * c.length, b = hi / n * c.length;
        const rough = (b - a) / 6, mag = 10 ** Math.floor(Math.log10(rough));
        const step = Math.max(1, [1, 2, 5, 10].find((m) => m * mag >= rough) * mag);
        ticks.replaceChildren();
        for (let p = Math.ceil(a / step) * step; p <= b; p += step) {
          const t = make("span", "", p.toLocaleString());
          t.style.left = `${(p - a) / (b - a) * 100}%`;
          ticks.append(t);
        }
        // slider.max = n - (hi - lo); slider.value = lo; slider.disabled = hi - lo >= n;
      });

      (c.tracks ? c.tracks.map((t) => [t.label, t.bins, t.marks]) : [["Predicted errors", c.predicted, c.predicted_at], ["Changed", c.changed, c.changed_at], ["Low confidence", c.low_bins, c.low_at]]).forEach(([label, bins, marks], k) => {
        const colour = TRACKS[k][1];
        const row = make("div", "density-row");
        row.append(make("span", "align-label", label));
        if (!bins) row.append(make("span", "muted", "No predictions"));
        else {
          const cv = make("canvas"); cv.width = W; cv.height = 18;
          const ctx = cv.getContext("2d");
          draws.push(() => {
            ctx.clearRect(0, 0, W, 18);
            ctx.fillStyle = colour;
            if (c.tracks) { global.PolishMLBase.shade(cv, ctx, label, bins, lo, hi, c.length); return; }
            const px = W / (hi - lo);
            for (let i = lo; i < hi; i++) if (bins[i]) ctx.fillRect(Math.floor((i - lo) * px), 0, Math.max(1, Math.ceil(px)), 18);
          });
          // cv.onclick = (ev) => global.dispatchEvent(new CustomEvent("polishml:location-requested", {
          //   detail: { contig: c.name, position: Math.max(1, Math.round((lo + ev.offsetX / cv.clientWidth * (hi - lo)) / n * c.length)) } }));
          // const marks = (label === "Changed" ? c.changed_at : label === "Low confidence" ? c.low_at : c.predicted_at) || [];
          // cv.onclick = (ev) => {
          //   const clicked = (lo + ev.offsetX / cv.clientWidth * (hi - lo)) / n * c.length;
          //   // const marks = (label === "Changed" ? c.changed_at : c.predicted_at) || [];
          //   const position = marks.length
          //     ? marks.reduce((best, m) => Math.abs(m - clicked) < Math.abs(best - clicked) ? m : best)
          //     : Math.max(1, Math.round(clicked));
          //   global.dispatchEvent(new CustomEvent("polishml:location-requested", { detail: { contig: c.name, position } }));
          // };

          cv.onclick = (ev) => {
            const clicked = (lo + ev.offsetX / cv.clientWidth * (hi - lo)) / n * c.length;
            let position = Math.max(1, Math.round(clicked));
            if (marks && marks.length) {
              let a = 0, b = marks.length - 1;           // binary search for the nearest mark
              while (a < b) { const m = (a + b) >> 1; if (marks[m] < clicked) a = m + 1; else b = m; }
              position = a > 0 && clicked - marks[a - 1] <= marks[a] - clicked ? marks[a - 1] : marks[a];
            }
            global.dispatchEvent(new CustomEvent("polishml:location-requested", { detail: { contig: c.name, position } }));
          };

          let carry = 0;
          scrollable(cv, (f) => {
            carry += f * (hi - lo);
            const k = Math.trunc(carry);
            if (k) { carry -= k; view(lo + k, hi - lo); }
          });

          row.append(cv);
        }
        $("#density").append(row);
      });
      // $("#density").append(slider);
      render();
    });
  }

  function drawSummary(pane, contigs) {
    if (global.PolishMLBase) { global.PolishMLBase.drawSummary(pane, contigs); return; }
    const head = ["Contig", "Draft bp", "Corrected bp", "Substitutions", "Insertions", "Deletions", "Edits per 100 kbp", "unchanged", "Low confidence"];
    const rows = contigs.map((c) => [c.name, c.length, c.corrected_length, c.sub, c.ins, c.dele, ((c.sub + c.ins + c.dele) / Math.max(c.length, 1) * 1e5).toFixed(2), c.unchanged ?? "n/a", c.low ?? "n/a"]);
    const table = make("table", "pileup-table");
    [head, ...rows].forEach((r, i) => { const tr = table.insertRow(); r.forEach((v) => tr.append(make(i ? "td" : "th", "", typeof v === "number" ? v.toLocaleString() : v))); });
    const s = make("section", "panel scroll");
    // s.append(make("h2", "", "Draft vs corrected"), table, make("p", "muted", "These are differences between the two assemblies, not verified errors. Use a reference (for example with QUAST) to verify them."));
    s.append(make("h2", "", "Draft vs corrected"), table);
    pane.prepend(s);
  }

  // ---- status track and coordinate ruler for the visible columns ----
  function decorate(container, cells, selected) {
    container.querySelectorAll(".extra-row").forEach((n) => n.remove());
    const positions = cells.map((c) => Number(c.dataset.position) || null);
    const real = positions.filter(Boolean);
    if (!real.length) return;
    const step = [1, 5, 10, 20, 25, 50].find((s) => cells.length / s <= 10) || 100;
    const track = (label, fill) => {
      const row = make("div", "align-row extra-row"), body = make("div", "alignment-content"), grid = make("div", "alignment-window");
      grid.style.gridTemplateColumns = `repeat(${cells.length}, minmax(0, 1fr))`;
      cells.forEach((c, i) => grid.append(fill(c, positions[i])));
      body.append(grid); row.append(make("span", "align-label", label), body);
      return row;
    };
    container.prepend(track(`${real[0].toLocaleString()} to ${real.at(-1).toLocaleString()}`, (c, p) => {
      const tick = p && p % step === 0, t = make("span", "tick" + (tick ? " major" : "") + (p && p === selected ? " here" : ""), tick ? p.toLocaleString() : "");
      if (p === selected) t.title = `Selected: ${p}`;
      return t;
    }));
    container.append(track("Status", (c) => { const s = make("span", `st-cell st-${c.dataset.status}`); s.title = STATUS[c.dataset.status]; return s; }));
  }

  // ---- pileup evidence and structured rationale ----
  function histogram(title, values, edges) {
    const box = make("div", "hist"); box.append(make("b", "", title));
    const n = edges.map((lo, i) => values.filter((v) => v >= lo && v < (edges[i + 1] ?? Infinity)).length);
    n.forEach((count, i) => {
      const row = make("div", "hist-row"), bar = make("i");
      bar.style.width = `${count / Math.max(1, ...n) * 60}%`;
      row.append(make("span", "", `${edges[i]}+`), bar, make("span", "", count));
      box.append(row);
    });
    return box;
  }


  function supportCard(site, data) {
    const card = $("#support-card");
    const isDeletion = !global.PolishMLBase && String(site.decision).trim().toLowerCase() === "deletion";
    card.hidden = !isDeletion;
    if (!isDeletion) return;
    const reads = data.reads || [];
    const n = reads.filter((r) => r.indel > 0).length;
    const ok = n >= MIN_READS && n / Math.max(1, reads.length) >= MIN_FRACTION;
    card.querySelector(".metric-value").textContent = `${n} / ${reads.length}`;
    card.querySelector(".metric-label").textContent = ok ? "reads support the insertion" : "Not enough read support to correct";
    card.classList.toggle("weak", !ok);
  }

  function matrix(site, data, reads) {
    const ws = data.window_start, W = data.window_width, ref = (data.ref || "").padEnd(W);
    const focal = Number(site.position) - ws, cov = new Map(data.coverage || []);
    const max = Math.max(1, ...cov.values()), idx = [...Array(W).keys()];
    const wrap = make("div", "pm"); wrap.style.setProperty("--w", W);
    const cell = (cls, text = "") => make("span", `pm-c ${cls}`, text);
    const row = (cls, label, cells, info = "") => {
      const r = make("div", `pm-row ${cls}`);
      r.append(make("span", "pm-lab", label), ...cells, make("span", "pm-info", info));
      wrap.append(r);
    };
    row("pm-cov", "Coverage", idx.map((i) => {
      const d = cov.get(ws + i) || 0, b = make("i", i === focal ? "pm-focal" : "");
      b.style.height = `${Math.round(d / max * 44)}px`; b.title = `${ws + i}: ${d} reads`; return b;
    }), `max ${max}`);
    row("pm-ruler", "Position", idx.map((i) => cell("", (ws + i) % 10 === 0 ? String(ws + i) : "")));
    row("", "Draft", idx.map((i) => cell(`pm-ref${i === focal ? " pm-focal" : ""}`, ref[i].trim())));
    reads.forEach((r) => row("", `${r.strand} ${r.platform}`, idx.map((i) => {
      const ch = r.win[i];
      if (!ch || ch === " ") return cell("");
      const base = ch.toUpperCase(), del = base === "-", dev = ref[i].trim() && base !== ref[i];
      const c = cell([del ? "pm-del" : dev ? "pm-dev" : "pm-ok", ch !== base && "pm-ins",
        i === focal && "pm-focal", ws + i === r.cl && "pm-clip-l", ws + i === r.cr && "pm-clip-r"].filter(Boolean).join(" "),
        del ? "–" : base);
      c.style.opacity = del ? 1 : 0.35 + 0.65 * Math.min(r.q[i], 40) / 40;
      c.title = `${ws + i}: ${base}, BQ ${r.q[i]}`;
      return c;
    }), `MQ ${r.mq}${r.clipped ? " soft-clip" : ""}`));

    const legend = make("div", "pm-legend");
    // legend.style.cssText = "display:flex;flex-wrap:wrap;align-items:center;gap:6px 14px;margin-top:8px";
    legend.style.cssText = "display:flex;flex-wrap:wrap;align-items:center;gap:8px 18px;margin-top:12px;padding:10px 12px;border-top:1px solid var(--panel-border)";
    const legendItem = (cls, text, sample = "A") => {
      const item = make("span", "");
      item.style.cssText = "display:inline-flex;align-items:center;gap:5px;white-space:nowrap";
      item.append(cell(cls, sample), make("span", "", text));
      legend.append(item);
    };
    legendItem("pm-ref", "Match to draft");
    legendItem("pm-dev", "Mismatch");
    legendItem("pm-del", "Deletion", "–");
    legendItem("pm-ok pm-ins", "Insertion", "|");
    legendItem("pm-ok pm-clip-l", "Soft-clip boundary");
    const lowQuality = cell("pm-ok", "A"); lowQuality.style.opacity = "0.4";
    const lowQualityItem = make("span", "");
    lowQualityItem.style.cssText = "display:inline-flex;align-items:center;gap:5px;white-space:nowrap";
    lowQualityItem.append(lowQuality, make("span", "", "Low base quality")); legend.append(lowQualityItem);
    wrap.append(legend);
    return wrap;
  }

  function evidence(site, data) {
    supportCard(site, data);
    let box = $("#evidence");
    if (!box) { box = make("div", ""); box.id = "evidence"; $("#read-support-summary").after(box); }
    const reads = data.reads || [], ref = site.assembly_base, alt = site.corrected_base;
    const based = reads.filter((r) => r.base !== "-");
    const n = (f) => reads.filter(f).length;
    const strands = (b) => `${n((r) => r.base === b && r.strand === "+")} forward, ${n((r) => r.base === b && r.strand === "-")} reverse`;
    const indel = `${n((r) => r.indel > 0)} insertion, ${n((r) => r.base === "-" || r.indel < 0)} deletion, ${n((r) => r.clipped)} soft-clipped`;
    const mean = (k) => based.length ? (based.reduce((s, r) => s + r[k], 0) / based.length).toFixed(1) : "n/a";
    const list = (pairs) => { const dl = make("dl", "facts"); pairs.forEach(([k, v]) => dl.append(make("dt", "", k), make("dd", "", v))); return dl; };

    // const cov = make("div", "hist"); cov.append(make("b", "", "Coverage around this position"));
    // const strip = make("div", "cov"), max = Math.max(1, ...(data.coverage || []).map((c) => c[1]));
    // (data.coverage || []).forEach(([p, d]) => { const i = make("i", p === Number(site.position) ? "here" : ""); i.style.height = `${d / max * 100}%`; i.title = `${p}: ${d} reads`; strip.append(i); });
    // cov.append(strip);
    box.replaceChildren(
      list([["Reference (draft) nucleotide", ref], ["Depth", reads.length], [`Support for ${ref}`, strands(ref)],
        ...[...new Set(reads.map((r) => r.base))].filter((b) => b !== ref).map((b) => [`Support for ${b}`, strands(b)]),
        ["Indels and clips", indel]]),
      histogram("Base quality", based.map((r) => r.bq), [0, 10, 20, 30, 40]),
      histogram("Mapping quality", reads.map((r) => r.mq), [0, 1, 20, 40, 60]),
      );

    if (global.PolishMLBase) { $("#rationale").replaceChildren(list(global.PolishMLBase.rationale(site, reads))); return; }
    const nRef = n((r) => r.base === ref), nAlt = n((r) => r.base === (alt === "-" ? "-" : alt));
    const changed = ref !== alt, p = Number(site.p_error);
    const verdict = reads.length < 5 ? "Too few reads to judge."
      : changed ? (nAlt > reads.length / 2 ? "Most reads agree with the change." : "Reads do not clearly support the change. Review it.")
      : (nRef > reads.length / 2 ? "Most reads agree with the draft base." : "Reads disagree with the retained draft base. Review it.");
    $("#rationale").replaceChildren(list([
      ["Model decision", `${site.decision} (p(error) ${p.toFixed(3)}${p > 0.5 && p < 0.95 ? ", low confidence" : ""})`],
      ["Proposed change", changed ? `${ref} to ${alt}` : `None, ${ref} retained`],
      // ["Read support", `${ref}: ${nRef}, ${changed ? `${alt}: ${nAlt}, ` : ""}total ${reads.length}`],
      ["Read support", `${ref}: ${nRef}, ${`${alt}: ${nAlt}, `}total ${reads.length}`],
      ["Quality", `Mean BQ ${mean("bq")}, mean MAPQ ${mean("mq")}`],
      ["Indels and clips", indel],
      ["Pileup assessment", verdict],
    ]));
  }

  // ---- feature explanations ----
  const EXACT = { ont_alt_mean_bq: "Mean base quality of ONT reads supporting alternative alleles.", homopolymer_length: "Length of the homopolymer region.", ont_strand_bias: "Difference in ONT read support between sequencing strands." };
  const WORDS = { ont: "ONT reads", illumina: "Illumina reads", alt: "alternative alleles", ref: "the draft base", mean: "mean", std: "spread", bq: "base quality", mq: "mapping quality", mapq: "mapping quality", coverage: "coverage", depth: "read depth", frac: "fraction", ratio: "ratio", ins: "insertions", del: "deletions", clip: "soft clipping", gc: "GC content", entropy: "base mixture" };
  function explain(name) {
    return EXACT[name] || "Model input built from: " + name.split("_").map((w) => WORDS[w] || w).join(", ") + ". See the feature engineering script for the exact definition.";
  }
  function bindShap(id) {
    const chart = document.getElementById(id);
    let out = $("#feature-help");
    if (!out) { out = make("p", "feature-help", "Select a bar to see what the feature means."); out.id = "feature-help"; chart.after(out); }
    chart.removeAllListeners?.("plotly_click");
    chart.on?.("plotly_click", (e) => { out.textContent = `${e.points[0].y}: ${explain(e.points[0].y)}`; });
  }

  // global.PolishMLTabs = { decorate, evidence, bindShap };
  global.PolishMLTabs = { decorate, evidence, bindShap, scrollable, matrix };
})(window);

