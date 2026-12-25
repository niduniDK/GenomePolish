/* Base model only: what each decision means, the side panel, the summary and the list of changes. */
(function (global) {
  "use strict";
  const make = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text !== undefined) n.textContent = text; return n; };
  const num = (v) => Number(v).toLocaleString();
  const PAGE = 8;

  const STATUS = { g: "Corrected", v: "Corrected, worth verifying", r: "Needs review, not applied", y: "Uncertain, draft kept", c: "Checked, draft correct", n: "Not checked, reads agree" };
  const TRACKS = [["Corrected", "#2ecc71"], ["To verify", "#38bdf8"], ["Needs review", "#ffa64d"], ["Checked, correct", "#a3b1c9"]];
  const ACTION = {
    auto: ["g", "Corrected", "Applied automatically"],
    "auto (verify)": ["v", "Corrected, verify", "Applied, but among the calls most worth checking"],
    review: ["r", "Needs review", "Not applied. Approve it by hand if the reads support it"],
    keep: ["y", "Draft kept", "Not applied. The call is too uncertain"],
  };
  const PROBLEM = { mismatch: "Wrong base in draft", insertion: "Extra base in draft", deletion: "Missing base in draft", correct: "Draft is correct" };
  const KIND = { sub: "Wrong base", del: "Extra base", ins: "Missing base" };

  const describe = (site, call) => call.change === "sub" ? `${site.assembly_base} → ${call.predicted}`
    : call.change === "del" ? `remove ${site.assembly_base}`
    : call.change === "ins" ? `add ${call.predicted} after ${site.assembly_base}`
    : call.slot ? "no base missing here" : `keep ${site.assembly_base}`;
  const outcome = (call) => call.change ? ACTION[call.action][1] : "no change";
  const probability = (call) => call.p_correct === null ? `model confidence ${call.confidence.toFixed(3)}`
    : `probability correct ${call.p_correct.toFixed(3)}, raw confidence ${call.confidence.toFixed(3)}`;

  function card(id, value, label, text) {
    const node = document.getElementById(id);
    node.classList.toggle("text", Boolean(text));
    node.textContent = value;
    node.nextElementSibling.textContent = label;
  }

  function showSite(site) {
    if (!site.calls) return;                              // no predictions at all
    card("metric-decision", PROBLEM[site.decision], site.change ? `${outcome(site)}. ${ACTION[site.action][2]}` : "Checked by the model, no change needed", true);
    if (site.p_correct === null) card("metric-p-error", site.confidence.toFixed(3), "Model confidence (calibration covers proposed changes only)");
    else card("metric-p-error", site.p_correct.toFixed(3), `Calibrated probability that the change is correct (raw confidence ${site.confidence.toFixed(3)})`);
    const draft = document.getElementById("metric-assembly-base");
    draft.classList.remove("pos");
    card("metric-assembly-base", site.assembly_base, `Draft base at ${num(site.position)}`);
    const kept = site.corrected_base === "-" ? "" : site.corrected_base;
    const result = kept + site.inserted;
    const proposed = site.calls.filter((k) => k.change && !k.action.startsWith("auto")).map((k) => describe(site, k)).join(", ");
    card("metric-corrected-base", result || "removed",
      `In the corrected genome${site.inserted ? ` (${site.inserted} added)` : ""}${proposed ? `. Suggested, not applied: ${proposed}` : ""}`, !result);
  }

  function rationale(site, reads) {
    const rows = [["Finding", PROBLEM[site.decision]], ["Decision", site.change ? `${outcome(site)}. ${ACTION[site.action][2]}` : "Draft base kept"]];
    site.calls.forEach((k) => rows.push([k.slot ? `Insertion slot ${k.slot}` : "Base", `${describe(site, k)}: ${outcome(k)} (${probability(k)})`]));
    [["illumina", "Illumina"], ["ont", "ONT"]].forEach(([key, name]) => {
      const own = reads.filter((r) => r.platform === key), n = (f) => own.filter(f).length;
      rows.push([`${name} reads`, own.length
        ? `${n((r) => r.base === site.assembly_base)} of ${own.length} show ${site.assembly_base}, ${n((r) => r.base === "-")} show no base, ${n((r) => r.indel > 0)} show an extra base after it`
        : "none here"]);
    });
    rows.push(["Note", "In repeats, aligners may place the same missing or extra base at another copy, so check the whole run."]);
    return rows;
  }

  /* Merge bins that share a pixel, then shade by count relative to the busiest visible column. */
  function shade(cv, ctx, label, bins, lo, hi, length) {
    const W = cv.width, size = Math.ceil((hi - lo) / W), counts = [];
    for (let i = lo; i < hi; i += size) {
      let sum = 0;
      for (let j = i; j < Math.min(i + size, hi); j++) sum += bins[j];
      counts.push(sum);
    }
    const max = Math.max(1, ...counts), px = W * size / (hi - lo);
    counts.forEach((count, i) => {
      if (!count) return;
      const x = Math.floor(i * px);
      ctx.globalAlpha = 0.25 + 0.75 * count / max;
      ctx.fillRect(x, 0, Math.max(1, Math.floor((i + 1) * px) - x), cv.height);
    });
    ctx.globalAlpha = 1;
    cv.onmousemove = (ev) => {
      const i = Math.max(0, Math.min(counts.length - 1, Math.floor(ev.offsetX / cv.clientWidth * (hi - lo) / size)));
      const a = lo + i * size, b = Math.min(a + size, hi), at = (k) => k / bins.length * length;
      cv.title = `${label}: ${num(counts[i])} between ${num(Math.floor(at(a)) + 1)} and ${num(Math.ceil(at(b)))} bp`;
    };
  }

  function drawSummary(pane, contigs) {
    const head = ["Contig", "Draft bp", "Corrected bp", "Draft bases kept", "Bases replaced", "Bases added", "Bases removed", "Corrected", "Corrected, verify", "Needs review", "Uncertain, kept"];
    const table = make("table", "pileup-table");
    const line = (tag, cells) => { const tr = table.insertRow(); cells.forEach((v) => tr.append(make(tag, "", typeof v === "number" ? num(v) : v))); };
    line("th", head);
    contigs.forEach((c) => line("td", [c.name, c.length, c.corrected_length, `${c.kept_percent.toFixed(2)}%`, c.sub, c.ins, c.dele, c.auto, c.verify, c.review, c.keep]));
    const panel = make("section", "panel scroll");
    panel.append(make("h2", "", "Draft vs corrected"), table,
      make("p", "muted", "The last four columns count events: one substitution, or a run of neighbouring added or removed bases."));
    pane.prepend(panel);
  }

  /* ---- list of changes ---- */
  const FILTERS = [
    ["To check", (e) => e.action === "review" || e.action === "auto (verify)"],
    ["Needs review", (e) => e.action === "review"],
    ["Corrected", (e) => e.action.startsWith("auto")],
    ["Uncertain, kept", (e) => e.action === "keep"],
    ["All", () => true],
  ];

  function sequences(entry) {
    const box = make("div", "changes-seq");
    [["draft ", entry.draft, "was"], ["new   ", entry.new, "now"]].forEach(([label, text, cls], k) => {
      if (k) box.append("\n");
      box.append(make("span", "lab", label));
      [...text].forEach((ch, i) => box.append(entry.draft[i] === entry.new[i] ? ch : make("span", cls, ch)));
    });
    return box;
  }

  function changesPanel(entries) {
    const panel = make("section", "panel"), bar = make("div", "changes-bar"), wrap = make("div", "scroll"), foot = make("div", "changes-bar");
    let filter = 0, page = 0;
    const buttons = FILTERS.map(([name, test], i) => {
      const b = make("button", "", `${name} (${num(entries.filter(test).length)})`);
      b.type = "button"; b.onclick = () => { filter = i; page = 0; render(); };
      return b;
    });
    bar.append(...buttons);
    const prev = make("button", "", "Previous"), next = make("button", "", "Next"), info = make("span", "muted grow");
    prev.type = next.type = "button";
    prev.onclick = () => { page--; render(); }; next.onclick = () => { page++; render(); };
    foot.append(info, prev, next);

    function render() {
      const list = entries.filter(FILTERS[filter][1]), pages = Math.max(1, Math.ceil(list.length / PAGE));
      buttons.forEach((b, i) => b.setAttribute("aria-pressed", i === filter));
      const table = make("table", "changes-table"), head = table.createTHead().insertRow(), body = table.createTBody();
      ["Contig", "Position", "Problem in draft", "Change", "Probability correct", "Decision"].forEach((h) => head.append(make("th", "", h)));
      list.slice(page * PAGE, (page + 1) * PAGE).forEach((e) => {
        const tr = body.insertRow(), [letter, name] = ACTION[e.action];
        const seq = make("td"); seq.append(sequences(e));
        const pill = make("span", `pill st-${letter}`, name), decision = make("td"); decision.append(pill);
        tr.append(make("td", "", e.contig), make("td", "", num(e.position)),
          make("td", "", `${e.kinds.map((k) => KIND[k]).join(" + ")}${e.bases > 1 ? ` (${e.bases} bases)` : ""}`), seq, make("td", "", e.p.toFixed(3)), decision);
        tr.tabIndex = 0;
        const open = () => {
          global.dispatchEvent(new CustomEvent("polishml:location-requested", { detail: { contig: e.contig, position: e.position } }));
          document.getElementById("location-form").scrollIntoView({ behavior: "smooth", block: "center" });
        };
        tr.onclick = open;
        tr.onkeydown = (ev) => { if (ev.key === "Enter") open(); };
      });
      wrap.replaceChildren(list.length ? table : make("p", "muted", "Nothing in this group."));
      info.textContent = `${num(list.length)} events, page ${page + 1} of ${num(pages)}`;
      prev.disabled = page === 0; next.disabled = page + 1 >= pages;
    }
    panel.append(make("h2", "", "Changes"), make("p", "muted", "Each row is one event. Red is the draft, green is the proposed sequence. Select a row to open it in the viewer."), bar, wrap, foot);
    render();
    return panel;
  }

  global.PolishMLBase = { STATUS, TRACKS, showSite, rationale, shade, drawSummary };

  document.addEventListener("DOMContentLoaded", () => {
    const label = document.getElementById("shap-final-value");
    label.previousSibling.textContent = label.previousSibling.textContent.replace("Final p(error)", "Model confidence");
    const slot = make("div", "");
    document.querySelector(".lazy-alignment").closest(".panel").before(slot);
    fetch("changes.json").then((r) => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); })
      .then((entries) => slot.replaceChildren(changesPanel(entries)))
      .catch((e) => { slot.textContent = `Changes unavailable: ${e.message}`; });
  });
})(window);
