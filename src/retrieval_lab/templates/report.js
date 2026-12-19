"use strict";
const $ = id => document.getElementById(id);
const data = JSON.parse($("data").textContent);
const source = JSON.parse(data.json);
const results = Array.isArray(source) ? source : [source];
const labels = {bm25: "BM25", vector: "Vector", hybrid: "Hybrid", rerank: "Rerank"};
const colors = ["#3665c8", "#d17c22", "#8462c7", "#008475", "#bb5176", "#3398b6", "#82723f", "#436579"];
const metrics = {recall:"Recall", mrr:"MRR", ndcg:"NDCG"};
const format = (x, digits = 2) => Number.isFinite(x) ? x.toFixed(digits) : "—";
const count = x => x.toLocaleString("en-US");
function element(tag, value, cls) {
  const el = document.createElement(tag);
  if (value != null) el.textContent = value;
  if (cls) el.className = cls;
  return el;
}
function row(container, cells, tag = "td", cls) {
  const tr = element("tr", null, cls);
  for (const cell of cells) {
    const col = element(tag);
    if (cell instanceof Node) col.append(cell);
    else col.textContent = cell;
    tr.append(col);
  }
  container.append(tr);
  return tr;
}
function option(select, value, text) {
  const opt = element("option", text);
  opt.value = value;
  select.append(opt);
}
const entries = results.flatMap((item, i) => {
  const group = item.reports || [item];
  return group.map(r => {
    const name = data.check ? ["Baseline", "Candidate"][i] : item.run?.name || "Run " + (i + 1);
    return {r, run: item.run, name, queries: new Map(r.queries.map(q => [q.question.id, q]))};
  });
});
const first = entries[0].r;
if (data.check) {
  const verdict = $("verdict");
  verdict.hidden = false;
  verdict.open = data.check.rows.some(cells => ["FAIL", "UNCERTAIN"].includes(cells.at(-1)));
  verdict.querySelector("p").textContent = data.check.note;
  row(verdict.querySelector("thead"), data.check.headers, "th");
  const body = verdict.querySelector("tbody");
  for (const cells of data.check.rows) {
    const status = cells.at(-1);
    const cls = {PASS:"positive", FAIL:"negative", ADVISORY:"dim", UNCERTAIN:"dim"}[status];
    row(body, [...cells.slice(0,-1), element("span", status, cls)]);
  }
}
const sweep = results.length > 1;
const commonStrategy = entries.every(e => e.r.strategy === first.strategy);
const varied = Object.keys(first.config).filter(k => entries.some(e => e.r.config[k] !== first.config[k]));
if (sweep) {
  document.querySelector(".scores h2").textContent =
    commonStrategy ? labels[first.strategy] + " run comparison" : "Run comparison";
}
const topK = first.config.top_k;
const comparable = entries.every(({r}) => r.corpus_sha256 === first.corpus_sha256 &&
  r.dataset_sha256 === first.dataset_sha256 && r.config.top_k === topK);
const suffix = comparable ? "@" + topK : "@K";
entries.forEach((entry, i) => {
  entry.color = colors[i % colors.length];
  entry.index = i;
  const strategy = labels[entry.r.strategy];
  entry.label = sweep ? entry.name : strategy;
  if (sweep && !commonStrategy) entry.label += " · " + strategy;
  if (!comparable) entry.label += " · K=" + entry.r.config.top_k;
  for (const id of ["choice", "base", "target"]) option($(id), i, entry.label);
});
const context = [count(first.document_count) + " documents", count(first.queries.length) + " queries"];
if (comparable) context.push("Top " + topK);
context.push(sweep ? results.length + " runs" :
  entries.length + (entries.length === 1 ? " strategy" : " strategies"));
$("context").append(...context.map(x => element("span", x)));
const datedReport = data.check ? entries.at(-1).r : first;
$("date").textContent = new Date(datedReport.created_at).toLocaleDateString("en-US", {
  day:"numeric", month:"long", year:"numeric", timeZone:"UTC"
});
$("fingerprint").textContent = "Corpus · " + first.corpus_sha256.slice(0, 10);
if (!comparable) {
  $("warning").hidden = false;
  $("warning").textContent = "Different inputs or cutoffs. Scores are shown separately. Query comparisons require matching inputs and K.";
  document.querySelector(".explorer").hidden = true;
}
for (const [key, label] of Object.entries(metrics)) option($("metric"), key, label + suffix);
const latency = entry => entry.r.performance?.[$("percentile").value];
const quality = entry => entry.r.metrics[$("metric").value];
const percentile = () => $("percentile").value.slice(0, 3).toUpperCase();
function colorDot(entry) {
  const dot = element("span", null, "dot");
  dot.style.backgroundColor = entry.color;
  return dot;
}
function highlight(index) {
  document.querySelectorAll("[data-point]").forEach(el => {
    el.classList.toggle("active", el.dataset.point === String(index));
  });
}
function connect(node, entry) {
  node.dataset.point = entry.index;
  node.onmouseenter = node.onfocus = () => highlight(entry.index);
  node.onmouseleave = node.onblur = () => highlight(-1);
  node.onclick = () => details(entry.index);
}
function scores() {
  const table = $("summary");
  const body = table.tBodies[0];
  body.replaceChildren();
  table.tHead.replaceChildren();
  row(table.tHead, [sweep ? "Run" : "Strategy", ...Object.values(metrics).map(m => m + suffix), percentile() + " (ms)"], "th");
  const columns = Object.keys(metrics);
  const maxima = columns.map(key => Math.max(...entries.map(e => e.r.metrics[key])));
  const fastest = Math.min(...entries.map(e => latency(e) ?? Infinity));
  function cell(text, best) {
    return element("span", text, comparable && best && entries.length > 1 ? "best" : "");
  }
  for (const entry of entries) {
    const name = element("button");
    name.append(colorDot(entry), entry.label);
    if (sweep && varied.length) {
      const fields = varied.map(k => {
        const value = entry.r.config[k];
        if (k === "chunk_size") return value + " words";
        if (k === "chunking") return value;
        return k.replace("bm25_", "").replaceAll("_", " ") + "=" + value;
      });
      name.append(element("small", fields.join(" · ")));
    }
    name.title = "Inspect run details";
    const values = columns.map((key, i) => {
      const value = entry.r.metrics[key];
      const el = cell(format(value, 4), value === maxima[i]);
      const ci = entry.r.confidence_95?.[key];
      if (ci) el.title = "95% CI · " + format(ci.low, 4) + " – " + format(ci.high, 4);
      return el;
    });
    const tr = row(body, [name, ...values, cell(format(latency(entry)), latency(entry) === fastest)]);
    connect(tr, entry);
  }
  const note = $("insight");
  note.replaceChildren();
  if (comparable && entries.length > 1) {
    const best = entries.reduce((a,b) => quality(a) >= quality(b) ? a : b);
    const fast = entries.find(e => latency(e) === fastest);
    const metric = metrics[$("metric").value] + suffix;
    if (fast && best !== fast && latency(best) != null && fastest > 0) {
      const diff = format(100 * (quality(best) - quality(fast)));
      note.append(element("b", best.label), " vs. ", element("b", fast.label), "  ·  ",
        element("b", "+" + diff + " pp"), " " + metric + " at ",
        element("b", format(latency(best) / fastest, 1) + "×"), " the " + percentile() + " latency.");
    } else note.textContent = "Highest " + metric + " · " + format(quality(best), 4);
  } else note.textContent = "Select a strategy to view settings and timings.";
}

function chart() {
  const box = $("chart");
  box.replaceChildren();
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "chart");
  svg.setAttribute("aria-label", "Quality and query latency by strategy");
  box.append(svg);
  const width = svg.clientWidth, height = svg.clientHeight;
  const left = 51, right = width - 21, top = 19, bottom = height - 46;
  const points = entries.filter(e => Number.isFinite(latency(e)));
  if (!points.length) {
    box.replaceChildren(element("p", "No latency measurements in this report.", "dim"));
    return;
  }
  function draw(tag, attrs, content, parent = svg) {
    const node = document.createElementNS(svg.namespaceURI, tag);
    for (const [key,val] of Object.entries(attrs)) node.setAttribute(key, val);
    if (content != null) node.textContent = content;
    parent.append(node);
    return node;
  }
  const low = Math.min(...points.map(latency)), high = Math.max(...points.map(latency));
  const log = low > 0 && high / low > 10;
  const padding = Math.max((high-low) * .1, high * .025, .001);
  const minX = log ? Math.log10(low) - 0.12 : Math.max(0,low-padding);
  const maxX = log ? Math.log10(high) + 0.12 : high+padding;
  const x = n => left + (right-left) * ((log ? Math.log10(n) : n) - minX) / (maxX-minX);
  const minQ = Math.min(...points.map(quality)), maxQ = Math.max(...points.map(quality));
  const span = Math.max(maxQ-minQ, .04);
  const minY = Math.max(0, Math.floor((minQ - span * .2) * 100) / 100);
  const maxY = Math.min(1, Math.ceil((maxQ + span * .2) * 100) / 100);
  const y = n => bottom - (bottom-top) * (n - minY) / (maxY - minY);
  for (let i = 0; i <= 4; i++) {
    const q = minY + (maxY - minY) * i / 4;
    draw("line", {x1:left, x2:right, y1:y(q), y2:y(q), class:i ? "" : "axis"});
    draw("text", {x:left-9, y:y(q)+4, "text-anchor":"end"}, format(q, 3));
  }
  const ticks = width < 400 ? 3 : 5;
  for (let i = 0; i <= ticks; i++) {
    const pos = minX + (maxX - minX) * i / ticks;
    const n = log ? 10 ** pos : pos;
    const px = x(n);
    draw("line", {x1:px, x2:px, y1:top, y2:bottom});
    draw("text", {x:px, y:bottom + 18, "text-anchor":"middle"}, Number(n.toPrecision(log ? 2 : 4)));
  }
  draw("text", {x:(left+right)/2, y:height-3, "text-anchor":"middle"},
    percentile() + " latency (ms)" + (log ? " · log scale" : ""));
  const placed = points.map(e => ({py:y(quality(e)), start:x(latency(e))-8, end:x(latency(e))+8}));
  for (const entry of points) {
    const px = x(latency(entry)), py = y(quality(entry));
    const text = entry.label + " · " + format(quality(entry),4) + " · " + format(latency(entry)) + " ms";
    const g = draw("g", {tabindex:0, role:"button", "aria-label":text});
    draw("title", {}, text, g);
    draw("circle", {cx:px,cy:py,r:6,fill:entry.color,stroke:entry.color,"stroke-opacity":.18,"stroke-width":4}, null, g);
    connect(g,entry);
    g.onkeydown = ev => {
      if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); details(entry.index); }
    };
    const label = entry.label;
    for (const alignRight of [px > (left+right)/2, px <= (left+right)/2]) {
      const start = alignRight ? px-12-label.length*7 : px+12;
      const end = start + label.length*7;
      if (start < left || end > right || placed.some(p => Math.abs(p.py-py)<17 && end>p.start && start<p.end)) continue;
      placed.push({py,start,end});
      draw("text", {x:px+(alignRight?-12:12),y:py+4,"text-anchor":alignRight?"end":"start",class:"label"}, label, g);
      break;
    }
  }
}
function update() { scores(); chart(); }
$("metric").onchange = $("percentile").onchange = update;
new ResizeObserver(chart).observe($("chart"));
update();

function details(index) {
  const {run, r} = entries[index];
  $("choice").value = index;
  const params = $("parameters");
  params.replaceChildren();
  function group(heading, values) {
    const dl = element("dl");
    for (const [key,value] of Object.entries(values)) {
      if (value == null) continue;
      dl.append(element("dt",key.replaceAll("_"," ")), element("dd",value));
    }
    if (dl.childElementCount) params.append(element("h3",heading),dl);
  }
  group("Experiment", {
    Run:run?.name, ID:run?.id, Dataset:run?.dataset, Created:r.created_at,
    "Query limit":run?.query_limit, "Sampling seed":run?.sampling_seed,
    Documents:count(r.document_count), Chunks:count(r.chunk_count), Queries:count(r.queries.length),
    "Corpus SHA-256":r.corpus_sha256, "Dataset SHA-256":r.dataset_sha256,
  });
  group("Settings",r.config);
  if (r.confidence_95) group("95% bootstrap intervals",Object.fromEntries(
    Object.entries(r.confidence_95).map(([key,ci]) => [key, format(ci.low,4)+" – "+format(ci.high,4)])
  ));
  const timing = r.performance;
  if (timing) {
    group("Timings", {
      "Index (ms)":format(timing.index_ms), "P50 (ms)":format(timing.p50_ms), "P95 (ms)":format(timing.p95_ms),
      ...Object.fromEntries(Object.entries(timing.stages || {}).map(([stage,t]) => [stage+" P95 (ms)",format(t.p95_ms)]))
    });
    if (timing.embeddings) group("Embeddings",timing.embeddings);
    if (timing.reranker) group("Reranker",timing.reranker);
  }
  if (run) group("Run resources",{
    "Elapsed (s)":format(run.elapsed_s), "CPU (s)":format(run.cpu_s),
    "Process peak (MiB)":format(run.process_peak_rss_mib), "Embedding tokens":run.embedding_tokens,
    "Estimated compute (USD)":run.compute_usd, "Estimated embeddings (USD)":run.embedding_usd,
  });
  if (run?.environment) {
    const {versions, ...environment} = run.environment;
    group("Environment",environment);
    group("Packages",versions);
  }
  if (!$("details").open) $("details").showModal();
}
$("info").onclick = () => details(0);
$("choice").onchange = () => details(Number($("choice").value));
$("close").onclick = () => $("details").close();
$("print").onclick = () => { $("export").open = false; window.print(); };
document.addEventListener("click", ev => {
  if (!$("export").contains(ev.target)) $("export").open = false;
});
document.addEventListener("keydown", ev => { if (ev.key === "Escape") $("export").open = false; });
for (const btn of document.querySelectorAll("[data-download]")) {
  btn.onclick = () => {
    const type = btn.dataset.download;
    const link = element("a");
    link.href = URL.createObjectURL(new Blob([data[type]], {type:"text/plain;charset=utf-8"}));
    link.download = "retrieval-lab." + (type === "markdown" ? "md" : type);
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href),1000);
    $("export").open = false;
  };
}

function rank(result) {
  const position = result.hits.findIndex(hit => result.question.relevance[hit.document_id] > 0);
  return position === -1 ? Infinity : position + 1;
}
function rankedResults(query) {
  const panel = element("div");
  const expected = Object.entries(query.relevance).filter(([,v]) => v > 0).map(([doc,v]) => doc+" ("+v+")");
  panel.append(element("p","Relevant documents (grade) · "+expected.join(", ")));
  const grid = element("div",null,"rankings");
  for (const entry of entries) {
    const result = entry.queries.get(query.id);
    if (!result) continue;
    const list = element("article",null,"ranking");
    const title = element("h3");
    title.append(colorDot(entry), entry.label, element("small",format(result.latency_ms)+" ms · Recall "+format(result.metrics.recall, 3)));
    list.append(title);
    if (!result.hits.length) list.append(element("div","No matches"));
    result.hits.forEach((hit,i) => {
      const grade = query.relevance[hit.document_id] || 0;
      const line = element("div",(i+1)+". "+hit.document_id,grade>0 ? "positive" : "");
      let hint = "Chunk "+hit.chunk_index+" · Score "+format(hit.score,4);
      if (grade > 0) hint += " · Grade "+grade;
      line.append(element("small",hint));
      if (hit.hybrid_rank) line.append(element("small","BM25 / Vector / RRF  ·  "+
        [hit.bm25_rank ?? "—",hit.vector_rank ?? "—",hit.hybrid_rank].join(" / ")));
      list.append(line);
    });
    grid.append(list);
  }
  panel.append(grid);
  return panel;
}
const queries = first.queries.map(({question}) => ({
  question,
  search: [question.id,question.query,...(question.tags || [])].join(" ").toLowerCase(),
  ranks:entries.map(e => e.queries.has(question.id) ? rank(e.queries.get(question.id)) : Infinity)
}));
const pageSize = 10;
let page = 0;
const single = entries.length === 1;
$("target").value = data.check
  ? entries.findIndex(e => e.name === "Candidate" && e.r.strategy === first.strategy)
  : entries.length-1;
if (single) {
  document.querySelectorAll("#pair label").forEach(el => el.hidden = true);
  for (const key of ["better","worse","same"]) $("filter").querySelector('[value="'+key+'"]').remove();
}
function renderQueries() {
  if (!comparable) return;
  const base = Number($("base").value), target = Number($("target").value);
  const search = $("search").value.trim().toLowerCase(), filter = $("filter").value;
  const filtered = queries.filter(q => {
    if (!q.search.includes(search)) return false;
    const a = q.ranks[base], b = q.ranks[target];
    if (filter === "miss") return q.ranks.every(n => n === Infinity);
    if (filter === "better") return b < a;
    if (filter === "worse") return b > a;
    if (filter === "same") return a === b;
    return true;
  });
  const start = pageSize * page;
  const table = $("queries"), body = table.tBodies[0];
  table.tHead.replaceChildren();
  body.replaceChildren();
  const header = single ? ["First rank","Outcome"] : [entries[base].label,entries[target].label,"Change"];
  row(table.tHead, ["ID","Query",...header], "th");
  for (const {question, ranks} of filtered.slice(start,start+pageSize)) {
    const a = ranks[base], b = ranks[target];
    const rankCell = n => Number.isFinite(n) ? "#"+n : "Miss";
    const arrow = element("span","›","arrow");
    const id = element("span");
    id.append(arrow,question.id);
    const text = element("button",question.query);
    text.setAttribute("aria-expanded","false");
    let change;
    if (single) change = Number.isFinite(a) ? element("span","Hit","positive") : element("span","Miss","dim");
    else if (b < a) change = element("span",a===Infinity ? "Found" : "↑ "+(a-b),"positive");
    else if (b > a) change = element("span",b===Infinity ? "Lost" : "↓ "+(b-a),"negative");
    else change = element("span","—","dim");
    const cols = single ? [rankCell(a),change] : [rankCell(a),rankCell(b),change];
    const tr = row(body,[id,text,...cols],"td","q");
    tr.onclick = () => {
      const opened = tr.classList.toggle("open");
      text.setAttribute("aria-expanded",String(opened));
      if (!opened) { tr.nextElementSibling.remove(); return; }
      const extra = element("tr",null,"expanded");
      const cell = element("td");
      cell.colSpan = header.length + 2;
      cell.append(rankedResults(question));
      extra.append(cell);
      tr.after(extra);
    };
  }
  if (!filtered.length) {
    const tr = row(body,["No queries match these filters."]);
    tr.cells[0].colSpan = header.length + 2;
  }
  $("count").textContent = count(filtered.length);
  $("range").textContent = filtered.length ? (start+1)+"–"+Math.min(start+pageSize,filtered.length)+" of "+count(filtered.length) : "0 queries";
  $("previous").disabled = page === 0;
  $("next").disabled = start + pageSize >= filtered.length;
}
function resetPage() {
  page = 0;
  renderQueries();
}
for (const key of ["filter","base","target"]) $(key).onchange = resetPage;
$("search").oninput = resetPage;
$("previous").onclick = () => { page--; renderQueries(); };
$("next").onclick = () => { page++; renderQueries(); };
renderQueries();
