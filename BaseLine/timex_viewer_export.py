"""
Generate a self-contained HTML "web app" to browse documents and their TIMEXes.

What you get:
- A single HTML file you can open locally (double-click).
- Left panel: document list + search
- Main: document text + TIMEX table (id, text, offsets, value, is_dct)

Input:
- A PKL file containing: dict[doc_name -> Document]
  (typically your *_timex_filled.pkl output from timex_analsys.py)

No external dependencies. No server.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import json
import pickle

# Importing ensures unpickling can resolve classes in this repo.
from Document import Document  # noqa: F401
from entities import Timex  # noqa: F401


# =========================
# USER CONFIG (EDIT THESE)
# =========================

# Point this to your filled PKL
PKL_PATH = Path(__file__).parent / "data" / "TimebankNT" / "timebankNT_start_point_docs_clean_timex_filled.pkl"

# Where to write the HTML viewer
OUT_HTML_PATH = Path(__file__).parent / "timex_viewer.html"

# Optional: limit docs exported (None = all)
MAX_DOCS: Optional[int] = None


def _has_value(v: Optional[str]) -> bool:
    return v is not None and str(v).strip() != ""


def _safe_json_dumps(obj: Any) -> str:
    """
    JSON dump that is safe to embed in a <script> tag.
    We escape '</' to prevent accidentally closing the script tag.
    """
    s = json.dumps(obj, ensure_ascii=False)
    return s.replace("</", "<\\/")


def _timex_to_dict(t) -> Dict[str, Any]:
    offsets = getattr(t, "offsets", None)
    if offsets and isinstance(offsets, tuple) and len(offsets) == 2:
        off: Optional[Tuple[int, int]] = (int(offsets[0]), int(offsets[1]))
    else:
        off = None

    value = getattr(t, "value", None)
    timex_type = getattr(t, "timex_type", None)
    # Back-compat: some older objects may have the temporal type accidentally in `type`
    # (if it wasn't overwritten), so surface it if it looks like a TimeML type.
    legacy_type = getattr(t, "type", None)
    if not timex_type and legacy_type in ("DATE", "TIME", "DURATION", "SET"):
        timex_type = legacy_type
    return {
        "id": getattr(t, "id", None),
        "text": getattr(t, "text", None),
        "offsets": off,
        "timex_type": timex_type,
        "value": value,
        "has_value": _has_value(value),
        "is_dct": bool(getattr(t, "is_dct", False)),
    }


def export_html_viewer(*, pkl_path: Path, out_html_path: Path, max_docs: Optional[int] = None) -> None:
    if not pkl_path.exists():
        raise FileNotFoundError(
            "PKL_PATH does not exist. Please edit PKL_PATH in this file.\n"
            f"Current value: {pkl_path}"
        )

    with open(pkl_path, "rb") as f:
        docs = pickle.load(f)

    if not isinstance(docs, dict):
        raise TypeError(f"Expected PKL to contain dict[name -> Document], got: {type(docs)}")

    # Build export data
    doc_items = []
    for i, (k, doc) in enumerate(sorted(docs.items(), key=lambda kv: str(kv[0]))):
        if max_docs is not None and i >= max_docs:
            break
        name = getattr(doc, "name", None) or str(k)
        text = getattr(doc, "text", None) or ""
        timexs = list(getattr(doc, "timexs", []) or [])
        timex_list = [_timex_to_dict(t) for t in sorted(timexs, key=lambda x: (x.offsets or (10**18, 10**18), x.id or ""))]

        doc_items.append(
            {
                "name": name,
                "text": text,
                "timexes": timex_list,
                "counts": {
                    "timex_total": len(timex_list),
                    "timex_with_value": sum(1 for t in timex_list if t["has_value"]),
                    "timex_missing_value": sum(1 for t in timex_list if not t["has_value"]),
                },
            }
        )

    payload = {
        "source_pkl": str(pkl_path),
        "docs": doc_items,
        "totals": {
            "docs_total": len(doc_items),
            "timex_total": sum(d["counts"]["timex_total"] for d in doc_items),
            "timex_with_value": sum(d["counts"]["timex_with_value"] for d in doc_items),
            "timex_missing_value": sum(d["counts"]["timex_missing_value"] for d in doc_items),
        },
    }

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>TIMEX Viewer</title>
  <style>
    :root {{
      --bg: #0b1020;
      --panel: #121a33;
      --panel2: #0f1630;
      --text: #e6e8f2;
      --muted: #9aa3b2;
      --border: rgba(255,255,255,.08);
      --accent: #7c5cff;
      --good: rgba(46, 204, 113, .16);
      --bad: rgba(231, 76, 60, .16);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, "Apple Color Emoji", "Segoe UI Emoji";
      background: radial-gradient(1200px 800px at 20% -10%, rgba(124,92,255,.30), transparent 50%),
                  radial-gradient(900px 600px at 90% 10%, rgba(46,204,113,.12), transparent 55%),
                  var(--bg);
      color: var(--text);
    }}
    .app {{
      display: grid;
      grid-template-columns: 360px 1fr;
      height: 100vh;
    }}
    .sidebar {{
      border-right: 1px solid var(--border);
      background: linear-gradient(180deg, rgba(255,255,255,.03), transparent 40%), var(--panel2);
      padding: 16px;
      overflow: auto;
    }}
    .main {{
      padding: 16px;
      overflow: auto;
    }}
    .card {{
      background: rgba(255,255,255,.04);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 12px;
    }}
    .title {{
      font-weight: 700;
      letter-spacing: .2px;
      margin: 0 0 8px;
      display: flex;
      align-items: center;
      gap: 10px;
    }}
    .badge {{
      font-size: 12px;
      padding: 2px 8px;
      border-radius: 999px;
      background: rgba(124,92,255,.18);
      border: 1px solid rgba(124,92,255,.35);
      color: var(--text);
    }}
    .muted {{ color: var(--muted); }}
    .row {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }}
    .grow {{ flex: 1; }}
    input[type="text"] {{
      width: 100%;
      background: rgba(255,255,255,.05);
      border: 1px solid var(--border);
      color: var(--text);
      padding: 10px 10px;
      border-radius: 10px;
      outline: none;
    }}
    input[type="checkbox"] {{ transform: translateY(1px); }}
    .doclist {{
      margin-top: 12px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}
    .docbtn {{
      text-align: left;
      background: rgba(255,255,255,.03);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 10px;
      padding: 10px;
      cursor: pointer;
    }}
    .docbtn:hover {{ border-color: rgba(124,92,255,.50); }}
    .docbtn.active {{
      border-color: rgba(124,92,255,.80);
      box-shadow: 0 0 0 3px rgba(124,92,255,.18);
    }}
    .docname {{ font-weight: 650; }}
    .docmeta {{ font-size: 12px; color: var(--muted); margin-top: 4px; }}
    .grid {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 12px;
    }}
    pre {{
      white-space: pre-wrap;
      word-break: break-word;
      margin: 0;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
      font-size: 13px;
      line-height: 1.4;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th, td {{
      border-bottom: 1px solid var(--border);
      padding: 8px 8px;
      vertical-align: top;
    }}
    th {{
      text-align: left;
      font-size: 12px;
      letter-spacing: .3px;
      color: var(--muted);
      position: sticky;
      top: 0;
      background: rgba(18,26,51,.92);
      backdrop-filter: blur(8px);
      z-index: 1;
    }}
    tr.good td {{ background: var(--good); }}
    tr.bad td {{ background: var(--bad); }}
    .pill {{
      display: inline-block;
      font-size: 12px;
      padding: 2px 8px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: rgba(255,255,255,.03);
      color: var(--text);
    }}
    .pill.bad {{
      background: rgba(231,76,60,.12);
      border-color: rgba(231,76,60,.25);
    }}
    .pill.good {{
      background: rgba(46,204,113,.12);
      border-color: rgba(46,204,113,.25);
    }}
    .docText {{
      white-space: pre-wrap;
      word-break: break-word;
      margin: 0;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
      font-size: 13px;
      line-height: 1.4;
    }}
    .timex-span {{
      padding: 1px 2px;
      border-radius: 6px;
      border: 1px solid var(--border);
      cursor: pointer;
    }}
    .timex-span.has-value {{
      background: rgba(46,204,113,.10);
      border-color: rgba(46,204,113,.20);
    }}
    .timex-span.missing-value {{
      background: rgba(231,76,60,.10);
      border-color: rgba(231,76,60,.20);
    }}
    .timex-span.selected {{
      outline: 2px solid rgba(124,92,255,.9);
      box-shadow: 0 0 0 4px rgba(124,92,255,.18);
    }}
    tr.selected td {{
      outline: 2px solid rgba(124,92,255,.55);
      outline-offset: -2px;
    }}
  </style>
</head>
<body>
  <div class="app">
    <aside class="sidebar">
      <div class="card">
        <div class="title">TIMEX Viewer <span class="badge" id="totalsBadge"></span></div>
        <div class="muted" id="sourcePkl" style="font-size:12px; word-break: break-word;"></div>
        <div style="height:10px"></div>
        <input id="docSearch" type="text" placeholder="Search documents..." />
        <div style="height:10px"></div>
        <div class="row">
          <label class="muted" style="font-size:13px;">
            <input id="onlyDocsWithMissing" type="checkbox" />
            Only docs with missing values
          </label>
        </div>
      </div>
      <div class="doclist" id="docList"></div>
    </aside>

    <main class="main">
      <div class="grid">
        <div class="card">
          <div class="title">
            <span id="docTitle">Select a document</span>
            <span class="badge" id="docCounts"></span>
          </div>
          <div class="muted" style="font-size:12px; margin-bottom: 8px;">Text</div>
          <div id="docText" class="docText"></div>
        </div>

        <div class="card">
          <div class="row" style="margin-bottom:10px;">
            <div class="title" style="margin:0;">TIMEXes</div>
            <div class="grow"></div>
            <input id="timexSearch" type="text" placeholder="Search timex text/id/value..." style="max-width: 420px;" />
          </div>
          <div class="row" style="margin-bottom:10px;">
            <label class="muted" style="font-size:13px;">
              <input id="onlyMissingTimex" type="checkbox" />
              Only missing values
            </label>
            <label class="muted" style="font-size:13px;">
              <input id="onlyDct" type="checkbox" />
              Only DCT
            </label>
          </div>
          <div style="overflow:auto; max-height: 52vh;">
            <table>
              <thead>
                <tr>
                  <th style="width: 90px;">tid</th>
                  <th style="width: 90px;">type</th>
                  <th>text</th>
                  <th style="width: 120px;">offsets</th>
                  <th style="width: 200px;">value</th>
                  <th style="width: 90px;">is_dct</th>
                  <th style="width: 120px;">has_value</th>
                </tr>
              </thead>
              <tbody id="timexTableBody"></tbody>
            </table>
          </div>
          <div class="muted" id="timexFooter" style="font-size:12px; margin-top:10px;"></div>
        </div>
      </div>
    </main>
  </div>

  <script>
    const DATA = {_safe_json_dumps(payload)};

    const el = (id) => document.getElementById(id);
    const docListEl = el("docList");
    const docSearchEl = el("docSearch");
    const onlyDocsWithMissingEl = el("onlyDocsWithMissing");
    const docTitleEl = el("docTitle");
    const docCountsEl = el("docCounts");
    const docTextEl = el("docText");
    const timexSearchEl = el("timexSearch");
    const onlyMissingTimexEl = el("onlyMissingTimex");
    const onlyDctEl = el("onlyDct");
    const timexBodyEl = el("timexTableBody");
    const timexFooterEl = el("timexFooter");
    const sourcePklEl = el("sourcePkl");
    const totalsBadgeEl = el("totalsBadge");

    let activeDocName = null;
    let activeTimexKey = null;

    function totalsLabel() {{
      const t = DATA.totals;
      return `${{t.docs_total}} docs • ${{t.timex_total}} timex • ${{t.timex_missing_value}} missing`;
    }}

    function docButtonLabel(doc) {{
      const c = doc.counts;
      return `${{c.timex_total}} timex • ${{c.timex_missing_value}} missing`;
    }}

    function renderDocList() {{
      const q = (docSearchEl.value || "").toLowerCase();
      const onlyMissing = !!onlyDocsWithMissingEl.checked;

      docListEl.innerHTML = "";
      const frag = document.createDocumentFragment();

      const docs = DATA.docs.filter(d => {{
        if (onlyMissing && d.counts.timex_missing_value === 0) return false;
        if (!q) return true;
        return (d.name || "").toLowerCase().includes(q);
      }});

      for (const doc of docs) {{
        const btn = document.createElement("button");
        btn.className = "docbtn" + (doc.name === activeDocName ? " active" : "");
        btn.onclick = () => selectDoc(doc.name);

        const title = document.createElement("div");
        title.className = "docname";
        title.textContent = doc.name;

        const meta = document.createElement("div");
        meta.className = "docmeta";
        meta.textContent = docButtonLabel(doc);

        btn.appendChild(title);
        btn.appendChild(meta);
        frag.appendChild(btn);
      }}

      docListEl.appendChild(frag);
    }}

    function matchTimex(t, q) {{
      if (!q) return true;
      const s = q.toLowerCase();
      const fields = [
        t.id ?? "",
        t.text ?? "",
        t.value ?? "",
        t.offsets ? `${{t.offsets[0]}} ${{t.offsets[1]}}` : ""
      ].join(" ").toLowerCase();
      return fields.includes(s);
    }}

    function timexKey(t, idx) {{
      const id = t.id ?? "";
      const off = t.offsets ? `${{t.offsets[0]}}-${{t.offsets[1]}}` : "na";
      return `${{id}}::${{off}}::${{idx}}`;
    }}

    function clearSelectedTimex() {{
      activeTimexKey = null;
      document.querySelectorAll(".timex-span.selected").forEach(n => n.classList.remove("selected"));
      document.querySelectorAll("#timexTableBody tr.selected").forEach(n => n.classList.remove("selected"));
    }}

    function selectTimexByKey(key) {{
      activeTimexKey = key;
      document.querySelectorAll(".timex-span.selected").forEach(n => n.classList.remove("selected"));
      document.querySelectorAll("#timexTableBody tr.selected").forEach(n => n.classList.remove("selected"));

      const span = document.querySelector(`.timex-span[data-key="${{CSS.escape(key)}}"]`);
      if (span) {{
        span.classList.add("selected");
        span.scrollIntoView({{ behavior: "smooth", block: "center", inline: "nearest" }});
      }}
      const row = document.querySelector(`#timexTableBody tr[data-key="${{CSS.escape(key)}}"]`);
      if (row) {{
        row.classList.add("selected");
        row.scrollIntoView({{ behavior: "smooth", block: "nearest", inline: "nearest" }});
      }}
    }}

    function renderDocTextWithTimex(doc) {{
      // Build DOM nodes (not innerHTML) to safely preserve text and wrap TIMEX spans by offsets.
      docTextEl.innerHTML = "";
      activeTimexKey = null;

      const text = doc.text || "";
      const timexes = doc.timexes || [];

      // Collect usable spans: valid offsets and within bounds.
      const spans = [];
      for (let i = 0; i < timexes.length; i++) {{
        const t = timexes[i];
        if (!t.offsets || t.offsets.length !== 2) continue;
        const start = Number(t.offsets[0]);
        const end = Number(t.offsets[1]);
        if (!Number.isFinite(start) || !Number.isFinite(end)) continue;
        if (start < 0 || end < 0 || end <= start) continue;
        if (start > text.length || end > text.length) continue;
        spans.push({{ start, end, t, idx: i, key: timexKey(t, i) }});
      }}

      spans.sort((a, b) => a.start - b.start || a.end - b.end);

      let cursor = 0;
      let lastEnd = 0;

      for (const s of spans) {{
        // Skip overlaps (rare, but avoids corrupt rendering).
        if (s.start < lastEnd) continue;

        if (cursor < s.start) {{
          docTextEl.appendChild(document.createTextNode(text.slice(cursor, s.start)));
        }}

        const span = document.createElement("span");
        span.className = "timex-span " + (s.t.has_value ? "has-value" : "missing-value");
        span.dataset.key = s.key;
        span.dataset.tid = s.t.id ?? "";
        span.title = `tid=${{s.t.id ?? ""}}  offsets=${{s.start}}-${{s.end}}  value=${{s.t.value ?? ""}}`;
        span.textContent = text.slice(s.start, s.end);
        span.addEventListener("click", (e) => {{
          e.stopPropagation();
          selectTimexByKey(s.key);
        }});

        docTextEl.appendChild(span);
        cursor = s.end;
        lastEnd = s.end;
      }}

      if (cursor < text.length) {{
        docTextEl.appendChild(document.createTextNode(text.slice(cursor)));
      }}

      // Clicking empty area clears selection
      docTextEl.addEventListener("click", () => clearSelectedTimex(), {{ once: true }});
    }}

    function renderTimexTable(doc) {{
      const q = (timexSearchEl.value || "").trim();
      const onlyMissing = !!onlyMissingTimexEl.checked;
      const onlyDct = !!onlyDctEl.checked;

      timexBodyEl.innerHTML = "";
      const frag = document.createDocumentFragment();

      let shown = 0;
      let missingShown = 0;

      const all = (doc.timexes || []);
      for (let i = 0; i < all.length; i++) {{
        const t = all[i];
        if (onlyMissing && t.has_value) continue;
        if (onlyDct && !t.is_dct) continue;
        if (!matchTimex(t, q)) continue;

        const tr = document.createElement("tr");
        tr.className = t.has_value ? "good" : "bad";
        const key = timexKey(t, i);
        tr.dataset.key = key;
        if (activeTimexKey && activeTimexKey === key) tr.classList.add("selected");
        tr.style.cursor = "pointer";
        tr.addEventListener("click", () => selectTimexByKey(key));

        const tdId = document.createElement("td");
        tdId.textContent = t.id ?? "";

        const tdType = document.createElement("td");
        tdType.textContent = t.timex_type ?? "";

        const tdText = document.createElement("td");
        tdText.textContent = t.text ?? "";

        const tdOff = document.createElement("td");
        tdOff.textContent = t.offsets ? `${{t.offsets[0]}}-${{t.offsets[1]}}` : "";

        const tdVal = document.createElement("td");
        tdVal.textContent = t.value ?? "";

        const tdDct = document.createElement("td");
        tdDct.innerHTML = t.is_dct ? '<span class="pill">true</span>' : '<span class="pill">false</span>';

        const tdHas = document.createElement("td");
        tdHas.innerHTML = t.has_value ? '<span class="pill good">true</span>' : '<span class="pill bad">false</span>';

        tr.appendChild(tdId);
        tr.appendChild(tdType);
        tr.appendChild(tdText);
        tr.appendChild(tdOff);
        tr.appendChild(tdVal);
        tr.appendChild(tdDct);
        tr.appendChild(tdHas);

        frag.appendChild(tr);
        shown += 1;
        if (!t.has_value) missingShown += 1;
      }}

      timexBodyEl.appendChild(frag);
      timexFooterEl.textContent = `Showing ${{shown}} timexes • missing values shown: ${{missingShown}}`;
    }}

    function selectDoc(name) {{
      const doc = DATA.docs.find(d => d.name === name);
      if (!doc) return;
      activeDocName = name;
      activeTimexKey = null;

      docTitleEl.textContent = doc.name;
      docCountsEl.textContent = `${{doc.counts.timex_total}} timex • ${{doc.counts.timex_missing_value}} missing`;
      renderDocTextWithTimex(doc);

      renderTimexTable(doc);
      renderDocList();
    }}

    function wireEvents() {{
      docSearchEl.addEventListener("input", renderDocList);
      onlyDocsWithMissingEl.addEventListener("change", renderDocList);

      timexSearchEl.addEventListener("input", () => {{
        if (!activeDocName) return;
        selectDoc(activeDocName);
      }});
      onlyMissingTimexEl.addEventListener("change", () => {{
        if (!activeDocName) return;
        selectDoc(activeDocName);
      }});
      onlyDctEl.addEventListener("change", () => {{
        if (!activeDocName) return;
        selectDoc(activeDocName);
      }});
    }}

    // init
    totalsBadgeEl.textContent = totalsLabel();
    sourcePklEl.textContent = `Source: ${{DATA.source_pkl}}`;
    wireEvents();
    renderDocList();
    if (DATA.docs.length) selectDoc(DATA.docs[0].name);
  </script>
</body>
</html>
"""

    out_html_path.parent.mkdir(parents=True, exist_ok=True)
    out_html_path.write_text(html, encoding="utf-8")

    print("HTML viewer written:")
    print(f"- {out_html_path}")
    print("")
    print("Open it in your browser (double-click).")


def main() -> None:
    export_html_viewer(pkl_path=PKL_PATH, out_html_path=OUT_HTML_PATH, max_docs=MAX_DOCS)


if __name__ == "__main__":
    main()


