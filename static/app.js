import * as THREE from "three";
import { STLLoader } from "three/addons/loaders/STLLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const MAX_BYTES = 15 * 1024 * 1024;
const IMG_EXT = /\.(png|jpe?g|webp|gif|bmp|tiff?|avif)$/i;

const state = {
  mode: "cutter", file: null, viewer: null, stitch: null,
  panel: { cutter: "empty", stitch: "empty" }, error: { cutter: null, stitch: null },
  catalog: null, owned: loadOwned(),
};

// ------------------------------------------------------------------ pixel sprites
const COOKIE = ["..kkkk..", ".kooook.", "koocoook", "koooocok", "kocooook", "kooocook", ".kooook.", "..kkkk.."];
const SPRITE_COLORS = { k: "#24160c", o: "#e09a5c", c: "#5b3417" };
function spriteSvg(rows, px) {
  let r = "";
  rows.forEach((row, y) => [...row].forEach((ch, x) => {
    if (ch !== ".") r += `<rect x="${x}" y="${y}" width="1" height="1" fill="${SPRITE_COLORS[ch]}"/>`;
  }));
  return `<svg width="${rows[0].length * px}" height="${rows.length * px}" viewBox="0 0 ${rows[0].length} ${rows.length}" shape-rendering="crispEdges">${r}</svg>`;
}
$$(".sprite[data-sprite]").forEach((el) => (el.innerHTML = spriteSvg(COOKIE, +el.dataset.px || 4)));

// ------------------------------------------------------------------ colour maths (sRGB -> CIELAB, D65)
function hexRgb(h) { return [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)); }
function hexLab(h) {
  const [r, g, b] = hexRgb(h).map((v) => { v /= 255; return v > 0.04045 ? ((v + 0.055) / 1.055) ** 2.4 : v / 12.92; });
  const X = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047, Y = 0.2126 * r + 0.7152 * g + 0.0722 * b,
    Z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883;
  const f = (t) => (t > 216 / 24389 ? Math.cbrt(t) : (24389 / 27 * t + 16) / 116);
  return [116 * f(Y) - 16, 500 * (f(X) - f(Y)), 200 * (f(Y) - f(Z))];
}
const deltaE = (a, b) => { const p = hexLab(a), q = hexLab(b); return Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]); };
const inkFor = (h) => { const [r, g, b] = hexRgb(h); return 0.299 * r + 0.587 * g + 0.114 * b > 140 ? "#24160c" : "#fff"; };
const closeness = (d) => (d < 4 ? "same colour" : d < 9 ? "very close" : d < 16 ? "close" : d < 28 ? "a different shade" : "quite different");

// ------------------------------------------------------------------ mode tabs
const SUB = { cutter: "One character, clear outlines, plain background.", stitch: "Any picture works. Characters look best." };
$$(".seg[role=tablist] button").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
function setMode(mode) {
  state.mode = mode;
  $$(".seg[role=tablist] button").forEach((x) => { x.classList.toggle("on", x.dataset.mode === mode); x.setAttribute("aria-selected", x.dataset.mode === mode); });
  $$(".settings").forEach((s) => (s.hidden = s.dataset.for !== mode));
  $("#modeSub").textContent = SUB[mode];
  renderPanel();
  renderError();
}

// ------------------------------------------------------------------ upload: click, drop anywhere, paste
const fileInput = $("#file"), drop = $("#drop");
fileInput.addEventListener("change", () => { if (fileInput.files[0]) setFile(fileInput.files[0]); fileInput.value = ""; });
$("#changeFile").addEventListener("click", () => fileInput.click());

let dragDepth = 0;
const draggingFiles = (e) => [...(e.dataTransfer?.types || [])].some((t) => t === "Files" || t === "text/uri-list");
window.addEventListener("dragenter", (e) => { if (!draggingFiles(e)) return; e.preventDefault(); dragDepth++; document.body.classList.add("dragging"); setDropText(true); });
window.addEventListener("dragover", (e) => { if (draggingFiles(e)) { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; } });
window.addEventListener("dragleave", () => { if (--dragDepth <= 0) endDrag(); });
window.addEventListener("drop", async (e) => {
  if (!draggingFiles(e)) return;
  e.preventDefault();
  endDrag();
  try {
    const f = await fileFromTransfer(e.dataTransfer);
    if (f) setFile(f);
  } catch (err) { setError(err.message); }
});
function endDrag() { dragDepth = 0; document.body.classList.remove("dragging"); setDropText(false); }
function setDropText(over) {
  $("#dropBig").textContent = over ? "Let go to upload" : "Drop your picture here";
}
async function fileFromTransfer(dt) {
  const files = [...(dt.files || [])];
  if (files.length) return files.find(isImage) || files[0];
  // dragged straight from another web page: try to fetch the image itself
  let url = dt.getData("text/uri-list")?.split("\n").find((l) => l && !l.startsWith("#"));
  const html = dt.getData("text/html");
  const m = html && html.match(/<img[^>]+src=["']([^"']+)["']/i);
  if (m) url = m[1];
  if (!url) return null;
  try {
    const r = await fetch(url);
    const blob = await r.blob();
    if (!blob.type.startsWith("image/")) throw new Error();
    const name = decodeURIComponent(url.split(/[?#]/)[0].split("/").pop() || "image") || "image";
    return new File([blob], IMG_EXT.test(name) ? name : name + "." + blob.type.split("/")[1], { type: blob.type });
  } catch {
    throw new Error("We couldn't grab that picture from the other page. Save it to your computer first, then drop the file here.");
  }
}
window.addEventListener("paste", (e) => {
  if (e.target.closest?.("input, textarea")) return;
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (item) setFile(new File([item.getAsFile()], "pasted-image.png", { type: item.type }));
});
const isImage = (f) => f && ((f.type || "").startsWith("image/") || IMG_EXT.test(f.name || ""));
const fmtBytes = (n) => (n > 1048576 ? (n / 1048576).toFixed(1) + " MB" : Math.max(1, Math.round(n / 1024)) + " KB");

function setFile(f) {
  if (!isImage(f)) return setError("That doesn't look like a picture. Please use a PNG, JPG or WEBP file.");
  if (f.size > MAX_BYTES) return setError(`That file is ${fmtBytes(f.size)}. Please keep pictures under 15 MB.`);
  state.file = f;
  state.error.cutter = state.error.stitch = null;
  renderError();
  const img = $("#thumb"), url = URL.createObjectURL(f);
  $("#fname").textContent = f.name || "image";
  $("#fmeta").textContent = fmtBytes(f.size);
  img.hidden = false; $("#thumbFallback").hidden = true;
  img.onload = () => { $("#fmeta").textContent = `${img.naturalWidth} × ${img.naturalHeight} · ${fmtBytes(f.size)}`; updateWidthHint(); };
  img.onerror = () => { img.hidden = true; $("#thumbFallback").hidden = false; $("#fmeta").textContent = `${fmtBytes(f.size)} · no preview in this browser, but it will still work`; };
  img.src = url;
  drop.hidden = true;
  $("#fileCard").hidden = false;
  $$(".go").forEach((b) => (b.disabled = false));
  // results belong to the previous picture
  state.panel.cutter = state.panel.cutter === "loading" ? "loading" : "empty";
  state.panel.stitch = state.panel.stitch === "loading" ? "loading" : "empty";
  renderPanel();
}

// ------------------------------------------------------------------ settings
function sliderFill(el) { el.style.setProperty("--p", ((el.value - el.min) / (el.max - el.min)) * 100 + "%"); }
const size = $("#size"), width = $("#width"), colors = $("#colors");
[size, width, colors].forEach((el) => { sliderFill(el); el.addEventListener("input", () => sliderFill(el)); });
size.addEventListener("input", () => ($("#sizeOut").textContent = `${size.value} mm`));
colors.addEventListener("input", () => ($("#colorsOut").textContent = colors.value));
width.addEventListener("input", () => { $("#widthOut").textContent = `${width.value} stitches`; updateWidthHint(); });
function updateWidthHint() {
  const img = $("#thumb");
  const w = +width.value, cm = (n) => (n / 14 * 2.54).toFixed(0);
  const h = img.naturalWidth ? Math.round(w * img.naturalHeight / img.naturalWidth) : 0;
  $("#widthHint").textContent = h ? `About ${cm(w)} × ${cm(h)} cm on 14-count Aida.` : `About ${cm(w)} cm wide on 14-count Aida.`;
}
updateWidthHint();

// ------------------------------------------------------------------ panels & errors
function renderPanel() {
  const p = state.panel[state.mode];
  for (const id of ["empty", "loading", "cutterOut", "stitchOut"]) $("#" + id).hidden = true;
  if (p === "empty") {
    $("#empty").hidden = false;
    $("#emptyMsg").textContent = state.error[state.mode]
      ? "That picture didn't work. The reason is on the left. Try another one, or change the settings."
      : state.file
      ? (state.mode === "cutter" ? "Ready! Hit “Bake my cutter” to make it." : "Ready! Hit “Make my pattern” to make it.")
      : (state.mode === "cutter" ? "Add a picture on the left. Your cookie cutter will show up here in 3D." : "Add a picture on the left. Your cross-stitch pattern will show up here.");
  } else {
    $("#" + p).hidden = false;
  }
  if (p === "loading") $("#loadingMsg").textContent = state.mode === "cutter" ? "Baking your cutter…" : "Stitching your pattern…";
  if (p === "cutterOut") state.viewer?.resize();
}
function setError(msg, mode = state.mode) { state.error[mode] = msg; renderError(); if (mode === state.mode && state.panel[mode] === "empty") renderPanel(); }
function renderError() {
  const msg = state.error[state.mode], e = $("#error");
  e.hidden = !msg;
  if (msg) e.innerHTML = `<b>That didn't work</b>${esc(msg)}`;
}

async function post(url, body, mode) {
  state.error[mode] = null;
  renderError();
  const prev = state.panel[mode];
  state.panel[mode] = "loading";
  if (state.mode === mode) renderPanel();
  $("#loadingSlow").hidden = true;
  const slow = setTimeout(() => ($("#loadingSlow").hidden = false), 7000);
  try {
    const r = await fetch(url, { method: "POST", body });
    let data = null;
    try { data = await r.json(); } catch { /* not JSON */ }
    if (!r.ok) throw new Error(data?.detail || `Something went wrong on the server (${r.status}). Please try again.`);
    return data;
  } catch (e) {
    setError(e.message === "Failed to fetch" ? "Couldn't reach the server. Check your connection and try again." : e.message, mode);
    state.panel[mode] = prev === "loading" ? "empty" : prev;
    if (state.mode === mode) renderPanel();
    return null;
  } finally { clearTimeout(slow); }
}

function b64Bytes(b64) { const bin = atob(b64), a = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) a[i] = bin.charCodeAt(i); return a; }
function bytesB64(a) { let s = ""; for (let i = 0; i < a.length; i += 0x8000) s += String.fromCharCode(...a.subarray(i, i + 0x8000)); return btoa(s); }
function download(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 60000);
}
const baseName = () => (state.file?.name || "charcraft").replace(/\.[^.]+$/, "").replace(/[^\w-]+/g, "_").slice(0, 40) || "charcraft";

// ------------------------------------------------------------------ cookie cutter
$("#goCutter").addEventListener("click", async () => {
  if (!state.file) return;
  const f = new FormData();
  f.append("file", state.file);
  f.append("size_mm", size.value);
  f.append("handle", $("#handle").checked);
  const d = await post("/api/cutter", f, "cutter");
  if (!d) return;
  const name = baseName();
  const cutterBlob = new Blob([b64Bytes(d.cutter_stl)], { type: "model/stl" });
  const stampBlob = new Blob([b64Bytes(d.stamp_stl)], { type: "model/stl" });
  for (const [id, blob, fn] of [["#dlCutter", cutterBlob, `${name}_cutter.stl`], ["#dlStamp", stampBlob, `${name}_stamp.stl`]]) {
    const a = $(id); if (a.href) URL.revokeObjectURL(a.href);
    a.href = URL.createObjectURL(blob); a.download = fn;
  }
  $("#svgbox").innerHTML = d.svg;
  const c = d.checks, mm = (v) => v.map((x) => Math.round(x)).join(" × ");
  $("#cutterFacts").innerHTML = `Cutter <b>${mm(c.cutter.size_mm)} mm</b> · Stamp <b>${mm(c.stamp.size_mm)} mm</b>`;
  const chip = $("#cutterChip");
  chip.textContent = d.all_ok ? "✓ Ready to print" : "⚠ Mesh check failed";
  chip.classList.toggle("warn", !d.all_ok);
  state.panel.cutter = "cutterOut";
  if (state.mode === "cutter") renderPanel();
  if (!state.viewer) state.viewer = makeViewer($("#viewer"));
  state.viewer.load(await cutterBlob.arrayBuffer(), await stampBlob.arrayBuffer());
});

$$("#viewSeg button").forEach((b) => b.addEventListener("click", () => {
  $$("#viewSeg button").forEach((x) => x.classList.toggle("on", x === b));
  state.viewer?.show(b.dataset.view);
}));
$("#resetView").addEventListener("click", () => state.viewer?.frame());

function makeViewer(el) {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setClearColor(0xfdf0de);
  el.prepend(renderer.domElement);
  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xffffff, 0xb08060, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(60, -80, 140);
  scene.add(sun);
  const camera = new THREE.PerspectiveCamera(35, 1, 1, 5000);
  camera.up.set(0, 0, 1);                       // Z is up in the STL files: must be set BEFORE the controls
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.12;
  controls.screenSpacePanning = true;
  const loader = new STLLoader();
  const parts = {};
  let view = "both";

  function resize() {
    const w = el.clientWidth, h = el.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(el);
  resize();

  function frame() {
    const box = new THREE.Box3();
    Object.values(parts).forEach((m) => m.visible && box.expandByObject(m));
    if (box.isEmpty()) return;
    const c = box.getCenter(new THREE.Vector3()), sz = box.getSize(new THREE.Vector3());
    const r = Math.max(sz.x, sz.y * 1.2, sz.z);
    const k = camera.aspect < 1.3 ? 1.3 / camera.aspect : 1;
    controls.target.copy(c);
    camera.position.set(c.x, c.y - r * 1.05 * k, c.z + r * 0.9 * k);
    controls.update();
  }

  function show(v) {
    view = v;
    if (!parts.cutter) return;
    parts.cutter.visible = v !== "stamp";
    parts.stamp.visible = v !== "cutter";
    const gap = 16, cw = parts.cutter.userData.w, sw = parts.stamp.userData.w;
    parts.cutter.position.x = v === "both" ? -(cw / 2 + gap / 2) : 0;
    parts.stamp.position.x = v === "both" ? sw / 2 + gap / 2 : 0;
    frame();
  }

  function load(cutterBuf, stampBuf) {
    Object.values(parts).forEach((m) => { scene.remove(m); m.geometry.dispose(); m.material.dispose(); });
    const mk = (buf, color) => {
      const g = loader.parse(buf);
      g.computeVertexNormals();
      g.computeBoundingBox();
      const bb = g.boundingBox, c = bb.getCenter(new THREE.Vector3());
      g.translate(-c.x, -c.y, -bb.min.z);
      const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color, roughness: 0.6 }));
      m.userData.w = bb.max.x - bb.min.x;
      scene.add(m);
      return m;
    };
    parts.cutter = mk(cutterBuf, 0xe9964f);
    parts.stamp = mk(stampBuf, 0xff9fb8);
    resize();
    show(view);
  }

  (function loop() { requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); })();
  return { load, show, resize, frame };
}

// ------------------------------------------------------------------ cross-stitch
$("#goStitch").addEventListener("click", async () => {
  if (!state.file) return;
  const brand = $("#brand").value;
  const f = new FormData();
  f.append("file", state.file);
  f.append("width", width.value);
  f.append("colors", colors.value);
  f.append("keep_background", $("#keepBg").checked);
  f.append("brands", brand);
  f.append("primary", brand);
  f.append("owned", JSON.stringify(state.owned));
  const d = await post("/api/stitch", f, "stitch");
  if (!d) return;
  state.stitch = {
    W: d.stats.width, H: d.stats.height, grid: b64Bytes(d.grid),
    legend: d.legend.map(({ symbol, brand, code, name, hex }) => ({ symbol, brand, code, name, hex })),
    pdf: d.pdf, dirty: false, name: baseName(),
  };
  state.panel.stitch = "stitchOut";
  if (state.mode === "stitch") renderPanel();
  renderStitch();
});

const tkey = (t) => `${t.brand}|${String(t.code).toUpperCase()}`;
const ownedSet = () => new Set(state.owned.map(tkey));

function stitchCounts(s) {
  const n = new Array(s.legend.length).fill(0);
  for (const v of s.grid) if (v !== 255) n[v]++;
  return n;
}

function drawPattern(s, canvas, px = 1) {
  // on screen: 1 px per stitch, scaled up crisply by CSS; for the PNG download: big cells + stitch grid
  const { W, H } = s;
  canvas.width = W * px; canvas.height = H * px;
  const ctx = canvas.getContext("2d"), img = ctx.createImageData(W * px, H * px), d = img.data;
  const cols = s.legend.map((l) => hexRgb(l.hex)), fabric = [246, 242, 232];
  for (let y = 0; y < H * px; y++) {
    const gy = (y / px) | 0, edgeY = px >= 6 && y % px === 0;
    for (let x = 0; x < W * px; x++) {
      const v = s.grid[gy * W + ((x / px) | 0)], c = v === 255 ? fabric : cols[v];
      const k = edgeY || (px >= 6 && x % px === 0) ? 0.86 : 1, o = (y * W * px + x) * 4;
      d[o] = c[0] * k; d[o + 1] = c[1] * k; d[o + 2] = c[2] * k; d[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return canvas;
}

function renderStitch() {
  const s = state.stitch;
  if (!s) return;
  drawPattern(s, $("#patCanvas"));
  const counts = stitchCounts(s), owned = ownedSet(), hasOwned = state.owned.length > 0;
  const cm = (n, ct) => (n / ct * 2.54).toFixed(1);
  $("#stitchChip").textContent = `${s.legend.length} colours · ${s.W} × ${s.H} stitches`;
  $("#stitchFacts").innerHTML = `14-count: <b>${cm(s.W, 14)} × ${cm(s.H, 14)} cm</b> · 18-count: <b>${cm(s.W, 18)} × ${cm(s.H, 18)} cm</b>`;
  const missing = [];
  $("#legendBody").innerHTML = s.legend.map((l, i) => {
    const isOwned = owned.has(tkey(l)), miss = hasOwned && !isOwned;
    if (miss) missing.push(i);
    const tag = !hasOwned ? "" : miss ? `<span class="tag">You don't have it</span>` : `<span class="tag own">yours</span>`;
    return `<tr class="${miss ? "miss" : ""}">
      <td><span class="sw" style="background:${l.hex};color:${inkFor(l.hex)}">${esc(l.symbol)}</span></td>
      <td><b>${esc(l.brand)} ${esc(l.code)}</b>${tag}<div class="tname">${esc(l.name)}</div></td>
      <td class="num">${counts[i].toLocaleString()}</td>
      <td class="num">${Math.max(1, Math.ceil(counts[i] / 1800))}</td>
      <td><button class="btn small" data-swap="${i}" type="button">Swap</button></td></tr>`;
  }).join("");
  $$("[data-swap]").forEach((b) => b.addEventListener("click", () => openSwap(+b.dataset.swap)));

  // missing threads: say what to buy and offer the closest one the user has
  $("#missing").innerHTML = missing.map((i) => {
    const l = s.legend[i];
    let best = null, bd = Infinity;
    for (const t of state.owned) { const d = deltaE(l.hex, t.hex); if (d < bd) { bd = d; best = t; } }
    let tail = "Nothing in your threads is close, so you'd need to buy it.", btn = "";
    if (best && bd < 30) {
      const dl = hexLab(best.hex)[0] - hexLab(l.hex)[0];
      const how = bd < 9 ? "very close" : Math.abs(dl) > 6 ? (dl < 0 ? "a bit darker" : "a bit lighter") : "a different shade";
      tail = `Closest in your threads: <b>${esc(best.brand)} ${esc(best.code)}</b> ${esc(best.name)} (${how}).`;
      btn = `<button class="btn small" type="button" data-use="${i}" data-key="${esc(tkey(best))}">Use ${esc(best.brand)} ${esc(best.code)}</button>`;
    }
    return `<div class="alert warn"><span>⚠ You don't have <b>${esc(l.brand)} ${esc(l.code)}</b> ${esc(l.name)}. ${tail}</span>${btn}</div>`;
  }).join("") + (hasOwned && !missing.length ? `<div class="alert" style="background:var(--mint);color:var(--mint-ink)">✓ You already have every thread for this pattern.</div>` : "");
  $$("[data-use]").forEach((b) => b.addEventListener("click", () => {
    const t = state.owned.find((o) => tkey(o) === b.dataset.key);
    if (t) swapThread(+b.dataset.use, t);
  }));
}

function swapThread(i, t) {
  const s = state.stitch;
  const j = s.legend.findIndex((l, k) => k !== i && tkey(l) === tkey(t));
  if (j >= 0) {                                     // already in the pattern: merge the two colours
    const g = s.grid;
    for (let p = 0; p < g.length; p++) {
      if (g[p] === 255) continue;
      if (g[p] === i) g[p] = j;
      if (g[p] > i) g[p]--;
    }
    s.legend.splice(i, 1);
  } else {
    s.legend[i] = { symbol: s.legend[i].symbol, brand: t.brand, code: t.code, name: t.name || "", hex: t.hex };
  }
  s.dirty = true;
  renderStitch();
}

$("#dlPng").addEventListener("click", () => {
  const s = state.stitch, px = Math.max(4, Math.min(14, Math.floor(1400 / Math.max(s.W, s.H))));
  drawPattern(s, document.createElement("canvas"), px).toBlob((b) => download(b, `${s.name}_pattern_preview.png`), "image/png");
});
$("#dlPdf").addEventListener("click", async () => {
  const s = state.stitch, btn = $("#dlPdf");
  if (s.dirty) {
    btn.disabled = true; btn.textContent = "Making the PDF…";
    try {
      const r = await fetch("/api/stitch/pdf", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ width: s.W, height: s.H, grid: bytesB64(s.grid), legend: s.legend }),
      });
      const d = await r.json().catch(() => null);
      if (!r.ok) throw new Error(d?.detail || `Couldn't make the PDF (${r.status}). Please try again.`);
      s.pdf = d.pdf; s.dirty = false;
    } catch (e) {
      setError(e.message === "Failed to fetch" ? "Couldn't reach the server. Check your connection and try again." : e.message, "stitch");
      return;
    } finally { btn.disabled = false; btn.textContent = "⬇ PDF pattern"; }
  }
  download(new Blob([b64Bytes(s.pdf)], { type: "application/pdf" }), `${s.name}_pattern.pdf`);
});

// ------------------------------------------------------------------ thread catalog + My threads
async function catalog() {
  if (!state.catalog) {
    const r = await fetch("/api/threads");
    const d = await r.json();
    state.catalog = Object.entries(d).flatMap(([brand, ts]) => ts.map((t) => ({ brand, ...t })));
  }
  return state.catalog;
}
catalog().catch(() => {});

function loadOwned() { try { return JSON.parse(localStorage.getItem("charcraft.threads.v1")) || []; } catch { return []; } }
function saveOwned() {
  const natural = (a, b) => a.brand.localeCompare(b.brand) || String(a.code).localeCompare(String(b.code), undefined, { numeric: true });
  state.owned.sort(natural);
  localStorage.setItem("charcraft.threads.v1", JSON.stringify(state.owned));
  renderOwned();
  renderStitch();
}
function addOwned(t) {
  if (state.owned.some((o) => tkey(o) === tkey(t))) return false;
  state.owned.push({ brand: t.brand, code: String(t.code), name: t.name || "", hex: t.hex });
  return true;
}
function renderOwned() {
  const n = state.owned.length;
  $("#ownedCount").textContent = n ? `${n} saved` : "none yet";
  $("#ownedHint").textContent = n
    ? "Your threads are used first. Anything missing is shown with the thread to buy."
    : "Add the threads you own and we'll use them first. Anything missing is shown with the thread to buy.";
  $("#ownedN").textContent = n ? `(${n})` : "";
  $("#ownedList").innerHTML = state.owned.map((t, i) => `
    <span class="own-chip" title="${esc(t.name)}"><span class="sw" style="background:${t.hex}"></span>${esc(t.brand)} ${esc(t.code)}
    <button type="button" data-rm="${i}" aria-label="Remove ${esc(t.brand)} ${esc(t.code)}">×</button></span>`).join("");
  $$("[data-rm]").forEach((b) => b.addEventListener("click", () => { state.owned.splice(+b.dataset.rm, 1); saveOwned(); renderCatResults(); }));
}
renderOwned();

const threadsDlg = $("#threadsDlg"), swapDlg = $("#swapDlg");
for (const dlg of [threadsDlg, swapDlg]) {
  dlg.addEventListener("click", (e) => { if (e.target === dlg || e.target.closest("[data-close]")) dlg.close(); });
}
$("#editThreads").addEventListener("click", async () => {
  threadsDlg.showModal();
  await catalog().catch(() => {});
  renderCatResults();
});

$("#pasteAdd").addEventListener("click", async () => {
  const cat = await catalog(), brand = $("#pasteBrand").value;
  const codes = $("#pasteCodes").value.split(/[\s,;]+/).map((c) => c.trim()).filter(Boolean);
  let added = 0; const unknown = [];
  for (const code of codes) {
    const t = cat.find((x) => x.brand === brand && x.code.toUpperCase() === code.toUpperCase());
    if (!t) unknown.push(code); else if (addOwned(t)) added++;
  }
  saveOwned();
  $("#pasteMsg").textContent = `Added ${added}.` + (unknown.length ? ` Not found in ${brand}: ${unknown.slice(0, 8).join(", ")}${unknown.length > 8 ? "…" : ""}` : "");
  if (!unknown.length) $("#pasteCodes").value = "";
  renderCatResults();
});

$("#catSearch").addEventListener("input", renderCatResults);
function renderCatResults() {
  const q = $("#catSearch").value.trim().toLowerCase(), box = $("#catResults");
  if (!q || !state.catalog) { box.innerHTML = ""; return; }
  const owned = ownedSet();
  const hits = state.catalog.filter((t) => t.code.toLowerCase().startsWith(q) || (t.name || "").toLowerCase().includes(q)).slice(0, 60);
  box.innerHTML = hits.length ? hits.map((t, i) => `
    <button class="pick" type="button" data-cat="${i}"><span class="sw" style="background:${t.hex}"></span>
      <span class="grow"><b>${esc(t.brand)} ${esc(t.code)}</b> ${esc(t.name)}</span>
      <span class="de">${owned.has(tkey(t)) ? "✓ added" : "+ add"}</span></button>`).join("")
    : `<div class="pick-head">Nothing found</div>`;
  $$("[data-cat]", box).forEach((b) => b.addEventListener("click", () => {
    const t = hits[+b.dataset.cat];
    if (!addOwned(t)) state.owned = state.owned.filter((o) => tkey(o) !== tkey(t));
    saveOwned(); renderCatResults();
  }));
}

$("#cAdd").addEventListener("click", () => {
  const brand = $("#cBrand").value.trim(), code = $("#cCode").value.trim();
  if (!brand || !code) { $("#cBrand").focus(); return; }
  addOwned({ brand, code, name: "", hex: $("#cHex").value.toUpperCase() });
  saveOwned();
  $("#cCode").value = "";
});
$("#clearOwned").addEventListener("click", () => {
  if (state.owned.length && confirm(`Remove all ${state.owned.length} threads from your list?`)) { state.owned = []; saveOwned(); renderCatResults(); }
});

// ------------------------------------------------------------------ swap dialog
let swapIndex = -1;
async function openSwap(i) {
  swapIndex = i;
  const l = state.stitch.legend[i];
  $("#swapTitle").textContent = `Swap ${l.brand} ${l.code}`;
  $("#swapSearch").value = "";
  swapDlg.showModal();
  await catalog().catch(() => {});
  renderSwap();
}
$("#swapSearch").addEventListener("input", renderSwap);
function renderSwap() {
  const l = state.stitch.legend[swapIndex], q = $("#swapSearch").value.trim().toLowerCase();
  const match = (t) => !q || String(t.code).toLowerCase().startsWith(q) || (t.name || "").toLowerCase().includes(q) || t.brand.toLowerCase().startsWith(q);
  const near = (list) => list.filter(match).map((t) => ({ t, d: deltaE(l.hex, t.hex) })).sort((a, b) => a.d - b.d);
  const mine = near(state.owned);
  const brand = $("#brand").value;
  const all = near((state.catalog || []).filter((t) => t.brand === brand)).slice(0, q ? 80 : 40);
  const rows = [];
  const item = ({ t, d }) => { rows.push(t); return `<button class="pick" type="button" data-pick="${rows.length - 1}">
      <span class="sw" style="background:${t.hex}"></span><span class="grow"><b>${esc(t.brand)} ${esc(t.code)}</b> ${esc(t.name)}</span>
      <span class="de">${closeness(d)}</span></button>`; };
  $("#swapList").innerHTML =
    (state.owned.length ? `<div class="pick-head">Your threads</div>` + (mine.length ? mine.map(item).join("") : `<div class="pick">No match</div>`) : "") +
    `<div class="pick-head">All ${esc(brand)} colours${q ? "" : " · closest first"}</div>` + all.map(item).join("");
  $$("[data-pick]", $("#swapList")).forEach((b) => b.addEventListener("click", () => {
    swapThread(swapIndex, rows[+b.dataset.pick]);
    swapDlg.close();
  }));
}
