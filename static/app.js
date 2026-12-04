import * as THREE from "three";
import { STLLoader } from "three/addons/loaders/STLLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const $ = (s) => document.querySelector(s);
const state = { mode: "cutter", file: null, urls: [], viewer: null };

// ---------------------------------------------------------------- mode tabs
document.querySelectorAll(".mode").forEach((b) =>
  b.addEventListener("click", () => {
    state.mode = b.dataset.mode;
    document.querySelectorAll(".mode").forEach((x) => {
      x.classList.toggle("active", x === b);
      x.setAttribute("aria-selected", x === b);
    });
    document.querySelectorAll(".settings").forEach((s) => (s.hidden = s.dataset.for !== state.mode));
    showPanel(lastPanel[state.mode] || "empty");
  })
);

// ---------------------------------------------------------------- upload
const drop = $("#drop"), fileInput = $("#file");
function setFile(f) {
  if (!f || !f.type.startsWith("image/")) return showError("Please choose an image file.");
  state.file = f;
  const img = $("#thumb");
  img.src = URL.createObjectURL(f);
  img.hidden = false;
  $("#dropHint").hidden = true;
  $("#goCutter").disabled = $("#goStitch").disabled = false;
}
fileInput.addEventListener("change", () => setFile(fileInput.files[0]));
["dragenter", "dragover"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (ev) => setFile(ev.dataTransfer.files[0]));
window.addEventListener("paste", (ev) => {
  const item = [...(ev.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (item) setFile(item.getAsFile());
});

// ---------------------------------------------------------------- controls
const size = $("#size"), width = $("#width");
size.addEventListener("input", () => ($("#sizeOut").textContent = `${size.value} mm`));
width.addEventListener("input", () => {
  $("#widthOut").textContent = width.value;
  $("#widthHint").textContent = `≈ ${(width.value / 14 * 2.54).toFixed(1)} cm wide on 14-count Aida`;
});

fetch("/api/brands").then((r) => r.json()).then((brands) => {
  const box = $("#brands");
  box.innerHTML = brands.map((b) => `
    <label class="check"><input type="checkbox" value="${b.id}" ${b.id === "DMC" ? "checked" : ""}>
    <span><b>${b.id}</b> <span class="muted">· ${b.colors} colours</span></span></label>`).join("");
  box.addEventListener("change", syncPrimary);
  syncPrimary();
}).catch(() => {});

function selectedBrands() {
  return [...document.querySelectorAll("#brands input:checked")].map((i) => i.value);
}
function syncPrimary() {
  const sel = selectedBrands();
  if (!sel.length) { document.querySelector('#brands input[value="DMC"]').checked = true; return syncPrimary(); }
  const p = $("#primary"), prev = p.value;
  p.innerHTML = sel.map((b) => `<option>${b}</option>`).join("");
  p.value = sel.includes(prev) ? prev : sel[0];
  $("#primaryField").hidden = sel.length < 2;
}

// ---------------------------------------------------------------- panels
const lastPanel = {};
function showPanel(name) {
  for (const id of ["empty", "loading", "cutterOut", "stitchOut"]) $("#" + id).hidden = id !== name;
  if (name !== "loading") $("#error").hidden = !(lastError[state.mode]);
  if (name === "cutterOut" && state.viewer) state.viewer.resize();
}
const lastError = {};
function showError(msg) {
  lastError[state.mode] = msg;
  const e = $("#error");
  e.innerHTML = `<strong>That didn't work</strong>${escapeHtml(msg)}`;
  e.hidden = false;
}
function clearError() { lastError[state.mode] = null; $("#error").hidden = true; }
const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function b64Blob(b64, type) {
  const bin = atob(b64), arr = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
  return new Blob([arr], { type });
}
function blobUrl(blob) { const u = URL.createObjectURL(blob); state.urls.push(u); return u; }
const baseName = () => (state.file?.name || "charcraft").replace(/\.[^.]+$/, "").replace(/[^\w-]+/g, "_").slice(0, 40) || "charcraft";

async function post(url, form) {
  const mode = state.mode;
  clearError();
  showPanel("loading");
  const slow = setTimeout(() => ($("#loadingMsg").textContent = "Waking up the free server… this can take up to a minute."), 6000);
  $("#loadingMsg").textContent = "Working on it…";
  try {
    const r = await fetch(url, { method: "POST", body: form });
    let data = null;
    try { data = await r.json(); } catch { /* non-JSON */ }
    if (!r.ok) throw new Error(data?.detail || `Server error (${r.status}). Please try again.`);
    return data;
  } catch (e) {
    showError(e.message === "Failed to fetch" ? "Couldn't reach the server. Check your connection and try again." : e.message);
    lastPanel[mode] = lastPanel[mode] === "loading" ? "empty" : lastPanel[mode];
    showPanel(lastPanel[mode] || "empty");
    return null;
  } finally { clearTimeout(slow); }
}

// ---------------------------------------------------------------- cookie cutter
$("#goCutter").addEventListener("click", async () => {
  if (!state.file) return;
  const f = new FormData();
  f.append("file", state.file);
  f.append("size_mm", size.value);
  f.append("handle", $("#handle").checked);
  const d = await post("/api/cutter", f);
  if (!d) return;
  const name = baseName();
  const cutterBlob = b64Blob(d.cutter_stl, "model/stl"), stampBlob = b64Blob(d.stamp_stl, "model/stl");
  Object.assign($("#dlCutter"), { href: blobUrl(cutterBlob), download: `${name}_cutter.stl` });
  Object.assign($("#dlStamp"), { href: blobUrl(stampBlob), download: `${name}_stamp.stl` });
  $("#svgbox").innerHTML = d.svg;
  const c = d.checks, s = d.stats;
  const ok = d.all_ok;
  $("#cutterFacts").innerHTML = [
    `<span class="chip">${s.shape_mm[0]} × ${s.shape_mm[1]} mm shape</span>`,
    `<span class="chip">cutter ${c.cutter.size_mm.join(" × ")} mm</span>`,
    `<span class="chip">stamp ${c.stamp.size_mm.join(" × ")} mm</span>`,
    `<span class="chip ${ok ? "ok" : "warn"}">${ok ? "✓ watertight, print-ready meshes" : "⚠ mesh check failed"}</span>`,
  ].join("");
  lastPanel.cutter = "cutterOut";
  showPanel("cutterOut");
  if (!state.viewer) state.viewer = makeViewer($("#viewer"));
  await state.viewer.load(await cutterBlob.arrayBuffer(), await stampBlob.arrayBuffer());
});

document.querySelectorAll("#viewSeg button").forEach((b) =>
  b.addEventListener("click", () => {
    document.querySelectorAll("#viewSeg button").forEach((x) => x.classList.toggle("on", x === b));
    state.viewer?.show(b.dataset.view);
  })
);

function makeViewer(el) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  el.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(35, 1, 1, 5000);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  scene.add(new THREE.HemisphereLight(0xfff4e6, 0x6b5a4a, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(80, -120, 200);
  scene.add(sun);
  const group = new THREE.Group();
  scene.add(group);
  const loader = new STLLoader();
  const parts = {};
  let view = "both";

  function resize() {
    const w = el.clientWidth || 600, h = el.clientHeight || 400;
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
    const r = Math.max(sz.x, sz.y, sz.z);
    controls.target.copy(c);
    const k = camera.aspect < 1 ? 1.25 / camera.aspect : 1.0;
    camera.position.set(c.x + r * 0.1 * k, c.y - r * 1.05 * k, c.z + r * 0.95 * k);
    camera.up.set(0, 0, 1);
    controls.update();
  }

  function show(v) {
    view = v;
    if (!parts.cutter) return;
    parts.cutter.visible = v !== "stamp";
    parts.stamp.visible = v !== "cutter";
    const gap = 14;
    const cw = parts.cutter.userData.w, sw = parts.stamp.userData.w;
    parts.cutter.position.x = v === "both" ? -(cw / 2 + gap / 2) : 0;
    parts.stamp.position.x = v === "both" ? sw / 2 + gap / 2 : 0;
    frame();
  }

  async function load(cutterBuf, stampBuf) {
    Object.values(parts).forEach((m) => { group.remove(m); m.geometry.dispose(); });
    const mk = (buf, color) => {
      const g = loader.parse(buf);
      g.computeVertexNormals();
      g.computeBoundingBox();
      const bb = g.boundingBox, c = bb.getCenter(new THREE.Vector3());
      g.translate(-c.x, -c.y, -bb.min.z);
      const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color, roughness: 0.55, metalness: 0.05 }));
      m.userData.w = bb.max.x - bb.min.x;
      group.add(m);
      return m;
    };
    parts.cutter = mk(cutterBuf, 0xd9773a);
    parts.stamp = mk(stampBuf, 0x5b8def);
    show(view);
  }

  (function loop() { requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); })();
  return { load, show, resize };
}

// ---------------------------------------------------------------- cross-stitch
$("#goStitch").addEventListener("click", async () => {
  if (!state.file) return;
  const f = new FormData();
  f.append("file", state.file);
  f.append("width", width.value);
  f.append("detail", $("#detail").value);
  f.append("keep_background", $("#keepBg").checked);
  f.append("brands", selectedBrands().join(","));
  f.append("primary", $("#primary").value || "DMC");
  const d = await post("/api/stitch", f);
  if (!d) return;
  const name = baseName();
  const png = blobUrl(b64Blob(d.preview_png, "image/png"));
  $("#stitchImg").src = png;
  Object.assign($("#dlPng"), { href: png, download: `${name}_pattern_preview.png` });
  Object.assign($("#dlPdf"), { href: blobUrl(b64Blob(d.pdf, "application/pdf")), download: `${name}_pattern.pdf` });
  const s = d.stats;
  $("#stitchFacts").innerHTML = [
    `<span class="chip">${s.width} × ${s.height} stitches</span>`,
    `<span class="chip">${s.colors} colours</span>`,
    `<span class="chip">${s.stitches.toLocaleString()} stitches</span>`,
    `<span class="chip">14ct: ${s.size_cm["14"][0]} × ${s.size_cm["14"][1]} cm</span>`,
    `<span class="chip">18ct: ${s.size_cm["18"][0]} × ${s.size_cm["18"][1]} cm</span>`,
  ].join("");
  $("#legendBody").innerHTML = d.legend.map((l) => {
    const [r, g, b] = [1, 3, 5].map((i) => parseInt(l.hex.slice(i, i + 2), 16));
    const ink = 0.299 * r + 0.587 * g + 0.114 * b > 140 ? "#000" : "#fff";
    return `<tr><td><span class="sym" style="background:${l.hex};color:${ink}">${escapeHtml(l.symbol)}</span></td>
      <td>${escapeHtml(l.brand)} ${escapeHtml(l.code)}</td><td>${escapeHtml(l.name || "—")}</td>
      <td class="num">${l.stitches.toLocaleString()}</td><td class="num">${l.skeins}</td></tr>`;
  }).join("");
  lastPanel.stitch = "stitchOut";
  showPanel("stitchOut");
});
