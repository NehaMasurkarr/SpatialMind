import {
  AdditiveBlending, BufferAttribute, BufferGeometry, Color, CylinderGeometry, Group,
  LineBasicMaterial, LineSegments, Mesh, MeshBasicMaterial, OrbitControls, PerspectiveCamera,
  Points, Scene, ShaderMaterial, SphereGeometry, Vector3, WebGLRenderer,
} from "/web/vendor/three.bundle.min.js";

const $ = (id) => document.getElementById(id);
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const NEAR = new Color("#ffb547");
const MIDDLE = new Color("#f0468c");
const FAR = new Color("#6b5bff");
/* The point shader writes screen colors directly, so undo the linear conversion. */
const shaderColor = (color) => color.clone().convertLinearToSRGB();
const STEPS = {
  depth: ["Estimating depth", 20],
  detection: ["Finding objects", 45],
  segmentation: ["Outlining objects", 70],
  reconstruction: ["Building the room", 90],
};
const LABELS = ["chair", "table", "sofa", "bed", "desk", "lamp", "cabinet", "monitor", "plant", "door"];
const CHOSEN = new Set(["chair", "table", "sofa", "bed", "desk"]);
const PREVIEW_DEPTH = 2.4;
const PREVIEW_FOCAL = 0.743; // Typical phone lens: focal length divided by image width.

/* ---------- Stage ---------- */

const renderer = new WebGLRenderer({ canvas: $("stage"), antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new Scene();
const camera = new PerspectiveCamera(50, 1, 0.02, 80);
const controls = new OrbitControls(camera, renderer.domElement);
Object.assign(controls, {
  enableDamping: true, dampingFactor: 0.07, minDistance: 0.4, maxDistance: 14, autoRotateSpeed: 0.5,
});
controls.addEventListener("start", () => { controls.autoRotate = false; });

const pointMaterial = new ShaderMaterial({
  transparent: true,
  uniforms: {
    uBuild: { value: 0 }, uTime: { value: 0 }, uTint: { value: 0 }, uScan: { value: 0 },
    uDim: { value: 0 }, uSize: { value: 0.01 }, uScale: { value: 1 },
    uNear: { value: 1 }, uFar: { value: 5 },
    cNear: { value: shaderColor(NEAR) }, cMiddle: { value: shaderColor(MIDDLE) }, cFar: { value: shaderColor(FAR) },
  },
  vertexShader: `
    attribute vec3 flatPosition; attribute vec3 tone; attribute float stray;
    uniform float uBuild, uTime, uTint, uScan, uDim, uSize, uScale, uNear, uFar;
    uniform vec3 cNear, cMiddle, cFar;
    varying vec3 vColor; varying float vAlpha;
    void main() {
      float depth = clamp((-position.z - uNear) / max(uFar - uNear, .001), 0., 1.);
      float t = clamp(uBuild * 1.7 - depth * .7, 0., 1.);
      t = t * t * (3. - 2. * t);
      vec3 p = mix(flatPosition, position, t);
      float mid = t * (1. - t) * 4.;
      p += mid * .07 * vec3(sin(position.y * 9. + uTime * 2.), cos(position.x * 9. + uTime * 2.), 0.);
      vec4 view = modelViewMatrix * vec4(p, 1.);
      gl_Position = projectionMatrix * view;
      vec3 heat = depth < .5 ? mix(cNear, cMiddle, depth * 2.) : mix(cMiddle, cFar, depth * 2. - 1.);
      float front = fract(uTime * .22) * 1.5 - .25;
      float across = flatPosition.x / max(-flatPosition.z, .01) * .75 + .5;
      float band = uScan * exp(-pow((across - front) * 9., 2.));
      vColor = mix(tone, heat, clamp(max(uTint, mid * .9), 0., 1.)) + band * mix(cMiddle, cNear, .5) * 1.3;
      vAlpha = (1. - stray * t) * (1. - uDim * .74);
      gl_PointSize = clamp(uSize * uScale * (1. + band * .7) / max(-view.z, .05), 1., 26.);
    }`,
  fragmentShader: `
    varying vec3 vColor; varying float vAlpha;
    void main() {
      float edge = length(gl_PointCoord - .5);
      if (edge > .5 || vAlpha < .02) discard;
      gl_FragColor = vec4(vColor, vAlpha);
    }`,
});
const uniforms = pointMaterial.uniforms;
const cloud = new Points(new BufferGeometry(), pointMaterial);
cloud.frustumCulled = false;
const boxes = new Group();
const ruler = new Group();
scene.add(cloud, boxes, ruler);

function resize() {
  renderer.setSize(innerWidth, innerHeight, false);
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  uniforms.uScale.value = renderer.domElement.height / (2 * Math.tan((camera.fov * Math.PI) / 360));
  placeStage();
}
/* Keep the room clear of the text: to the right when wide, above when narrow. */
function placeStage() {
  const state = document.body.dataset.state;
  const wide = innerWidth > 760;
  const x = state === "idle" && wide ? -innerWidth * 0.21 : state === "ready" && wide ? -120 : 0;
  const y = state === "idle" && !wide ? innerHeight * 0.24 : state === "working" ? innerHeight * 0.07 : 48;
  camera.setViewOffset(innerWidth, innerHeight, x, y, innerWidth, innerHeight);
}
addEventListener("resize", resize);

/* ---------- Animation helpers ---------- */

const running = new Map();
function animate(name, seconds, update, done) {
  if (still) { running.delete(name); update(1); done?.(); return; }
  running.set(name, { start: performance.now(), length: seconds * 1000, update, done });
}
const ease = (t) => 1 - (1 - t) ** 4;
function tween(uniform, to, seconds) {
  const from = uniform.value;
  animate(uniform, seconds, (t) => { uniform.value = from + (to - from) * ease(t); });
}
function flyTo(position, target, seconds) {
  const fromPosition = camera.position.clone();
  const fromTarget = controls.target.clone();
  controls.enabled = false;
  animate("camera", seconds, (t) => {
    const k = t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2;
    camera.position.lerpVectors(fromPosition, position, k);
    controls.target.lerpVectors(fromTarget, target, k);
  }, () => { controls.enabled = true; });
}

/* ---------- Point clouds ---------- */

function setCloud({ positions, flat, colors, stray, near, far, size }) {
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new BufferAttribute(positions, 3));
  geometry.setAttribute("flatPosition", new BufferAttribute(flat, 3));
  geometry.setAttribute("tone", new BufferAttribute(colors, 3, true));
  geometry.setAttribute("stray", new BufferAttribute(stray, 1));
  cloud.geometry.dispose();
  cloud.geometry = geometry;
  uniforms.uNear.value = near;
  uniforms.uFar.value = far;
  uniforms.uSize.value = size;
}

/* A small furnished room, shown before the first photo. */
function showSampleRoom() {
  const spots = [];
  const box = (x, y, z, w, h, d, n) => {
    const faces = [w * h, w * h, w * d, w * d, h * d, h * d];
    const total = faces.reduce((a, b) => a + b);
    faces.forEach((area, face) => {
      for (let i = 0; i < (n * area) / total; i += 1) {
        const u = Math.random() - 0.5;
        const v = Math.random() - 0.5;
        const side = face % 2 ? 0.5 : -0.5;
        const [a, b, c] = face < 2 ? [u, v, side] : face < 4 ? [u, side, v] : [side, u, v];
        spots.push(x + a * w, y + b * h, z + c * d);
      }
    });
  };
  const disc = (x, y, z, r, n) => {
    for (let i = 0; i < n; i += 1) {
      const a = Math.random() * Math.PI * 2;
      const q = Math.sqrt(Math.random()) * r;
      spots.push(x + Math.cos(a) * q, y, z + Math.sin(a) * q);
    }
  };
  box(0, -1.2, -3.2, 4.4, 0.01, 3.6, 15000);
  box(0, 0.05, -5, 4.4, 2.5, 0.01, 9000);
  box(-2.2, 0.05, -3.2, 0.01, 2.5, 3.6, 7000);
  box(-0.4, -0.92, -4.4, 2.1, 0.42, 0.85, 7000);
  box(-0.4, -0.5, -4.76, 2.1, 0.55, 0.16, 4500);
  box(-1.52, -0.75, -4.4, 0.18, 0.62, 0.85, 2200);
  box(0.72, -0.75, -4.4, 0.18, 0.62, 0.85, 2200);
  disc(-0.3, -0.75, -3, 0.58, 5200);
  box(-0.3, -0.98, -3, 0.12, 0.42, 0.12, 800);
  box(1.35, -0.72, -2.9, 0.56, 0.06, 0.56, 2200);
  box(1.6, -0.32, -2.9, 0.06, 0.75, 0.56, 2200);
  [[1.12, -3.13], [1.58, -3.13], [1.12, -2.67], [1.58, -2.67]].forEach(([x, z]) => box(x, -0.96, z, 0.04, 0.46, 0.04, 260));
  box(1.55, -0.35, -4.55, 0.04, 1.7, 0.04, 500);
  for (let i = 0; i < 2600; i += 1) {
    const a = Math.random() * Math.PI * 2;
    const h = Math.random();
    const r = 0.27 - h * 0.12;
    spots.push(1.55 + Math.cos(a) * r, 0.42 + h * 0.36, -4.55 + Math.sin(a) * r);
  }
  const positions = new Float32Array(spots);
  const count = positions.length / 3;
  const flat = new Float32Array(positions.length);
  for (let i = 0; i < count; i += 1) {
    const k = 3 / -positions[i * 3 + 2];
    flat.set([positions[i * 3] * k, positions[i * 3 + 1] * k, -3], i * 3);
  }
  setCloud({
    positions, flat, colors: new Uint8Array(positions.length).fill(255), stray: new Float32Array(count),
    near: 2, far: 5.1, size: 0.013,
  });
  uniforms.uTint.value = 1;
  uniforms.uScan.value = 0.8;
  uniforms.uDim.value = 0;
  uniforms.uBuild.value = 0;
  camera.position.set(2.9, 1.6, innerWidth > 760 ? 2.2 : 4);
  controls.target.set(0, -0.45, -3.5);
  controls.autoRotate = !still;
  animate("build", 3, (t) => { uniforms.uBuild.value = t; });
}

/* Lay the chosen photo out as a flat sheet of points, exactly as the lens saw it. */
async function showPhoto(file) {
  const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  const ratio = Math.min(1, Math.sqrt(120000 / (bitmap.width * bitmap.height)));
  const width = Math.max(2, Math.round(bitmap.width * ratio));
  const height = Math.max(2, Math.round(bitmap.height * ratio));
  const canvas = new OffscreenCanvas(width, height);
  const context = canvas.getContext("2d");
  context.drawImage(bitmap, 0, 0, width, height);
  bitmap.close();
  const data = context.getImageData(0, 0, width, height).data;
  const count = width * height;
  const flat = new Float32Array(count * 3);
  const colors = new Uint8Array(count * 3);
  for (let i = 0; i < count; i += 1) {
    const k = PREVIEW_DEPTH / (PREVIEW_FOCAL * width);
    flat[i * 3] = ((i % width) + 0.5 - width / 2) * k;
    flat[i * 3 + 1] = -(Math.floor(i / width) + 0.5 - height / 2) * k;
    flat[i * 3 + 2] = -PREVIEW_DEPTH;
    colors.set(data.subarray(i * 4, i * 4 + 3), i * 3);
  }
  clearMeasurement();
  clearObjects();
  setCloud({
    positions: flat.slice(), flat, colors, stray: new Float32Array(count), near: 1, far: 4,
    size: (PREVIEW_DEPTH / (PREVIEW_FOCAL * width)) * 1.5,
  });
  uniforms.uBuild.value = 0;
  uniforms.uTint.value = 0;
  uniforms.uDim.value = 0;
  uniforms.uScan.value = 1;
  controls.autoRotate = false;
  // Far enough back for the whole photo to fit above the progress text.
  const half = Math.tan((camera.fov * Math.PI) / 360) * 0.66;
  const tall = (PREVIEW_DEPTH * height) / (2 * PREVIEW_FOCAL * width);
  const broad = PREVIEW_DEPTH / (2 * PREVIEW_FOCAL);
  const pull = Math.max(tall / half, broad / (half * camera.aspect)) - PREVIEW_DEPTH;
  camera.position.set(-0.9, 0.5, pull + 1);
  controls.target.set(0, 0, -PREVIEW_DEPTH);
  flyTo(new Vector3(0, 0, pull), new Vector3(0, 0, -PREVIEW_DEPTH), 1.4);
}

const decode = (text, Type) => new Type(Uint8Array.from(atob(text), (c) => c.charCodeAt(0)).buffer);
/* Pipeline coordinates point down and forward; WebGL points up and back. */
const toWorld = ([x, y, z]) => new Vector3(x, -y, -z);

let home = null;
function showScene(result) {
  const { points, camera: lens } = result;
  const positions = decode(points.positions, Float32Array);
  const pixels = decode(points.pixels, Uint16Array);
  const flat = new Float32Array(positions.length);
  const depths = [];
  for (let i = 0; i < points.count; i += 1) {
    positions[i * 3 + 1] *= -1;
    positions[i * 3 + 2] *= -1;
    flat[i * 3] = ((pixels[i * 2] + 0.5 - lens.cx) / lens.fx) * PREVIEW_DEPTH;
    flat[i * 3 + 1] = -((pixels[i * 2 + 1] + 0.5 - lens.cy) / lens.fy) * PREVIEW_DEPTH;
    flat[i * 3 + 2] = -PREVIEW_DEPTH;
    if (i % 40 === 0) depths.push(-positions[i * 3 + 2]);
  }
  depths.sort((a, b) => a - b);
  const at = (share) => depths[Math.floor(share * (depths.length - 1))] ?? 2;
  const middle = at(0.5);
  setCloud({
    positions, flat, colors: decode(points.colors, Uint8Array),
    stray: Float32Array.from(decode(points.stray, Uint8Array)),
    near: at(0.02), far: at(0.95), size: ((points.step * middle) / lens.fx) * 1.9,
  });
  uniforms.uBuild.value = 0;
  tween(uniforms.uScan, 0, 0.8);
  const target = new Vector3(0, -middle * 0.08, -middle * 1.02);
  const reach = middle * (innerWidth > 760 ? 1.95 : 3);
  const angle = new Vector3(0.3, 0.34, 1).normalize();
  home = { position: target.clone().addScaledVector(angle, reach), target };
  animate("build", 3.2, (t) => { uniforms.uBuild.value = t; }, () => {
    showObjects(result.objects);
    controls.autoRotate = !still;
  });
  flyTo(home.position, home.target, 3.6);
}

/* ---------- Objects and labels ---------- */

const tags = [];
function addTag(className, text, position) {
  const element = document.createElement("div");
  element.className = className;
  element.textContent = text;
  $("tags").append(element);
  const tag = { element, position };
  tags.push(tag);
  return tag;
}
function removeTags(test) {
  for (let i = tags.length - 1; i >= 0; i -= 1) {
    if (test(tags[i])) { tags[i].element.remove(); tags.splice(i, 1); }
  }
}
function clearObjects() {
  boxes.children.slice().forEach((item) => { item.geometry.dispose(); item.material.dispose(); boxes.remove(item); });
  removeTags(() => true);
}
/* Corner brackets instead of full boxes keep the furniture visible. */
function brackets(low, high) {
  const lines = [];
  const size = high.clone().sub(low);
  for (let corner = 0; corner < 8; corner += 1) {
    const at = [0, 1, 2].map((axis) => ((corner >> axis) & 1 ? high : low).getComponent(axis));
    for (let axis = 0; axis < 3; axis += 1) {
      const end = [...at];
      end[axis] += ((corner >> axis) & 1 ? -1 : 1) * size.getComponent(axis) * 0.2;
      lines.push(...at, ...end);
    }
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new BufferAttribute(new Float32Array(lines), 3));
  return geometry;
}
function showObjects(objects) {
  clearObjects();
  objects.forEach((item, index) => {
    const a = toWorld(item.min);
    const b = toWorld(item.max);
    const low = a.clone().min(b);
    const high = a.clone().max(b);
    const center = low.clone().add(high).multiplyScalar(0.5);
    const geometry = brackets(low, high);
    geometry.translate(-center.x, -center.y, -center.z);
    const frame = new LineSegments(geometry, new LineBasicMaterial({ color: "#f4f1ff", transparent: true, opacity: 0 }));
    frame.position.copy(center);
    frame.userData.id = item.id;
    boxes.add(frame);
    const tag = addTag("tag", item.id, new Vector3(center.x, high.y + 0.05, center.z));
    tag.id = item.id;
    tag.element.style.opacity = 0;
    setTimeout(() => {
      tag.element.style.opacity = 1;
      animate(`box${index}`, 0.8, (t) => {
        frame.scale.setScalar(1.35 - 0.35 * ease(t));
        frame.material.opacity = 0.8 * ease(t);
      });
    }, still ? 0 : index * 160);
  });
}
function highlight(ids) {
  boxes.children.forEach((frame) => {
    const lit = ids.includes(frame.userData.id);
    frame.material.color.set(lit ? "#ffb547" : "#f4f1ff");
    frame.material.opacity = ids.length && !lit ? 0.2 : 0.9;
  });
  tags.forEach((tag) => { if (tag.id) tag.element.classList.toggle("lit", ids.includes(tag.id)); });
}

/* ---------- Measuring line ---------- */

function clearMeasurement() {
  running.delete("ruler");
  ruler.children.slice().forEach((item) => { item.geometry.dispose(); item.material.dispose(); ruler.remove(item); });
  removeTags((tag) => tag.reading);
  tween(uniforms.uDim, 0, 0.5);
}
function drawMeasurement(line) {
  const [from, to] = line.map(toWorld);
  const length = from.distanceTo(to);
  const beam = (radius, opacity, blending) => {
    const mesh = new Mesh(
      new CylinderGeometry(radius, radius, 1, 12, 1, true).translate(0, 0.5, 0),
      new MeshBasicMaterial({ color: NEAR, transparent: true, opacity, depthTest: false, ...(blending && { blending, depthWrite: false }) }),
    );
    mesh.position.copy(from);
    mesh.quaternion.setFromUnitVectors(new Vector3(0, 1, 0), to.clone().sub(from).normalize());
    return mesh;
  };
  const beams = [beam(0.009, 1), beam(0.032, 0.32, AdditiveBlending)];
  const ends = [from, to].map((point) => {
    const ball = new Mesh(new SphereGeometry(0.032, 20, 14), new MeshBasicMaterial({ color: "#ffffff", depthTest: false, transparent: true }));
    ball.position.copy(point);
    return ball;
  });
  [...beams, ...ends].forEach((item) => { item.renderOrder = 5; ruler.add(item); });
  const tag = addTag("reading", "0.00 m", from.clone());
  tag.reading = true;
  tween(uniforms.uDim, 1, 0.6);
  controls.autoRotate = false;
  animate("ruler", 1.3, (t) => {
    const k = ease(t);
    beams.forEach((item) => { item.scale.y = Math.max(0.001, length * k); });
    ends[1].position.lerpVectors(from, to, k);
    tag.position.lerpVectors(from, to, k * 0.5);
    tag.element.textContent = `${(length * k).toFixed(2)} m`;
  });
}

/* ---------- Interface ---------- */

let room = null;
let picked = [];
let latest = 0;

function setState(state) {
  document.body.dataset.state = state;
  placeStage();
}
function fail(message) {
  $("error").querySelector("p").textContent = message;
  $("error").classList.add("open");
}
$("error").querySelector("button").onclick = () => $("error").classList.remove("open");

function renderLabels() {
  $("labels").replaceChildren(...LABELS.map((name) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = name;
    button.setAttribute("aria-pressed", CHOSEN.has(name));
    button.onclick = () => {
      if (!CHOSEN.delete(name)) CHOSEN.add(name);
      button.setAttribute("aria-pressed", CHOSEN.has(name));
    };
    return button;
  }));
}
$("add-label").onsubmit = (event) => {
  event.preventDefault();
  const name = $("custom").value.trim().toLowerCase().replaceAll(",", " ");
  if (!name) return;
  if (!LABELS.includes(name)) LABELS.push(name);
  CHOSEN.add(name);
  $("custom").value = "";
  renderLabels();
};

function setStep(name) {
  const [text, done] = STEPS[name];
  $("step").textContent = text;
  document.querySelector(".track i").style.setProperty("--done", `${done}%`);
}

async function analyze(file) {
  $("error").classList.remove("open");
  try {
    await showPhoto(file);
  } catch {
    fail("This file can't be opened as a photo. Use a JPG or PNG.");
    return;
  }
  setState("working");
  $("step").textContent = "Reading the photo";
  document.querySelector(".track i").style.setProperty("--done", "4%");
  const form = new FormData();
  form.append("photo", file);
  form.append("labels", [...CHOSEN].join(","));
  try {
    const response = await fetch("/api/analyze", { method: "POST", body: form });
    if (!response.ok) throw new Error((await response.json()).detail);
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    let result = null;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += value;
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        const event = JSON.parse(line);
        if (event.error) throw new Error(event.error);
        if (event.step) setStep(event.step);
        if (event.scene) result = event.scene;
      }
    }
    if (!result) throw new Error("The analysis stopped early. Check the terminal and try again.");
    if (!result.points.count) throw new Error("No depth was found in this photo. Try another one.");
    openRoom(result);
  } catch (error) {
    startOver();
    fail(error instanceof TypeError ? "The app isn't responding. Check that it is still running in the terminal." : error.message);
  }
}

function openRoom(result) {
  room = result;
  picked = [];
  $("answer").replaceChildren();
  $("question").value = "";
  $("tint").setAttribute("aria-pressed", "false");
  const total = result.objects.length;
  $("found-title").textContent = total ? `${total} object${total === 1 ? "" : "s"} found` : "No objects found";
  $("note").textContent = [
    total > 1 ? "Select two to measure between them." : total ? "" : "Start again and choose other objects to look for.",
    result.lens_assumed ? "This photo has no lens details, so distances assume a typical phone camera." : "",
  ].join(" ").trim();
  $("objects").replaceChildren(...result.objects.map((item) => {
    const row = document.createElement("li");
    const button = document.createElement("button");
    const [name, distance, size] = ["b", "span", "small"].map((tag) => document.createElement(tag));
    name.textContent = item.id;
    distance.textContent = `${item.distance.toFixed(2)} m away`;
    size.textContent = `${item.size[0].toFixed(2)} m wide, ${item.size[1].toFixed(2)} m high`;
    button.type = "button";
    button.dataset.id = item.id;
    button.setAttribute("aria-pressed", "false");
    button.append(name, distance, size);
    button.onclick = () => pick(item.id);
    row.append(button);
    return row;
  }));
  $("suggestions").replaceChildren(...result.suggestions.map((text) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = text;
    button.onclick = () => { $("question").value = text; ask(text); };
    return button;
  }));
  $("ask-form").hidden = !total;
  setState("ready");
  showScene(result);
}

function markPicked() {
  document.querySelectorAll("#objects button").forEach((button) => {
    button.setAttribute("aria-pressed", picked.includes(button.dataset.id));
  });
}
function pick(id) {
  if (picked.includes(id)) picked = picked.filter((other) => other !== id);
  else picked = picked.length === 2 ? [id] : [...picked, id];
  latest += 1;
  markPicked();
  if (picked.length === 2) { ask(`How far is ${picked[0]} from ${picked[1]}?`); return; }
  clearMeasurement();
  $("answer").replaceChildren();
  highlight(picked);
}

async function ask(text) {
  if (!room || !text.trim()) return;
  latest += 1;
  const request = latest;
  $("ask-form").classList.add("busy");
  try {
    const response = await fetch("/api/ask", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scene_id: room.id, question: text }),
    });
    const reply = await response.json();
    if (!response.ok) throw new Error(typeof reply.detail === "string" ? reply.detail : "That question couldn't be read.");
    if (request !== latest) return;
    clearMeasurement();
    picked = reply.objects;
    markPicked();
    highlight(reply.objects);
    const line = document.createElement("p");
    line.textContent = reply.text;
    $("answer").replaceChildren(line);
    if (reply.line) drawMeasurement(reply.line);
  } catch (error) {
    fail(error instanceof TypeError ? "The app isn't responding. Check that it is still running in the terminal." : error.message);
  } finally {
    if (request === latest) $("ask-form").classList.remove("busy");
  }
}
$("ask-form").onsubmit = (event) => { event.preventDefault(); ask($("question").value); };

function startOver() {
  room = null;
  latest += 1;
  clearMeasurement();
  clearObjects();
  running.clear();
  controls.enabled = true;
  $("file").value = "";
  setState("idle");
  showSampleRoom();
}
$("again").onclick = startOver;
$("reset").onclick = () => { if (home) flyTo(home.position, home.target, 1.2); };
$("tint").onclick = () => {
  const on = $("tint").getAttribute("aria-pressed") !== "true";
  $("tint").setAttribute("aria-pressed", on);
  tween(uniforms.uTint, on ? 1 : 0, 0.9);
};
$("file").onchange = () => { if ($("file").files[0]) analyze($("file").files[0]); };

const canDrop = () => document.body.dataset.state !== "working";
addEventListener("dragover", (event) => { event.preventDefault(); if (canDrop()) document.body.classList.add("dragging"); });
addEventListener("dragleave", (event) => { if (!event.relatedTarget) document.body.classList.remove("dragging"); });
addEventListener("drop", (event) => {
  event.preventDefault();
  document.body.classList.remove("dragging");
  if (canDrop() && event.dataTransfer.files[0]) analyze(event.dataTransfer.files[0]);
});

/* ---------- Loop ---------- */

const projected = new Vector3();
function frame(now) {
  for (const [name, item] of [...running]) {
    const t = Math.min(1, (now - item.start) / item.length);
    if (t < 0) continue;
    item.update(t);
    if (t === 1 && running.get(name) === item) { running.delete(name); item.done?.(); }
  }
  if (!still) uniforms.uTime.value = now / 1000;
  controls.update();
  renderer.render(scene, camera);
  for (const tag of tags) {
    projected.copy(tag.position).project(camera);
    const hidden = projected.z > 1;
    tag.element.style.visibility = hidden ? "hidden" : "visible";
    const x = ((projected.x + 1) / 2) * innerWidth;
    const y = ((1 - projected.y) / 2) * innerHeight;
    tag.element.style.transform = `translate(${x}px, ${y}px) translate(-50%, -50%)`;
  }
  requestAnimationFrame(frame);
}

renderLabels();
resize();
showSampleRoom();
requestAnimationFrame(frame);
