// The television. A 640 x 480 canvas is the station's picture (film, on-screen display); the GENERATION LOSS engine
// carries it over a weak or strong signal into a CRT. Without WebGPU the canvas is shown directly, with CSS scanlines.
import { CHANNELS } from "./channels.js";
import { Engine } from "./gl/engine.js";
import { normalizeLook } from "./gl/look.js";

const $ = (id) => document.getElementById(id);
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const W = 640, H = 480, GREEN = "#4dff88";
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

const src = Object.assign(document.createElement("canvas"), { width: W, height: H });
const g = src.getContext("2d", { alpha: false });
const video = Object.assign(document.createElement("video"), { muted: true, playsInline: true, preload: "auto" });
video.setAttribute("playsinline", "");
video.style.cssText = "position:fixed;width:1px;height:1px;opacity:0;pointer-events:none"; // Safari only plays films that are in the page
document.body.append(video);

const tv = { i: 0, on: true, sound: false, vol: 0.7, tuned: 0, power: performance.now(), osd: 0, volOsd: -1e4, failed: false };
let engine = null;

// ---------- look: a good set, well kept ----------
const look = normalizeLook({
  downscale: { on: false },
  ntsc: { on: true, decoder: "comb", lumaBw: 5.4, chromaBw: 1.3, ringing: 0.15, sharpen: 0.3, noise: 0.04, chromaDelay: 0.04 },
  tv: { on: true, signal: 0.97 },
  crt: { on: true, scanlines: 0.6, bloom: 0.55, softness: 0.25, mask: "aperture", maskStrength: 0.3, glow: 0.4, curvature: 0.32, vignette: 0.35, persistence: 0.25, gain: 1.12 },
});

// ---------- sound ----------
let ac = null, hiss = null;
function startAudio() {
  if (ac) return;
  try {
    ac = new AudioContext();
    const buf = ac.createBuffer(1, ac.sampleRate * 2, ac.sampleRate), d = buf.getChannelData(0);
    for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
    const n = Object.assign(ac.createBufferSource(), { buffer: buf, loop: true });
    hiss = ac.createGain(); hiss.gain.value = 0;
    n.connect(hiss).connect(ac.destination); n.start();
  } catch { ac = null; }
}
function setSound(on) {
  tv.sound = on; if (on) { startAudio(); ac?.resume(); }
  applyVolume(); tv.volOsd = performance.now();
}
function applyVolume() { video.muted = !tv.sound || tv.vol === 0; video.volume = tv.vol; }

// ---------- channels ----------
function tune(i) {
  tv.i = (i + CHANNELS.length) % CHANNELS.length;
  const c = CHANNELS[tv.i];
  tv.tuned = tv.osd = performance.now(); tv.failed = false;
  video.src = `films/${c.file}.mp4`;
  play();
  $("yt").href = `https://youtu.be/${c.yt}`;
  $("yt").setAttribute("aria-label", `Watch ${c.title} on YouTube`);
  $("live").textContent = `Channel ${c.n}: ${c.title}`;
  history.replaceState(null, "", `#${c.n}`);
}
function play() {
  if (!tv.on) return;
  video.play().catch((e) => { // sound refused: go on without it
    if (e.name === "NotAllowedError" && !video.muted) { tv.sound = false; applyVolume(); video.play().catch(() => {}); }
  });
}
video.addEventListener("ended", () => tune(tv.i + 1));
video.addEventListener("error", () => { tv.failed = true; });

function power() {
  tv.on = !tv.on; tv.power = performance.now();
  $("power").setAttribute("aria-pressed", tv.on);
  if (tv.on) { tv.tuned = tv.osd = tv.power; play(); } else video.pause();
}
function volume(d) {
  if (!tv.on) return;
  tv.vol = clamp(Math.round((tv.vol + d) * 10) / 10, 0, 1);
  setSound(true);
}
const channel = (d) => tv.on && tune(tv.i - d); // the list runs from the newest channel down
const mute = () => (tv.on ? setSound(!tv.sound) : power());

$("screen").onclick = () => { if (!swiped) mute(); };
$("power").onclick = power;
$("vup").onclick = () => volume(0.1); $("vdn").onclick = () => volume(-0.1);
$("cup").onclick = () => channel(1); $("cdn").onclick = () => channel(-1);
$("yt").addEventListener("click", () => { if (tv.sound) setSound(false); });
addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const n = CHANNELS.findIndex((c) => String(c.n) === e.key);
  if (n >= 0) { if (tv.on) tune(n); }
  else if (e.key === "ArrowUp") channel(1); else if (e.key === "ArrowDown") channel(-1);
  else if (e.key === "ArrowRight") volume(0.1); else if (e.key === "ArrowLeft") volume(-0.1);
  else if (e.key === "m") mute(); else if (e.key === "p") power();
  else if (e.key === "f") { if (document.fullscreenElement) document.exitFullscreen(); else document.documentElement.requestFullscreen?.(); }
  else return;
  e.preventDefault();
});
let y0 = 0, swiped = false; // swipe the screen up or down to change channel
$("screen").addEventListener("touchstart", (e) => { y0 = e.touches[0].clientY; swiped = false; }, { passive: true });
$("screen").addEventListener("touchend", (e) => {
  const d = y0 - e.changedTouches[0].clientY;
  if (Math.abs(d) > 40) { swiped = true; channel(Math.sign(d)); setTimeout(() => { swiped = false; }, 400); }
});

// ---------- the station's picture ----------
function osd(text, x, y, size = 48, align = "left") {
  g.font = `${size}px Marquee, monospace`; g.textAlign = align; g.textBaseline = "top";
  g.fillStyle = "#000"; g.fillText(text, x + 3, y + 3);
  g.fillStyle = GREEN; g.fillText(text, x, y);
}
function drawFilm() {
  g.fillStyle = "#000"; g.fillRect(0, 0, W, H);
  if (video.readyState < 2 || !video.videoWidth) return false;
  const k = Math.min(W / video.videoWidth, H / video.videoHeight), w = video.videoWidth * k, h = video.videoHeight * k;
  g.drawImage(video, (W - w) / 2, (H - h) / 2, w, h);
  return true;
}
function drawOsd(t) { // 16:9 films leave a black band of 60 lines above and below: the lettering lives there
  const c = CHANNELS[tv.i], since = t - tv.osd;
  if (since < 4500) { osd(String(c.n).padStart(2, "0"), W - 56, 10, 48, "right"); osd(c.title.toUpperCase(), 56, H - 50, 32); }
  if (t - tv.volOsd < 1800 && tv.sound) {
    osd("VOL", 56, 20, 32);
    for (let i = 0; i < 10; i++) { g.fillStyle = i < Math.round(tv.vol * 10) ? GREEN : "#1c5c33"; g.fillRect(118 + i * 16, 26, 10, 20); }
  } else if (!tv.sound && (since < 12000 || t - tv.volOsd < 1800)) {
    osd("MUTE", 56, 20, 32);
    if (since >= 4500) osd(matchMedia("(pointer: coarse)").matches ? "TAP FOR SOUND" : "CLICK FOR SOUND", 56, H - 50, 32);
  }
  if (tv.failed) osd("NO SIGNAL", W / 2, H / 2 - 24, 48, "center");
}
function drawSnow() { // only for the plain picture; the engine makes its own
  const im = g.createImageData(W, H), a = new Uint32Array(im.data.buffer);
  for (let i = 0; i < a.length; i++) { const v = (Math.random() * 200) | 0; a[i] = 0xff000000 | (v << 16) | (v << 8) | v; }
  g.putImageData(im, 0, 0);
}
function drawOff(ms) { // the picture folds into a line, then a dot
  const k = clamp(ms / 160, 0, 1), k2 = clamp((ms - 160) / 260, 0, 1);
  if (ms === 0) return;
  g.fillStyle = "#000"; g.fillRect(0, 0, W, H);
  if (k2 >= 1) return;
  const h = Math.max(4, H * (1 - k) ** 2), w = Math.max(6, W * (1 - k2) ** 2);
  g.fillStyle = `rgba(235,245,255,${0.55 + 0.45 * k})`; g.fillRect((W - w) / 2, (H - h) / 2, w, h);
}

const spill = $("spill").getContext("2d"), bounce = $("bounce").getContext("2d");
let last = 0, ticks = 0;
function frame(now) {
  requestAnimationFrame(frame);
  if (now - last < 15) return; // 60 pictures a second are enough, also on faster screens
  last = now; ticks++;
  const off = !tv.on;
  let noise = 0;
  if (off) drawOff(now - tv.power);
  else {
    const film = drawFilm(), since = now - tv.tuned, warm = clamp((now - tv.power) / 900, 0, 1);
    // no film yet, or just tuned: snow that clears as the station comes in
    noise = !film || since < 350 ? 1 : clamp(1 - (since - 350) / 450, 0, 1);
    if (calm.matches) noise = 0;
    if (!engine && noise > 0.5) drawSnow();
    drawOsd(now);
    look.tv.signal = 0.97 - 0.92 * noise;
    look.tv.vhold = noise > 0 && noise < 1 ? 0.3 * noise : 0;
    look.tv.flagging = noise * 0.6;
    look.crt.gain = 1.12 * warm ** 2;
  }
  if (hiss) hiss.gain.setTargetAtTime(tv.on && tv.sound ? noise * 0.05 * tv.vol : 0, ac.currentTime, 0.02);
  if (engine) {
    engine.frame = Math.floor(now / 1000 * 30);
    engine.render();
  } else out.drawImage(src, 0, 0, W, H);
  if (ticks % 3 === 0) for (const c of [spill, bounce]) c.drawImage(src, 0, 0, 16, 12);
}

// ---------- plug it in ----------
const tube = $("tube");
let out = null;
function resize() {
  const r = $("screen").getBoundingClientRect(), k = Math.min(devicePixelRatio || 1, 2048 / r.width);
  tube.width = Math.round(r.width * k); tube.height = Math.round(r.height * k);
}
function plain() {
  engine = null;
  const c = tube.cloneNode(); $("tube").replaceWith(c); c.width = W; c.height = H; // a canvas that has met WebGPU has no 2D
  out = c.getContext("2d", { alpha: false }); document.body.classList.add("plain");
}
try {
  if (new URLSearchParams(location.search).has("plain")) throw 0;
  engine = await Engine.create(tube);
  resize(); new ResizeObserver(resize).observe($("screen"));
  // the engine reads a <video>; the canvas answers the same questions
  Object.assign(src, { readyState: 4, videoWidth: W, videoHeight: H });
  engine.setLook(look);
  engine.setSource({ kind: "video", element: src, width: W, height: H });
  engine.lost.then((i) => { if (i.reason !== "destroyed") plain(); });
} catch { plain(); }
document.fonts.load("48px Marquee").catch(() => {});
const wanted = CHANNELS.findIndex((c) => `#${c.n}` === location.hash);
applyVolume(); tv.power = performance.now(); tune(Math.max(0, wanted)); requestAnimationFrame(frame);
window.__tv = { tv, video, get engine() { return engine; }, look };
