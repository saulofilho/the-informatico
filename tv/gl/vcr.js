// The VCR stage: a VHS tape recorded and played back by a simulated deck.
//
// Signal: the picture is resampled onto the same 4 × fsc grid as the NTSC
// stage (754 samples per active line), so bandwidths are in MHz.
//   - Luma is FM-recorded: band-limited (SP 3.0, LP 2.7, EP 2.4 MHz) with a
//     streaky noise floor.
//   - Chroma goes under, to 629 kHz: about 0.5 MHz of bandwidth, a blotchy
//     noise and a hue wobble from line to line; playback combs it with the
//     line above (VHS's 1H delay line), so colour also smears down.
//
// The tape is a surface. Every picture row is a line of a field, every frame
// a field (240p), recorded by head A or B in turn on its own helical track.
// A point of the picture maps to a point of the tape:
//   along the track  A = s · 97 mm + track · pitch · cot(5.96°)
//   across tracks    C = track · pitch
// where s is the position within the field (line and time along it) and the
// pitch is 58 / 29 / 19.3 µm at SP / LP / EP. The heads cross the tape at
// 5.8 µm per µs. Flaws are drawn in (A, C): specks (dropouts), scratches
// along the tape (fixed height in the picture), creases across it (a band
// that climbs 1.5 lines per field at SP, three times slower at EP), mold.
// Rewind (play the same frame again) and every flaw is where it was.
//
// Four passes per generation: timing (wobble, skew, head switch, mistrack
// shifts) → record (filters, noise) → playback (sharpness, chroma comb,
// dropouts and compensator, mistrack, clogs, head-switch noise) → output.

import { ntscSamples, FS_MHZ } from "./ntsc.js";

// speed → [luma MHz, chroma MHz, noise factor, track pitch µm]
export const SPEEDS = {
  lossless: [0, 0, 0, 58],
  SP: [3.0, 0.5, 1.0, 58],
  LP: [2.7, 0.5, 1.4, 29],
  EP: [2.4, 0.45, 1.8, 19.3],
};

// True when the stage has nothing to do (the cassette number alone changes nothing).
export function vcrIdle(v, params) {
  return params.every((p) => p.inert || v[p.id] === p.healthy);
}

const COMMON = /* wgsl */ `
const FS: f32 = ${FS_MHZ};
const PI: f32 = 3.14159265;
struct VcrU {
  n: f32, w: f32, h: f32, t: f32,
  seed: f32, luma_bw: f32, chroma_bw: f32, noisef: f32,
  noise: f32, sharp: f32, doc: f32, dropouts: f32,
  scratches: f32, creases: f32, mold: f32, dirt: f32,
  clogs: f32, tracking: f32, jitter: f32, skew: f32,
  hswitch: f32, pitch: f32, pad0: f32, pad1: f32,
}
@group(0) @binding(0) var<uniform> u: VcrU;

fn N() -> i32 { return i32(u.n); }
fn idx(n: i32, y: i32) -> i32 { return clamp(y, 0, i32(u.h) - 1) * N() + clamp(n, 0, N() - 1); }

fn hash3(a: u32, b: u32, c: u32) -> f32 {
  var v = vec3u(a, b, c) * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v ^= v >> vec3u(16u);
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return f32(v.x) / 4294967296.0;
}
// hash of integers, salted by the cassette and a channel number
fn hu(a: i32, b: i32, k: i32) -> f32 {
  return hash3(bitcast<u32>(a), bitcast<u32>(b), bitcast<u32>(k) * 747796405u + u32(u.seed) * 2891336453u);
}
fn vn(x: f32, k: i32) -> f32 {
  let i = floor(x); let f = x - i;
  return mix(hu(i32(i), k, 7), hu(i32(i) + 1, k, 7), f * f * (3.0 - 2.0 * f));
}
fn sn(x: f32, k: i32) -> f32 { return vn(x, k) * 2.0 - 1.0; }

fn gsig(fc: f32) -> f32 { return FS * 0.8326 / (2.0 * PI * fc); }
fn gw(k: i32, sg: f32) -> f32 { let x = f32(k) / sg; return exp(-0.5 * x * x); }
fn sinc(x: f32) -> f32 { if (abs(x) < 1e-4) { return 1.0; } return sin(PI * x) / (PI * x); }
// FM luma rolls off steeply: a 3-lobe Lanczos low-pass, half amplitude at fc.
fn lz(k: i32, fc: f32) -> f32 { let x = 2.0 * fc / FS; let kx = f32(k) * x; return x * sinc(kx) * sinc(kx / 3.0); }

// The line of the field (of 262.5) a picture row is: 240 visible from line 21.
fn field_line(y: i32) -> f32 { return 21.0 + (f32(y) + 0.5) * 240.0 / u.h; }
fn track() -> i32 { return i32(u.t); }
fn head() -> i32 { return i32(u.t) & 1; }

// How far off its track the head rides on this line, as noise 0..1. The
// error grows along the field, so a tracking error shows as a bar at one end.
fn mistrack(l: f32) -> f32 {
  let e = u.tracking + u.jitter * 0.2 * sn(u.t * 0.05, 3);
  return smoothstep(0.62, 0.8, abs(e + 1.2 * (l / 262.5 - 0.55)));
}

fn clog() -> f32 {
  let win = i32(floor(u.t / 12.0));
  if (hu(win, head(), 60) < u.clogs * 0.5) { return 0.5 + 0.5 * hu(win, head(), 61); }
  return 0.0;
}

fn to_yiq(c: vec3f) -> vec3f {
  return vec3f(dot(c, vec3f(0.299, 0.587, 0.114)), dot(c, vec3f(0.5959, -0.2746, -0.3213)), dot(c, vec3f(0.2115, -0.5227, 0.3112)));
}
fn to_rgb(c: vec3f) -> vec3f {
  return vec3f(c.x + 0.956 * c.y + 0.619 * c.z, c.x - 0.272 * c.y - 0.647 * c.z, c.x - 1.106 * c.y + 1.703 * c.z);
}`;

// ---- 1 timing: where on the recorded line each sample is read ----
const TIMING = /* wgsl */ `${COMMON}
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> outb: array<vec4f>;

fn texel(x: i32, y: i32) -> vec3f { return textureLoad(src, vec2i(clamp(x, 0, i32(u.w) - 1), y), 0).rgb; }
fn cubic(p0: vec3f, p1: vec3f, p2: vec3f, p3: vec3f, t: f32) -> vec3f {
  return p1 + 0.5 * t * (p2 - p0 + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + t * (3.0 * (p1 - p2) + p3 - p0)));
}

@compute @workgroup_size(64, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let n = i32(id.x); let y = i32(id.y);
  if (n >= N() || y >= i32(u.h)) { return; }
  let l = field_line(y);
  // shifts in µs of the 52.6 µs active line
  var dx = u.jitter * 0.35 * (sn(l * 0.08 + u.t * 3.1, 1) + 0.5 * sn(u.t * 0.7, 2));
  let top = clamp(1.0 - (l - 21.0) / 14.0, 0.0, 1.0);
  dx += u.skew * 2.5 * top * top * (0.8 + 0.4 * vn(u.t * 0.2, 4));
  let bottom = clamp((l - 255.5) / 6.0, 0.0, 1.0);
  dx += u.hswitch * 5.0 * bottom;
  dx += mistrack(l) * 3.0 * (hu(i32(l), track(), 5) - 0.5);
  let px = ((f32(n) + 0.5) / u.n - dx / 52.6) * u.w - 0.5;
  var c = vec3f(0.0);   // off the end of the line: blanking
  if (px > -0.5 && px < u.w - 0.5) {
    let i = i32(floor(px));
    c = cubic(texel(i - 1, y), texel(i, y), texel(i + 1, y), texel(i + 2, y), px - floor(px));
  }
  outb[idx(n, y)] = vec4f(to_yiq(c), 0.0);
}`;

// ---- 2 record: FM luma, colour-under chroma, noise ----
const RECORD = /* wgsl */ `${COMMON}
@group(0) @binding(1) var<storage, read> inb: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> outb: array<vec4f>;

@compute @workgroup_size(64, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let n = i32(id.x); let y = i32(id.y);
  if (n >= N() || y >= i32(u.h)) { return; }
  var c = inb[idx(n, y)].xyz;
  if (u.luma_bw > 0.0) {
    let fc = u.luma_bw * 1.08; let r = i32(ceil(1.5 * FS / fc));
    var a = 0.0; var ws = 0.0;
    for (var k = -r; k <= r; k++) { let w = lz(k, fc); a += inb[idx(n + k, y)].x * w; ws += w; }
    c.x = a / ws;
  }
  if (u.chroma_bw > 0.0) {
    let sg = gsig(u.chroma_bw); let r = i32(ceil(3.0 * sg));
    var a = vec2f(0.0); var ws = 0.0;
    for (var k = -r; k <= r; k++) { let w = gw(k, sg); a += inb[idx(n + k, y)].yz * w; ws += w; }
    c = vec3f(c.x, a / ws);
  }
  let dirt = u.dirt * select(0.5, 1.0, head() == 0);
  let amp = u.noise * u.noisef * 0.05 + dirt * 0.08;
  if (amp > 0.0) {
    let t = track();
    // FM noise: short horizontal streaks
    var s = 0.0;
    for (var k = -2; k <= 2; k++) { s += (hu(n + k, y, t * 4 + 1) - 0.5) * (3.0 - f32(abs(k))); }
    c.x += s / 9.0 * 2.2 * amp * 2.0;
    // colour-under noise: coarse blotches, and a hue wobble per line
    let f = f32(n) * 0.06;
    c.y += sn(f, y * 977 + t * 13) * amp * 1.4;
    c.z += sn(f, y * 977 + t * 13 + 5) * amp * 1.4;
    let a = (u.noise * u.noisef * 0.25 + dirt * 0.2) * (hu(y, t, 9) - 0.5);
    c = vec3f(c.x, c.y * cos(a) - c.z * sin(a), c.y * sin(a) + c.z * cos(a));
  }
  outb[idx(n, y)] = vec4f(c, 0.0);
}`;

// ---- 3 playback: the tape surface, the heads ----
const PLAYBACK = /* wgsl */ `${COMMON}
@group(0) @binding(1) var<storage, read> inb: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> outb: array<vec4f>;

// Where the head reads sample n of row y: x = dropout (oxide gone, short:
// the compensator can fill it), y = damage (scratch, crease, mold: the head
// loses contact over many lines, reads noise the compensator cannot hide).
fn defect(n: i32, y: i32) -> vec2f {
  let l = field_line(y);
  let s = (l + 0.17 + 0.83 * (f32(n) + 0.5) / u.n) / 262.5;
  let A = s * 97000.0 + u.t * u.pitch * 9.58;   // µm along the track
  let C = u.t * u.pitch;                         // µm across the tracks
  var d = 0.0; var z = 0.0;
  if (u.dropouts > 0.0) {
    let ca = i32(floor(A / 400.0)); let cc = i32(floor(C / 300.0));
    for (var i = -1; i <= 1; i++) { for (var j = -1; j <= 1; j++) {
      let a = ca + i; let b = cc + j;
      if (hu(a, b, 21) < u.dropouts * 0.25) {
        let a0 = (f32(a) + hu(a, b, 22)) * 400.0; let c0 = (f32(b) + hu(a, b, 23)) * 300.0;
        let r = 6.0 + 60.0 * pow(hu(a, b, 24), 3.0);
        let da = A - a0; let dc = max(0.0, abs(C - c0) - u.pitch * 0.5);
        if (da * da + dc * dc < r * r) { d = 1.0; }
      }
    } }
  }
  if (u.scratches > 0.0) {
    let count = u.scratches * 6.0;
    for (var k = 0; k < 6; k++) {
      if (f32(k) >= count) { break; }
      let lk = 21.0 + 240.0 * hu(k, 0, 31);
      if (abs(l - lk) < 0.5) {
        let depth = min(1.0, count - f32(k));
        z = max(z, depth * smoothstep(0.45, 0.7, vn(A / 150.0, k + 40)));
      }
    }
  }
  if (u.creases > 0.0) {
    let cx = i32(floor(A / 40000.0));
    for (var i = -1; i <= 1; i++) {
      let c = cx + i;
      if (hu(c, 0, 41) < u.creases) {
        let xc = (f32(c) + hu(c, 0, 42)) * 40000.0;
        let b = 1.0 - abs(A - xc) / 700.0;
        if (b > 0.0) { z = max(z, smoothstep(0.0, 0.4, b)); }
      }
    }
  }
  if (u.mold > 0.0) {
    let ca = i32(floor(A / 2500.0)); let cc = i32(floor(C / 2500.0));
    for (var i = -1; i <= 1; i++) { for (var j = -1; j <= 1; j++) {
      let a = ca + i; let b = cc + j;
      if (hu(a, b, 51) < u.mold * 0.5) {
        let a0 = (f32(a) + hu(a, b, 52)) * 2500.0; let c0 = (f32(b) + hu(a, b, 53)) * 2500.0;
        let R = 400.0 + 1600.0 * hu(a, b, 54);
        let q = length(vec2f(A - a0, C - c0)) / R;
        if (q < 1.0 && hu(i32(A / 25.0), i32(C / u.pitch), 55) < 0.6 * (1.0 - q)) { z = 1.0; }
      }
    } }
  }
  return vec2f(d, z);
}

fn ylp(n: i32, y: i32) -> f32 {
  let sg = gsig(1.0); let r = i32(ceil(3.0 * sg));
  var a = 0.0; var ws = 0.0;
  for (var k = -r; k <= r; k++) { let w = gw(k, sg); a += inb[idx(n + k, y)].x * w; ws += w; }
  return a / ws;
}

@compute @workgroup_size(64, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let n = i32(id.x); let y = i32(id.y);
  if (n >= N() || y >= i32(u.h)) { return; }
  let up = select(y - 1, y + 1, y == 0);
  var c = inb[idx(n, y)].xyz;
  if (u.sharp > 0.0) { c.x += u.sharp * 1.5 * (c.x - ylp(n, y)); }
  if (u.chroma_bw > 0.0) { c = vec3f(c.x, 0.5 * (c.yz + inb[idx(n, up)].yz)); }
  let t = track();

  let dz = defect(n, y); let d = dz.x;
  if (d > 0.0) {
    if (u.doc > 0.5) {
      let spark = max(0.0, d - defect(n - 3, y).x);
      let prev = inb[idx(n, up)].xyz;
      c = mix(c, prev, d);
      c.x += spark * 0.6;
    } else {
      c = vec3f(mix(c.x, 0.75 + 0.25 * hu(n, y, t * 4 + 2), d), c.yz * (1.0 - d));
    }
  }
  let l = field_line(y);
  let snow = hu(n, y, t * 4 + 3);
  if (dz.y > 0.0) { c = vec3f(mix(c.x, 0.15 + 0.85 * snow, dz.y * 0.9), c.yz * (1.0 - dz.y)); }
  let m = mistrack(l);
  if (m > 0.0) { c = vec3f(mix(c.x, snow, m * 0.85), c.yz * (1.0 - m)); }
  let cl = clog();
  if (cl > 0.0) { c = vec3f(mix(c.x, hu(n, y, t * 4 + 4), cl), c.yz * (1.0 - cl)); }
  let bottom = clamp((l - 255.5) / 6.0, 0.0, 1.0);
  if (bottom > 0.0) { c.x = mix(c.x, snow, u.hswitch * 0.5 * bottom); }
  outb[idx(n, y)] = vec4f(c, 0.0);
}`;

// ---- 4 output: back to the picture's pixels ----
const OUTPUT = /* wgsl */ `${COMMON}
@group(0) @binding(1) var<storage, read> inb: array<vec4f>;
@group(0) @binding(2) var dst: texture_storage_2d<rgba16float, write>;

fn cubic(p0: vec4f, p1: vec4f, p2: vec4f, p3: vec4f, t: f32) -> vec4f {
  return p1 + 0.5 * t * (p2 - p0 + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + t * (3.0 * (p1 - p2) + p3 - p0)));
}
fn at(p: f32, y: i32) -> vec4f {
  let i = i32(floor(p));
  return cubic(inb[idx(i - 1, y)], inb[idx(i, y)], inb[idx(i + 1, y)], inb[idx(i + 2, y)], p - floor(p));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (f32(id.x) >= u.w || f32(id.y) >= u.h) { return; }
  let y = i32(id.y);
  let p = (f32(id.x) + 0.5) * u.n / u.w - 0.5;
  // colour-under comes back a little late
  let delay = select(0.0, 0.12 * FS, u.chroma_bw > 0.0);
  let c = vec3f(at(p, y).x, at(p - delay, y).yz);
  textureStore(dst, vec2i(id.xy), vec4f(max(to_rgb(c), vec3f(0.0)), 1.0));
}`;

export function vcrPipelines(device) {
  const mk = (code) => device.createComputePipeline({ layout: "auto",
    compute: { module: device.createShaderModule({ code }), entryPoint: "main" } });
  return { timing: mk(TIMING), record: mk(RECORD), playback: mk(PLAYBACK), output: mk(OUTPUT) };
}

// Where on its reel each generation's tape starts (in tracks).
function tapeStart(cassette, gen) {
  let h = (cassette * 2654435761 + gen * 40503) >>> 0;
  h ^= h >>> 15; h = Math.imul(h, 2246822519) >>> 0; h ^= h >>> 13;
  return 600 + (h % 6000);
}

// Records the stage into compute pass `cp`; returns the output texture.
export function encodeVcr(engine, cp, tex, v, frame) {
  const d = engine.device, P = engine.vcrPipes, W = tex.width, H = tex.height, N = ntscSamples(W, H);
  const [lumaBw, chromaBw, noisef, pitch] = SPEEDS[v.speed] ?? SPEEDS.SP;
  const a = engine._pooledBuffer("vcr.a", N * H * 16), b = engine._pooledBuffer("vcr.b", N * H * 16);
  const B = (x) => ({ buffer: x });
  const run = (pipe, entries, groups) => {
    cp.setPipeline(pipe);
    cp.setBindGroup(0, d.createBindGroup({ layout: pipe.getBindGroupLayout(0),
      entries: entries.map((r, i) => ({ binding: i, resource: r })) }));
    cp.dispatchWorkgroups(...groups);
  };
  const lines = [Math.ceil(N / 64), H];
  const gens = Math.max(1, Math.min(3, Math.round(v.generations)));
  for (let g = 0; g < gens; g++) {
    const ub = engine.ubuf.vcr[g];
    d.queue.writeBuffer(ub, 0, new Float32Array([
      N, W, H, frame + tapeStart(v.cassette, g),
      v.cassette + g * 101, lumaBw, chromaBw, noisef,
      v.noise, v.sharpness, v.doc === "on" ? 1 : 0, v.dropouts,
      v.scratches, v.creases, v.mold, v.headDirt,
      v.clogs, v.tracking, v.jitter, v.skew,
      v.headSwitch, pitch, 0, 0]));
    const out = engine._pooled(`vcr${g % 2}`, W, H);
    run(P.timing, [B(ub), tex.createView(), B(a)], lines);
    run(P.record, [B(ub), B(a), B(b)], lines);
    run(P.playback, [B(ub), B(b), B(a)], lines);
    run(P.output, [B(ub), B(a), out.createView()], [Math.ceil(W / 8), Math.ceil(H / 8)]);
    tex = out;
  }
  return tex;
}
