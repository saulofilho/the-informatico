// The NTSC composite stage, simulated on the real sample grid.
//
// A composite signal is sampled at 4 × fsc = 14.31818 MHz: 754 samples cover
// the active 52.6 µs of a line, whatever the picture's width, so every filter
// is set in MHz and artifacts keep their real size. A 4:3 picture fills the
// line; a narrower one (portrait) uses fewer samples, as a pillarbox would.
// Lines are the picture's own rows.
//
// At 4 × fsc the subcarrier advances a quarter turn per sample, and NTSC's
// 227.5 cycles per line flip its phase by half a turn from line to line and
// from frame to frame: that flip is what makes the dots crawl.
//
// Five passes, each a compute shader over (sample, line):
//   1 resample  picture -> Y, I, Q on the sample grid
//   2 transmit  band-limit Y (luma bandwidth, ringing), I and Q (chroma
//               bandwidth), modulate I/Q on the subcarrier, add noise
//   3 separate  the TV splits luma from chroma: ideal, notch or 1H comb
//   4 demod     multiply chroma by the subcarrier, low-pass -> I, Q;
//               the set's peaking on luma
//   5 output    back to the picture's pixels, chroma delay, hue, saturation

export const FS_MHZ = 14.31818;
export const ACTIVE_SAMPLES = 754;

// Samples per line for a picture of this shape.
export function ntscSamples(w, h) {
  return Math.max(16, Math.round(ACTIVE_SAMPLES * Math.min(1, (w / h) / (4 / 3))));
}

const COMMON = /* wgsl */ `
const FS: f32 = ${FS_MHZ};
const PI: f32 = 3.14159265;
struct NtscU {
  n: f32, w: f32, h: f32, frame: f32,
  luma_bw: f32, i_bw: f32, q_bw: f32, ring: f32,
  decoder: f32, noise: f32, sharpen: f32, hue: f32,
  delay: f32, sat: f32, pad0: f32, pad1: f32,
}
@group(0) @binding(0) var<uniform> u: NtscU;

fn N() -> i32 { return i32(u.n); }
fn idx(n: i32, y: i32) -> i32 { return y * N() + clamp(n, 0, N() - 1); }

fn hash3(a: u32, b: u32, c: u32) -> f32 {
  var v = vec3u(a, b, c) * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v ^= v >> vec3u(16u);
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return f32(v.x) / 4294967296.0;
}

// Gaussian sigma, in samples, whose response is -3 dB at fc (MHz).
fn gsig(fc: f32) -> f32 { return FS * 0.8326 / (2.0 * PI * fc); }

fn sinc(x: f32) -> f32 { if (abs(x) < 1e-4) { return 1.0; } return sin(PI * x) / (PI * x); }

// Low-pass tap k for cutoff fc: a Gaussian (no overshoot) blended with a
// Lanczos-windowed sinc (sharp, rings) by 'sharp'.
fn lp_w(k: i32, fc: f32, sharp: f32) -> f32 {
  let kf = f32(k);
  let sg = gsig(fc);
  let g = exp(-0.5 * (kf / sg) * (kf / sg));
  if (sharp <= 0.0) { return g; }
  let x = 2.0 * fc / FS;
  let s = x * sinc(kf * x) * sinc(kf / 12.0) * sg * 2.5066;
  return mix(g, s, sharp);
}

fn lp_r(fc: f32, sharp: f32) -> i32 {
  let r = i32(ceil(3.0 * gsig(fc)));
  if (sharp > 0.0) { return clamp(max(r, 12), 1, 40); }
  return clamp(r, 1, 40);
}

// Subcarrier phase at sample n of line y.
fn phi(n: i32, y: i32) -> f32 {
  let flip = f32((u32(y) + u32(u.frame)) & 1u) * PI;
  return PI * 0.5 * f32(n) + flip;
}

fn to_yiq(c: vec3f) -> vec3f {
  return vec3f(dot(c, vec3f(0.299, 0.587, 0.114)), dot(c, vec3f(0.5959, -0.2746, -0.3213)), dot(c, vec3f(0.2115, -0.5227, 0.3112)));
}
fn to_rgb(c: vec3f) -> vec3f {
  return vec3f(c.x + 0.956 * c.y + 0.619 * c.z, c.x - 0.272 * c.y - 0.647 * c.z, c.x - 1.106 * c.y + 1.703 * c.z);
}`;

const RESAMPLE = /* wgsl */ `${COMMON}
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> yiq: array<vec4f>;

fn texel(x: i32, y: i32) -> vec3f { return textureLoad(src, vec2i(clamp(x, 0, i32(u.w) - 1), y), 0).rgb; }

fn cubic(p0: vec3f, p1: vec3f, p2: vec3f, p3: vec3f, t: f32) -> vec3f {
  return p1 + 0.5 * t * (p2 - p0 + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + t * (3.0 * (p1 - p2) + p3 - p0)));
}

@compute @workgroup_size(64, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let n = i32(id.x); let y = i32(id.y);
  if (n >= N() || y >= i32(u.h)) { return; }
  let scale = u.w / u.n;
  var c: vec3f;
  if (scale > 1.0) {
    let a = f32(n) * scale; let b = a + scale;
    var acc = vec3f(0.0); var ws = 0.0;
    for (var x = i32(floor(a)); x < i32(ceil(b)); x++) {
      let w = min(b, f32(x + 1)) - max(a, f32(x));
      acc += texel(x, y) * w; ws += w;
    }
    c = acc / ws;
  } else {
    let p = (f32(n) + 0.5) * scale - 0.5;
    let i = i32(floor(p));
    c = cubic(texel(i - 1, y), texel(i, y), texel(i + 1, y), texel(i + 2, y), p - floor(p));
  }
  yiq[idx(n, y)] = vec4f(to_yiq(c), 0.0);
}`;

const TRANSMIT = /* wgsl */ `${COMMON}
@group(0) @binding(1) var<storage, read> yiq: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> comp: array<vec2f>;

@compute @workgroup_size(64, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let n = i32(id.x); let y = i32(id.y);
  if (n >= N() || y >= i32(u.h)) { return; }
  var yv = yiq[idx(n, y)].x;
  if (u.luma_bw < 5.99) {
    let r = lp_r(u.luma_bw, u.ring);
    var acc = 0.0; var ws = 0.0;
    for (var k = -r; k <= r; k++) { let w = lp_w(k, u.luma_bw, u.ring); acc += yiq[idx(n + k, y)].x * w; ws += w; }
    yv = acc / ws;
  }
  let ri = lp_r(u.i_bw, 0.0); let rq = lp_r(u.q_bw, 0.0);
  var ia = 0.0; var iw = 0.0; var qa = 0.0; var qw = 0.0;
  for (var k = -ri; k <= ri; k++) { let w = lp_w(k, u.i_bw, 0.0); ia += yiq[idx(n + k, y)].y * w; iw += w; }
  for (var k = -rq; k <= rq; k++) { let w = lp_w(k, u.q_bw, 0.0); qa += yiq[idx(n + k, y)].z * w; qw += w; }
  let p = phi(n, y);
  let chroma = (ia / iw) * cos(p) + (qa / qw) * sin(p);
  var nz = 0.0;
  if (u.noise > 0.0) {
    let f = u32(u.frame);
    nz = (hash3(u32(n), u32(y), f) + hash3(u32(n) + 7919u, u32(y), f) - 1.0) * u.noise * 0.2;
  }
  comp[idx(n, y)] = vec2f(yv + chroma + nz, yv + nz);
}`;

const SEPARATE = /* wgsl */ `${COMMON}
@group(0) @binding(1) var<storage, read> comp: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> sep: array<vec2f>;

// Notch decoder: a 9-tap band-pass at 4 × fsc, response
// ((1 - cos(4πf/FS)) / 2)², exactly 0 at DC and 1 at fsc. What it takes is
// chroma; luma keeps the rest, with a true notch at fsc. Fine luma detail
// near fsc lands in chroma (rainbows); chroma edges leave dots in luma.
const NOTCH = array<f32, 5>(0.375, 0.0, -0.25, 0.0, 0.0625);
fn notch_at(n: i32, y: i32) -> f32 {
  var acc = 0.0;
  for (var k = -4; k <= 4; k++) { acc += NOTCH[abs(k)] * comp[idx(n + k, y)].x; }
  return acc;
}

// 1H comb: the subcarrier flips from line to line, so half the difference
// with the line above is chroma wherever the picture does not change
// vertically. Its low frequencies (vertical luma change) are given back.
fn comb_d(n: i32, y: i32) -> f32 {
  let yp = select(y - 1, y + 1, y == 0);
  return 0.5 * (comp[idx(n, y)].x - comp[idx(n, yp)].x);
}
fn comb_at(n: i32, y: i32) -> f32 {
  let r = lp_r(0.6, 0.0);
  var acc = 0.0; var ws = 0.0;
  for (var k = -r; k <= r; k++) { let w = lp_w(k, 0.6, 0.0); acc += comb_d(n + k, y) * w; ws += w; }
  return comb_d(n, y) - acc / ws;
}

@compute @workgroup_size(64, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let n = i32(id.x); let y = i32(id.y);
  if (n >= N() || y >= i32(u.h)) { return; }
  let c = comp[idx(n, y)];
  let mode = u32(u.decoder + 0.5);
  var chroma: f32;
  if (mode == 0u) { chroma = c.x - c.y; }
  else if (mode == 1u) { chroma = notch_at(n, y); }
  else { chroma = comb_at(n, y); }
  sep[idx(n, y)] = vec2f(c.x - chroma, chroma);
}`;

const DEMOD = /* wgsl */ `${COMMON}
@group(0) @binding(1) var<storage, read> sep: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> dem: array<vec4f>;

@compute @workgroup_size(64, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let n = i32(id.x); let y = i32(id.y);
  if (n >= N() || y >= i32(u.h)) { return; }
  let ri = lp_r(u.i_bw, 0.0); let rq = lp_r(u.q_bw, 0.0);
  var ia = 0.0; var iw = 0.0; var qa = 0.0; var qw = 0.0;
  for (var k = -ri; k <= ri; k++) {
    let w = lp_w(k, u.i_bw, 0.0);
    ia += 2.0 * sep[idx(n + k, y)].y * cos(phi(n + k, y)) * w; iw += w;
  }
  for (var k = -rq; k <= rq; k++) {
    let w = lp_w(k, u.q_bw, 0.0);
    qa += 2.0 * sep[idx(n + k, y)].y * sin(phi(n + k, y)) * w; qw += w;
  }
  var yv = sep[idx(n, y)].x;
  if (u.sharpen > 0.0) {
    let r = lp_r(1.2, 0.0);
    var acc = 0.0; var ws = 0.0;
    for (var k = -r; k <= r; k++) { let w = lp_w(k, 1.2, 0.0); acc += sep[idx(n + k, y)].x * w; ws += w; }
    yv += u.sharpen * 1.5 * (yv - acc / ws);
  }
  dem[idx(n, y)] = vec4f(yv, ia / iw, qa / qw, 0.0);
}`;

const OUTPUT = /* wgsl */ `${COMMON}
@group(0) @binding(1) var<storage, read> dem: array<vec4f>;
@group(0) @binding(2) var dst: texture_storage_2d<rgba16float, write>;

fn at(n: i32, y: i32) -> vec4f { return dem[idx(n, y)]; }

fn cubic(p0: vec4f, p1: vec4f, p2: vec4f, p3: vec4f, t: f32) -> vec4f {
  return p1 + 0.5 * t * (p2 - p0 + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + t * (3.0 * (p1 - p2) + p3 - p0)));
}

fn samp_at(p: f32, y: i32) -> vec4f {
  let i = i32(floor(p));
  return cubic(at(i - 1, y), at(i, y), at(i + 1, y), at(i + 2, y), p - floor(p));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (f32(id.x) >= u.w || f32(id.y) >= u.h) { return; }
  let y = i32(id.y);
  let p = (f32(id.x) + 0.5) * u.n / u.w - 0.5;
  let lum = samp_at(p, y).x;
  let iq = samp_at(p - u.delay, y).yz;
  let ch = cos(u.hue); let sh = sin(u.hue);
  let iq2 = vec2f(iq.x * ch - iq.y * sh, iq.x * sh + iq.y * ch) * u.sat;
  textureStore(dst, vec2i(id.xy), vec4f(to_rgb(vec3f(lum, iq2)), 1.0));
}`;

const DECODERS = { ideal: 0, notch: 1, comb: 2 };

// Builds the five pipelines once per device.
export function ntscPipelines(device) {
  const mk = (code) => device.createComputePipeline({ layout: "auto",
    compute: { module: device.createShaderModule({ code }), entryPoint: "main" } });
  return { resample: mk(RESAMPLE), transmit: mk(TRANSMIT), separate: mk(SEPARATE), demod: mk(DEMOD), output: mk(OUTPUT) };
}

// Records the stage into compute pass `cp`. `get(key, bytes)` returns a
// pooled storage buffer, `out` is the destination texture (same size as tex).
export function encodeNtsc(engine, cp, tex, out, look, frame) {
  const d = engine.device, P = engine.ntscPipes, W = tex.width, H = tex.height, N = ntscSamples(W, H);
  const buf = (key, stride) => engine._pooledBuffer(key, N * H * stride);
  const yiq = buf("ntsc.yiq", 16), comp = buf("ntsc.comp", 8), sep = buf("ntsc.sep", 8), dem = buf("ntsc.dem", 16);
  const ub = engine.ubuf.ntsc;
  d.queue.writeBuffer(ub, 0, new Float32Array([
    N, W, H, frame & 0xffff,
    look.lumaBw, look.chromaBw, look.chromaBw * 0.4 / 1.3, look.ringing,
    DECODERS[look.decoder] ?? 1, look.noise, look.sharpen, look.hue * Math.PI / 180,
    look.chromaDelay * FS_MHZ, look.saturation, 0, 0]));
  const lines = [Math.ceil(N / 64), H];
  const run = (pipe, entries, groups) => {
    cp.setPipeline(pipe);
    cp.setBindGroup(0, d.createBindGroup({ layout: pipe.getBindGroupLayout(0),
      entries: entries.map((r, i) => ({ binding: i, resource: r })) }));
    cp.dispatchWorkgroups(...groups);
  };
  const B = (b) => ({ buffer: b }), U = B(ub);
  run(P.resample, [U, tex.createView(), B(yiq)], lines);
  run(P.transmit, [U, B(yiq), B(comp)], lines);
  run(P.separate, [U, B(comp), B(sep)], lines);
  run(P.demod, [U, B(sep), B(dem)], lines);
  run(P.output, [U, B(dem), out.createView()], [Math.ceil(W / 8), Math.ceil(H / 8)]);
  return N;
}
