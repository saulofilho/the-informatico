// The digital stage: a camera's sensor and a video codec, ahead of the
// analog signal.
//
// Sensor (one pass, plus two for smear) at the capture size:
//   camera move (pan, zoom, swirl, shake) so a still has motion; ideal
//   (three chips), Bayer (one chip under an RGGB mosaic, bilinear demosaic:
//   zipper edges and false colour) or a 90s one-chip camcorder (colour from
//   two lines and three pixels: it smears down and fringes); low-light grain
//   added at the photosites; CCD smear down overexposed columns.
//
// Codec, DCT: 16 × 16 macroblocks with integer motion vectors found by a
// coarse-to-fine search; 8 × 8 DCT of Y and of Cb, Cr at the chosen subsampling,
// quantized by the JPEG tables (Annex K) scaled by quality and, under a
// bitrate cap, by a rate controller that lives on the GPU; keyframes every
// N frames, predicted frames in between.
//
// The encoder and the decoder keep their own reference pictures. They agree
// until something gets lost on the way: a lost run of macroblocks (green on a
// keyframe, stale pixels after it, and the damage rides the motion vectors
// until the next keyframe) or a dropped keyframe (datamosh: the decoder keeps
// moving old pixels with vectors meant for new ones).
//
// Codec, Video 1: 4 × 4 blocks of one or two 15-bit colours split by
// brightness; blocks close to the last picture are skipped.
//
// Recompressions: each extra pass re-encodes the output as a keyframe with
// its block grid shifted 3 px.
//
// Time: the codec is a chain from frame to frame. Rendering the frame after
// the last one predicts from it; the same frame again shows the cached
// result; anything else (a seek, a loop, a changed setting) starts a new
// chain with a keyframe, as a player does after a seek. A still replays the
// frames it skipped (up to 4), so its chain does not depend on the speed of
// the preview.

// JPEG Annex K quantization tables, row-major.
const QL = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
  18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99];
const QC = [17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99,
  ...Array(32).fill(99)];

export const SUBSAMPLING = { "4:4:4": [1, 1], "4:2:2": [2, 1], "4:2:0": [2, 2], "4:1:1": [4, 1] };
export const MAX_REPLAY = 4;

// JPEG's quality → table scale (in units of 1, not 1/100).
export function qualityScale(q) { return (q < 50 ? 5000 / q : 200 - 2 * q) / 100; }

const HASH = /* wgsl */ `
fn hash3(a: u32, b: u32, c: u32) -> f32 {
  var v = vec3u(a, b, c) * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v ^= v >> vec3u(16u);
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return f32(v.x) / 4294967296.0;
}
fn hi(a: i32, b: i32, c: i32) -> f32 { return hash3(bitcast<u32>(a), bitcast<u32>(b), bitcast<u32>(c)); }`;

// ---------------- sensor ----------------
const SENSOR = /* wgsl */ `${HASH}
struct SensU {
  w: f32, h: f32, a: f32, b: f32,
  c: f32, d: f32, tx: f32, ty: f32,
  swirl: f32, stype: f32, noise: f32, frame: f32,
}
@group(0) @binding(0) var<uniform> u: SensU;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var dst: texture_storage_2d<rgba16float, write>;

fn texel(x: i32, y: i32) -> vec3f { return textureLoad(src, vec2i(clamp(x, 0, i32(u.w) - 1), clamp(y, 0, i32(u.h) - 1)), 0).rgb; }
fn samp(p: vec2f) -> vec3f {
  let q = p - 0.5; let i = vec2i(floor(q)); let f = q - floor(q);
  return mix(mix(texel(i.x, i.y), texel(i.x + 1, i.y), f.x), mix(texel(i.x, i.y + 1), texel(i.x + 1, i.y + 1), f.x), f.y);
}
// the scene as the moved camera sees it at pixel (x, y)
fn moved(x: i32, y: i32) -> vec3f {
  let ctr = vec2f(u.w, u.h) * 0.5;
  var q = vec2f(f32(x) + 0.5, f32(y) + 0.5) - ctr;
  q = vec2f(u.a * q.x + u.b * q.y, u.c * q.x + u.d * q.y) + vec2f(u.tx, u.ty);
  if (u.swirl != 0.0) {
    let r = length(q) / (0.5 * min(u.w, u.h));
    let an = u.swirl * pow(max(0.0, 1.0 - r), 2.0);
    q = vec2f(q.x * cos(an) - q.y * sin(an), q.x * sin(an) + q.y * cos(an));
  }
  return samp(q + ctr);
}
fn gauss(x: i32, y: i32, k: i32) -> f32 {
  let f = i32(u.frame);
  return (hi(x, y, f * 8 + k) + hi(x, y, f * 8 + k + 3) + hi(x, y, f * 8 + k + 5) - 1.5) * 2.0;
}
fn lum(c: vec3f) -> f32 { return dot(c, vec3f(0.299, 0.587, 0.114)); }
// Bayer RGGB: which channel the photosite at (x, y) sees
fn site(x: i32, y: i32) -> i32 { return select(select(1, 2, (x & 1) == 1), select(0, 1, (x & 1) == 1), (y & 1) == 0); }
fn raw(x: i32, y: i32) -> f32 {
  let c = moved(x, y); let s = site(x, y);
  var v = c[s];
  if (u.noise > 0.0) { v += gauss(x, y, 0) * u.noise * 0.09 * (1.0 - 0.6 * v); }
  return v;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let x = i32(id.x); let y = i32(id.y);
  if (f32(x) >= u.w || f32(y) >= u.h) { return; }
  var c: vec3f;
  let st = i32(u.stype + 0.5);
  if (st == 1) {
    // bilinear demosaic: each channel averaged over its own sites in 3 × 3
    var acc = vec3f(0.0); var n = vec3f(0.0);
    for (var j = -1; j <= 1; j++) { for (var i = -1; i <= 1; i++) {
      let s = site(x + i, y + j); let v = raw(x + i, y + j);
      acc[s] += v; n[s] += 1.0;
    } }
    c = acc / max(n, vec3f(1.0));
  } else {
    c = moved(x, y);
    if (st == 2) {
      // colour from this line and the one above, three pixels wide, half a pixel late
      var a = vec3f(0.0);
      for (var j = -1; j <= 0; j++) { for (var i = -1; i <= 1; i++) { a += moved(x + i, y + j) * select(0.5, 1.0, i == 0); } }
      a /= 4.0;
      let a2 = mix(a, moved(x + 1, y), 0.25);
      c = c + (a2 - vec3f(lum(a2))) - (c - vec3f(lum(c)));
    }
    if (u.noise > 0.0) {
      let l = lum(c);
      c += vec3f(gauss(x, y, 0)) * u.noise * 0.08 * (1.0 - 0.6 * l);
      c += vec3f(gauss(x, y, 1), gauss(x, y, 2), gauss(x, y, 4)) * u.noise * 0.04;
    }
  }
  textureStore(dst, vec2i(id.xy), vec4f(clamp(c, vec3f(0.0), vec3f(1.0)), 1.0));
}`;

// CCD smear: per column, how much is overexposed; then add it down the column.
const SMEAR_SUM = /* wgsl */ `
struct SmU { w: f32, h: f32, smear: f32, pad: f32 }
@group(0) @binding(0) var<uniform> u: SmU;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> cols: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (f32(id.x) >= u.w) { return; }
  var s = 0.0;
  for (var y = 0; y < i32(u.h); y++) {
    let c = textureLoad(src, vec2i(i32(id.x), y), 0).rgb;
    s += max(0.0, dot(c, vec3f(0.299, 0.587, 0.114)) - 0.95) * 20.0;   // only what clips
  }
  cols[id.x] = s / u.h;
}`;
const SMEAR_ADD = /* wgsl */ `
struct SmU { w: f32, h: f32, smear: f32, pad: f32 }
@group(0) @binding(0) var<uniform> u: SmU;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> cols: array<f32>;
@group(0) @binding(3) var dst: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (f32(id.x) >= u.w || f32(id.y) >= u.h) { return; }
  let x = i32(id.x);
  let s = cols[x] + 0.35 * (cols[max(x - 1, 0)] + cols[min(x + 1, i32(u.w) - 1)]);
  let c = textureLoad(src, vec2i(id.xy), 0).rgb + u.smear * 4.0 * s * vec3f(1.0, 0.96, 0.9);
  textureStore(dst, vec2i(id.xy), vec4f(min(c, vec3f(1.0)), 1.0));
}`;

// ---------------- DCT codec ----------------
const DIG_COMMON = /* wgsl */ `${HASH}
struct DigU {
  w: f32, h: f32, pw: f32, ph: f32,
  sx: f32, sy: f32, frame: f32, intra: f32,
  dropped: f32, loss: f32, range: f32, qbase: f32,
  regen: f32, off: f32, tgt: f32, pad0: f32,
}
struct Rate { scale: f32, bits: atomic<u32>, lastbits: u32, frames: u32 }
fn mbw() -> i32 { return (i32(u.w) + 15) / 16; }
fn ycc(c: vec3f) -> vec3f { // 0..1 RGB → Y 0..255, Cb Cr centred
  let r = c * 255.0;
  return vec3f(dot(r, vec3f(0.299, 0.587, 0.114)), dot(r, vec3f(-0.168736, -0.331264, 0.5)), dot(r, vec3f(0.5, -0.418688, -0.081312)));
}
fn rgb(y: vec3f) -> vec3f {
  return clamp(vec3f(y.x + 1.402 * y.z, y.x - 0.344136 * y.y - 0.714136 * y.z, y.x + 1.772 * y.y) / 255.0, vec3f(0.0), vec3f(1.0));
}
// lost: the packet (a run of 8 macroblocks) carrying this macroblock never arrived
fn lost_mb(mb: i32) -> bool {
  if (u.loss <= 0.0 || u.regen > 0.5) { return false; }
  return hi(mb / 8, i32(u.frame), 99) < u.loss * 0.25;
}`;

// one thread per macroblock: the motion vector, coarse-to-fine search on luma
const MOTION = /* wgsl */ `${DIG_COMMON}
@group(0) @binding(0) var<uniform> u: DigU;
@group(0) @binding(1) var cur: texture_2d<f32>;
@group(0) @binding(2) var refT: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> mv: array<vec2i>;
fn L(t: texture_2d<f32>, x: i32, y: i32) -> f32 {
  return dot(textureLoad(t, vec2i(clamp(x, 0, i32(u.w) - 1), clamp(y, 0, i32(u.h) - 1)), 0).rgb, vec3f(0.299, 0.587, 0.114)) * 255.0;
}
// sum of absolute differences on every second pixel, plus the vector's cost
fn cost(mx: i32, my: i32, dx: i32, dy: i32) -> f32 {
  var s = 0.0;
  for (var j = 0; j < 16; j += 2) { for (var i = 0; i < 16; i += 2) {
    let x = mx * 16 + i; let y = my * 16 + j;
    s += abs(L(cur, x, y) - L(refT, x + dx, y + dy));
  } }
  return s + 4.0 * f32(abs(dx) + abs(dy));   // a short vector costs fewer bits
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let mx = i32(id.x); let my = i32(id.y);
  if (mx >= mbw() || my >= (i32(u.h) + 15) / 16) { return; }
  let R = i32(u.range);
  var best = vec2i(0); var bs = 1e30;
  if (u.intra < 0.5 && R > 0) {
    // coarse: every second vector; fine: the 8 around the best
    for (var dy = -R; dy <= R; dy += 2) { for (var dx = -R; dx <= R; dx += 2) {
      let s = cost(mx, my, dx, dy);
      if (s < bs) { bs = s; best = vec2i(dx, dy); }
    } }
    let c = best;
    for (var dy = -1; dy <= 1; dy++) { for (var dx = -1; dx <= 1; dx++) {
      let v = c + vec2i(dx, dy);
      if ((dx != 0 || dy != 0) && abs(v.x) <= R && abs(v.y) <= R) {
        let s = cost(mx, my, v.x, v.y);
        if (s < bs) { bs = s; best = v; }
      }
    } }
  }
  mv[my * mbw() + mx] = best;
}`;

// one thread per 8 × 8 block of a plane (id.z: 0 Y, 1 Cb, 2 Cr)
const DCT = /* wgsl */ `${DIG_COMMON}
@group(0) @binding(0) var<uniform> u: DigU;
@group(0) @binding(1) var cur: texture_2d<f32>;
@group(0) @binding(2) var refT: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> mv: array<vec2i>;
@group(0) @binding(4) var<storage, read_write> res: array<f32>;
@group(0) @binding(5) var<storage, read_write> rate: Rate;
const QL = array<f32, 64>(${QL.join(", ")});
const QC = array<f32, 64>(${QC.join(", ")});
const PI: f32 = 3.14159265;

fn C(t: texture_2d<f32>, x: i32, y: i32) -> vec3f {
  return ycc(textureLoad(t, vec2i(clamp(x, 0, i32(u.w) - 1), clamp(y, 0, i32(u.h) - 1)), 0).rgb);
}
fn mvat(x: i32, y: i32) -> vec2i {
  if (u.intra > 0.5) { return vec2i(0); }
  let cx = clamp(x, 0, i32(u.w) - 1); let cy = clamp(y, 0, i32(u.h) - 1);
  return mv[(cy / 16) * mbw() + cx / 16];
}
// the value to code at image pixel (x, y) of a plane: the picture, minus the
// prediction on a predicted frame (keyframes are level-shifted by 128)
fn val(x: i32, y: i32, plane: i32) -> f32 {
  let v = C(cur, x, y);
  if (u.intra > 0.5) { return select(v[plane], v.x - 128.0, plane == 0); }
  let m = mvat(x, y);
  return v[plane] - C(refT, x + m.x, y + m.y)[plane];
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let plane = i32(id.z);
  let sx = select(1, i32(u.sx), plane > 0); let sy = select(1, i32(u.sy), plane > 0);
  let ppw = i32(u.pw) / sx; let pph = i32(u.ph) / sy;
  let bx = i32(id.x); let by = i32(id.y);
  if (bx * 8 >= ppw || by * 8 >= pph) { return; }
  let off = i32(u.off);
  var f: array<f32, 64>;
  for (var v = 0; v < 8; v++) { for (var k = 0; k < 8; k++) {
    // plane pixel → image pixels it covers (the shifted grid of a recompression)
    let X = (bx * 8 + k) * sx - off; let Y = (by * 8 + v) * sy - off;
    var a = 0.0;
    for (var j = 0; j < sy; j++) { for (var i = 0; i < sx; i++) { a += val(X + i, Y + j, plane); } }
    f[v * 8 + k] = a / f32(sx * sy);
  } }
  // forward DCT, rows then columns
  var cs: array<f32, 64>;
  for (var k = 0; k < 8; k++) { for (var n = 0; n < 8; n++) { cs[k * 8 + n] = cos((2.0 * f32(n) + 1.0) * f32(k) * PI / 16.0) * select(0.5, 0.353553, k == 0); } }
  var t: array<f32, 64>;
  for (var v = 0; v < 8; v++) { for (var k = 0; k < 8; k++) { var s = 0.0; for (var n = 0; n < 8; n++) { s += cs[k * 8 + n] * f[v * 8 + n]; } t[v * 8 + k] = s; } }
  var F: array<f32, 64>;
  for (var l = 0; l < 8; l++) { for (var k = 0; k < 8; k++) { var s = 0.0; for (var n = 0; n < 8; n++) { s += cs[l * 8 + n] * t[n * 8 + k]; } F[l * 8 + k] = s; } }
  // quantize, count the bits it would take, dequantize
  var ql = QL; var qc = QC;
  let scale = select(1.0, rate.scale, u.tgt > 0.0 && u.regen < 0.5);
  // a block with nothing left costs (almost) nothing: the coded-block flag
  var bits = 0u;
  for (var i = 0; i < 64; i++) {
    let q = max(1.0, floor(select(ql[i], qc[i], plane > 0) * u.qbase + 0.5)) * scale;
    let lv = round(F[i] / q);
    if (lv != 0.0) { bits += 3u + 2u * u32(ceil(log2(abs(lv) + 1.0))); }
    F[i] = lv * q;
  }
  if (bits > 0u) { bits += 6u; }
  if (u.regen < 0.5) { atomicAdd(&rate.bits, bits); }
  // inverse DCT
  for (var v = 0; v < 8; v++) { for (var n = 0; n < 8; n++) { var s = 0.0; for (var k = 0; k < 8; k++) { s += cs[k * 8 + n] * F[v * 8 + k]; } t[v * 8 + n] = s; } }
  let base = select(0, i32(u.pw * u.ph) + (plane - 1) * ppw * pph, plane > 0);
  for (var m = 0; m < 8; m++) { for (var n = 0; n < 8; n++) {
    var s = 0.0; for (var l = 0; l < 8; l++) { s += cs[l * 8 + m] * t[l * 8 + n]; }
    res[base + (by * 8 + m) * ppw + bx * 8 + n] = s;
  } }
}`;

// per pixel: encoder's and decoder's new pictures
const RECON = /* wgsl */ `${DIG_COMMON}
@group(0) @binding(0) var<uniform> u: DigU;
@group(0) @binding(1) var refE: texture_2d<f32>;
@group(0) @binding(2) var refD: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> mv: array<vec2i>;
@group(0) @binding(4) var<storage, read> res: array<f32>;
@group(0) @binding(5) var outE: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var outD: texture_storage_2d<rgba16float, write>;
fn C(t: texture_2d<f32>, x: i32, y: i32) -> vec3f {
  return ycc(textureLoad(t, vec2i(clamp(x, 0, i32(u.w) - 1), clamp(y, 0, i32(u.h) - 1)), 0).rgb);
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let x = i32(id.x); let y = i32(id.y);
  if (f32(x) >= u.w || f32(y) >= u.h) { return; }
  let off = i32(u.off); let sx = i32(u.sx); let sy = i32(u.sy);
  let pw = i32(u.pw); let ph = i32(u.ph); let cw = pw / sx; let ch = ph / sy;
  let X = x + off; let Y = y + off;
  let r = vec3f(res[Y * pw + X], res[pw * ph + (Y / sy) * cw + X / sx], res[pw * ph + cw * ch + (Y / sy) * cw + X / sx]);
  let mb = (y / 16) * mbw() + x / 16;
  var m = vec2i(0);
  if (u.intra < 0.5) { m = mv[mb]; }
  let base = select(C(refE, x + m.x, y + m.y), vec3f(128.0, 0.0, 0.0), u.intra > 0.5);
  textureStore(outE, vec2i(id.xy), vec4f(rgb(base + r), 1.0));
  if (u.regen > 0.5) { return; }
  // what the decoder got
  var d: vec3f;
  if (u.dropped > 0.5) { d = textureLoad(refD, vec2i(id.xy), 0).rgb; }            // the frame never came
  else if (lost_mb(mb)) {
    if (u.intra > 0.5) { d = rgb(vec3f(0.0, -128.0, -128.0)); }                  // zeroed YCbCr: green
    else { d = textureLoad(refD, vec2i(id.xy), 0).rgb; }                           // concealed: last picture
  } else {
    let bd = select(C(refD, x + m.x, y + m.y), vec3f(128.0, 0.0, 0.0), u.intra > 0.5);
    d = rgb(bd + r);
  }
  textureStore(outD, vec2i(id.xy), vec4f(d, 1.0));
}`;

// one thread: the rate controller, after a frame's blocks are counted
const RATE = /* wgsl */ `${DIG_COMMON}
@group(0) @binding(0) var<uniform> u: DigU;
@group(0) @binding(1) var<storage, read_write> rate: Rate;
@compute @workgroup_size(1)
fn main() {
  let bits = atomicLoad(&rate.bits);
  rate.lastbits = bits; rate.frames += 1u;
  atomicStore(&rate.bits, 0u);
  if (u.tgt > 0.0) {
    let k = pow(max(f32(bits), 1.0) / u.tgt, 0.5);
    rate.scale = clamp(rate.scale * clamp(k, 0.75, 1.33), 0.25, 40.0);
  }
}`;

// ---------------- Video 1 ----------------
const VIDEO1 = /* wgsl */ `${DIG_COMMON}
@group(0) @binding(0) var<uniform> u: DigU;
@group(0) @binding(1) var cur: texture_2d<f32>;
@group(0) @binding(2) var refE: texture_2d<f32>;
@group(0) @binding(3) var refD: texture_2d<f32>;
@group(0) @binding(4) var outE: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var outD: texture_storage_2d<rgba16float, write>;
fn at(t: texture_2d<f32>, x: i32, y: i32) -> vec3f { return textureLoad(t, vec2i(clamp(x, 0, i32(u.w) - 1), clamp(y, 0, i32(u.h) - 1)), 0).rgb * 255.0; }
fn c555(c: vec3f) -> vec3f { let q = vec3u(clamp(round(c / 255.0 * 31.0), vec3f(0.0), vec3f(31.0))); return vec3f((q << vec3u(3u)) | (q >> vec3u(2u))) / 255.0; }
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let bx = i32(id.x); let by = i32(id.y);
  if (bx * 4 >= i32(u.w) || by * 4 >= i32(u.h)) { return; }
  // u.qbase carries quality 1..100 here
  let q = u.qbase;
  var ssd = 0.0; var mean = 0.0;
  for (var j = 0; j < 4; j++) { for (var i = 0; i < 4; i++) {
    let c = at(cur, bx * 4 + i, by * 4 + j); let e = c - at(refE, bx * 4 + i, by * 4 + j);
    ssd += dot(e, e); mean += dot(c, vec3f(0.299, 0.587, 0.114));
  } }
  mean /= 16.0;
  let skip = u.intra < 0.5 && ssd < pow(2.0 + (100.0 - q) * 0.35, 2.0) * 48.0;
  var hiC = vec3f(0.0); var loC = vec3f(0.0); var nh = 0.0; var nl = 0.0;
  for (var j = 0; j < 4; j++) { for (var i = 0; i < 4; i++) {
    let c = at(cur, bx * 4 + i, by * 4 + j);
    if (dot(c, vec3f(0.299, 0.587, 0.114)) >= mean) { hiC += c; nh += 1.0; } else { loC += c; nl += 1.0; }
  } }
  hiC = hiC / max(nh, 1.0); loC = select(hiC, loC / max(nl, 1.0), nl > 0.0);
  let one = max(max(abs(hiC.x - loC.x), abs(hiC.y - loC.y)), abs(hiC.z - loC.z)) < (100.0 - q) * 0.6;
  if (one) { let m = (hiC * nh + loC * nl) / 16.0; hiC = m; loC = m; }
  let H = c555(hiC); let Lo = c555(loC);
  let lost = lost_mb((by / 4) * ((i32(u.w) + 15) / 16) + bx / 4);
  for (var j = 0; j < 4; j++) { for (var i = 0; i < 4; i++) {
    let p = vec2i(bx * 4 + i, by * 4 + j);
    if (p.x >= i32(u.w) || p.y >= i32(u.h)) { continue; }
    let c = at(cur, p.x, p.y);
    let coded = select(Lo, H, dot(c, vec3f(0.299, 0.587, 0.114)) >= mean);
    let e = select(coded, textureLoad(refE, p, 0).rgb, skip);
    textureStore(outE, p, vec4f(e, 1.0));
    var d: vec3f;
    if (u.dropped > 0.5 || (lost && u.intra < 0.5) || skip) { d = textureLoad(refD, p, 0).rgb; }
    else if (lost) { d = vec3f(0.0); }
    else { d = coded; }
    textureStore(outD, p, vec4f(d, 1.0));
  } }
}`;

const mk = (device, code) => device.createComputePipeline({ layout: "auto",
  compute: { module: device.createShaderModule({ code }), entryPoint: "main" } });

// Where the camera points on frame f: an affine map of centred pixels, and swirl.
export function cameraMove(move, amount, f, w, h) {
  const out = { a: 1, b: 0, c: 0, d: 1, tx: 0, ty: 0, swirl: 0 };
  const A = amount, t = f / 30;
  if (move === "pan") {
    const z = 1 / (1 + 0.5 * A), tri = 2 * Math.abs((t / 4) % 2 - 1) - 1;   // back and forth, 4 s each way
    Object.assign(out, { a: z, d: z, tx: tri * w * 0.25 * A });
  } else if (move === "zoom") {
    const z = 1 / (1 + A * (0.5 - 0.5 * Math.cos(t * Math.PI / 3)));
    Object.assign(out, { a: z, d: z });
  } else if (move === "swirl") {
    out.swirl = A * 2.5 * Math.sin(t * Math.PI / 4);
  } else if (move === "shake") {
    const n = (k) => Math.sin(t * 7.3 + k) * 0.6 + Math.sin(t * 13.1 + 2 * k) * 0.4;
    const z = 1 / (1 + 0.12 * A), r = n(5) * 0.02 * A;
    Object.assign(out, { a: z * Math.cos(r), b: -z * Math.sin(r), c: z * Math.sin(r), d: z * Math.cos(r), tx: n(1) * w * 0.03 * A, ty: n(3) * h * 0.03 * A });
  }
  return out;
}

export class DigitalStage {
  constructor(engine) {
    const d = (this.device = engine.device);
    this.engine = engine;
    this.p = { sensor: mk(d, SENSOR), smearSum: mk(d, SMEAR_SUM), smearAdd: mk(d, SMEAR_ADD), motion: mk(d, MOTION),
      dct: mk(d, DCT), recon: mk(d, RECON), rate: mk(d, RATE), video1: mk(d, VIDEO1) };
    this.ubs = [];      // a uniform buffer per dispatch group, reused frame to frame
    this.state = null;  // { key, frame, out }
    this.rate = d.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.downU = d.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.tex = {};
    this.lastSteps = [];
  }

  _ub(i, size = 64) { // every uniform here fits in 64 bytes
    if (!this.ubs[i]) this.ubs[i] = this.device.createBuffer({ size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    return this.ubs[i];
  }
  _t(key, w, h) {
    const t = this.tex[key];
    if (t && t.width === w && t.height === h) return t;
    t?.destroy();
    return (this.tex[key] = this.engine._tex(w, h));
  }
  _buf(key, bytes, extra = 0) {
    const b = this.tex[key];
    if (b && b.size === bytes) return b;
    b?.destroy();
    return (this.tex[key] = this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | extra }));
  }
  _run(cp, pipe, entries, groups) {
    cp.setPipeline(pipe);
    cp.setBindGroup(0, this.device.createBindGroup({ layout: pipe.getBindGroupLayout(0),
      entries: entries.map((r, i) => ({ binding: i, resource: r.createView ? r.createView() : (r.buffer ? r : { buffer: r }) })) }));
    cp.dispatchWorkgroups(...groups);
  }

  // Records the stage into compute pass `cp`; returns the output texture.
  encode(cp, tex, v, frame, still, sourceId) {
    const e = this.engine, d = this.device;
    // capture size
    let W = tex.width, H = tex.height;
    if (v.width !== "source" && Number(v.width) < W) { const k = Number(v.width) / W; W = Number(v.width); H = Math.max(1, Math.round(H * k)); }
    let input = tex;
    if (W !== tex.width) {
      input = this._t("down", W, H);
      d.queue.writeBuffer(this.downU, 0, new Float32Array([tex.width, tex.height, W, H, 1, 0.6, 0, 0]));
      e._dispatch(cp, e.pipes.down, [tex.createView(), input.createView(), { buffer: this.downU }], W, H);
    }
    const key = JSON.stringify([v, W, H, tex.width, tex.height, sourceId]);
    const st = this.state;
    let steps, restart = false;
    if (st && st.key === key && frame === st.frame) { this.lastSteps = []; return st.out; }
    if (st && st.key === key && frame > st.frame && frame - st.frame <= MAX_REPLAY) {
      steps = still ? Array.from({ length: frame - st.frame }, (_, i) => st.frame + 1 + i) : [frame];
    } else { steps = [frame]; restart = true; }
    const prevFrame = restart ? null : st.frame;
    if (restart) { const init = new ArrayBuffer(16); new Float32Array(init, 0, 1)[0] = 1; d.queue.writeBuffer(this.rate, 0, init); }

    const [sx, sy] = SUBSAMPLING[v.chroma] ?? [2, 2];
    const pw = Math.ceil((W + 8) / 32) * 32, ph = Math.ceil((H + 8) / 16) * 16;
    const cw = pw / sx, chh = ph / sy;
    const resBuf = this._buf("res", (pw * ph + 2 * cw * chh) * 4);
    const mbW = Math.ceil(W / 16), mbH = Math.ceil(H / 16);
    const mvBuf = this._buf("mv", mbW * mbH * 8);
    const colBuf = this._buf("cols", W * 4);
    const cap = this._t("cap", W, H), capS = this._t("capS", W, H);
    for (const k of ["e0", "e1", "d0", "d1"]) this._t(k, W, H);
    let ui = 0;
    let last = prevFrame;
    let cur = this.state?.cur ?? 0;
    const qbase = qualityScale(v.quality);
    const target = v.bitrate > 0 ? v.bitrate * 1000 / 30 : 0;
    this.lastSteps = [];
    let out = null;

    for (const f of steps) {
      // sensor
      const m = cameraMove(v.move, v.moveAmount, f, W, H);
      const su = this._ub(ui++);
      d.queue.writeBuffer(su, 0, new Float32Array([W, H, m.a, m.b, m.c, m.d, m.tx, m.ty, m.swirl,
        { ideal: 0, bayer: 1, camcorder: 2 }[v.sensor] ?? 0, v.noise, f & 0xffff]));
      this._run(cp, this.p.sensor, [su, input, cap], [Math.ceil(W / 8), Math.ceil(H / 8)]);
      let picture = cap;
      if (v.smear > 0) {
        const mu = this._ub(ui++);
        d.queue.writeBuffer(mu, 0, new Float32Array([W, H, v.smear, 0]));
        this._run(cp, this.p.smearSum, [mu, cap, colBuf], [Math.ceil(W / 64)]);
        this._run(cp, this.p.smearAdd, [mu, cap, colBuf, capS], [Math.ceil(W / 8), Math.ceil(H / 8)]);
        picture = capS;
      }
      if (v.codec === "none") { out = picture; last = f; continue; }

      // keyframe? the first of a chain, or the GOP boundary was crossed
      const first = last === null;
      const boundary = !first && Math.floor(f / v.gop) !== Math.floor(last / v.gop);
      const intra = first || boundary;
      const dropped = !first && boundary && v.datamosh === "on";
      const nxt = 1 - cur;
      const refE = this.tex[`e${cur}`], refD = this.tex[`d${cur}`], outE = this.tex[`e${nxt}`], outD = this.tex[`d${nxt}`];
      const du = this._ub(ui++);
      d.queue.writeBuffer(du, 0, new Float32Array([W, H, pw, ph, sx, sy, f & 0xffff, intra ? 1 : 0,
        dropped ? 1 : 0, v.loss, v.range, v.codec === "video1" ? v.quality : qbase, 0, 0, target, 0]));
      if (v.codec === "video1") {
        this._run(cp, this.p.video1, [du, picture, refE, refD, outE, outD], [Math.ceil(W / 32), Math.ceil(H / 32)]);
      } else {
        this._run(cp, this.p.motion, [du, picture, refE, mvBuf], [Math.ceil(mbW / 8), Math.ceil(mbH / 8)]);
        this._run(cp, this.p.dct, [du, picture, refE, mvBuf, resBuf, { buffer: this.rate }], [Math.ceil(pw / 64), Math.ceil(ph / 64), 3]);
        this._run(cp, this.p.recon, [du, refE, refD, mvBuf, resBuf, outE, outD], [Math.ceil(W / 8), Math.ceil(H / 8)]);
        this._run(cp, this.p.rate, [du, { buffer: this.rate }], [1]);
      }
      this.lastSteps.push({ frame: f, intra, dropped });
      cur = nxt; last = f; out = outD;
    }

    // recompressions: keyframes again, the grid shifted 3 px each time
    const regens = v.codec === "none" ? 0 : Math.max(0, Math.round(v.generations) - 1);
    let gin = out;
    for (let g = 1; g <= regens; g++) {
      const gu = this._ub(ui++), gout = this._t(`g${g % 2}`, W, H);
      d.queue.writeBuffer(gu, 0, new Float32Array([W, H, pw, ph, sx, sy, frame & 0xffff, 1, 0, 0, 0, qbase, 1, (g * 3) % 8, 0, 0]));
      this._run(cp, this.p.dct, [gu, gin, gin, mvBuf, resBuf, { buffer: this.rate }], [Math.ceil(pw / 64), Math.ceil(ph / 64), 3]);
      this._run(cp, this.p.recon, [gu, gin, gin, mvBuf, resBuf, gout, this._t("gscratch", W, H)], [Math.ceil(W / 8), Math.ceil(H / 8)]);
      gin = gout;
    }
    // the cached result must survive the next chain step's writes
    let final = gin;
    if (regens > 0 || v.codec === "none") {
      const keep = this._t("keep", W, H);
      e._dispatch(cp, e.pipes.copy, [final.createView(), keep.createView()], W, H);
      final = keep;
    }
    this.state = { key, frame, out: final, cur };
    return final;
  }

  // Test hooks: motion vectors and rate state of the last step.
  async readVectors() { return new Int32Array(await this._read(this.tex.mv)); }
  async readRate() { const b = await this._read(this.rate); return { scale: new Float32Array(b, 0, 1)[0], lastbits: new Uint32Array(b, 8, 1)[0], frames: new Uint32Array(b, 12, 1)[0] }; }
  async _read(buf) {
    const d = this.device, r = d.createBuffer({ size: buf.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = d.createCommandEncoder(); enc.copyBufferToBuffer(buf, 0, r, 0, buf.size); d.queue.submit([enc.finish()]);
    await r.mapAsync(GPUMapMode.READ); const out = r.getMappedRange().slice(0); r.unmap(); r.destroy(); return out;
  }
}
