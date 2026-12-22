// The TV stage: the set's tuner and its sync circuits.
//
// One compute pass per pixel, in the picture's own pixels, with time in µs
// (52.6 µs of active line across the width; 63.5 µs per whole line, so the
// line blanking is 10.9 µs before it) and lines as field lines (240 visible
// from line 21 of 262.5). Rows are lines, as in the VCR.
//
//   sync   a field oscillator that rolls the picture past its lock range,
//          a line oscillator that shifts it inside the lock range and tears
//          it into diagonal bands past it; flagging at the top. A weak
//          signal narrows both lock ranges.
//   tuner  fine tuning (+: soft, colour fades; −: ringing, crawling
//          fringes, sound bars), a ghost, interference, snow and the
//          colour killer.
//   knobs  brightness and contrast.
//
// Anything that grows with time (roll, line slip, phases) is reduced on the
// CPU in double precision and sent as a phase.

export const LINE_US = 63.5, ACTIVE_US = 52.6, BLANK_US = 10.9, FIELD_LINES = 262.5;

// The lock ranges of the two oscillators, narrower on a weak signal.
export function lockRange(signal) { return 0.15 * (0.3 + 0.7 * signal); }

// Sync state for a frame: roll (field lines), line shift and slip (µs).
export function syncState(tv, frame) {
  const lock = lockRange(tv.signal), out = { roll: 0, rate: 0, shift: 0, slip: 0, phase: 0 };
  const v = tv.vhold, h = tv.hhold;
  if (Math.abs(v) >= lock) {
    out.rate = (Math.abs(v) - lock) * Math.sign(v) * 40;           // lines per frame
    out.roll = ((frame * out.rate) % FIELD_LINES + FIELD_LINES) % FIELD_LINES;
  }
  if (Math.abs(h) < lock) out.shift = h * 4;                       // µs, the picture moves sideways
  else {
    // µs per line, growing with the square: just past lock one break, at the end a dozen
    out.slip = 4 * (Math.abs(h) - lock) ** 2 * Math.sign(h);
    out.phase = ((frame * FIELD_LINES * out.slip) % LINE_US + LINE_US) % LINE_US;
  }
  return out;
}

const SHADER = /* wgsl */ `
const PI: f32 = 3.14159265;
struct TvU {
  w: f32, h: f32, frame: f32, signal: f32,
  tuning: f32, ghost: f32, gdelay: f32, interf: f32,
  roll: f32, shift: f32, slip: f32, hphase: f32,
  flag: f32, bright: f32, contrast: f32, kill: f32,
  iphase: f32, sphase: f32, pad0: f32, pad1: f32,
}
@group(0) @binding(0) var<uniform> u: TvU;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var dst: texture_storage_2d<rgba16float, write>;

fn hash3(a: u32, b: u32, c: u32) -> f32 {
  var v = vec3u(a, b, c) * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v ^= v >> vec3u(16u);
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return f32(v.x) / 4294967296.0;
}
fn hi(a: i32, b: i32, c: i32) -> f32 { return hash3(bitcast<u32>(a), bitcast<u32>(b), bitcast<u32>(c)); }
// value noise along a line: snow has about 4 MHz of bandwidth, whatever the width
fn vn(x: f32, row: i32, k: i32) -> f32 {
  let i = floor(x); let f = x - i;
  return mix(hi(i32(i), row, k), hi(i32(i) + 1, row, k), f * f * (3.0 - 2.0 * f));
}

fn to_yiq(c: vec3f) -> vec3f {
  return vec3f(dot(c, vec3f(0.299, 0.587, 0.114)), dot(c, vec3f(0.5959, -0.2746, -0.3213)), dot(c, vec3f(0.2115, -0.5227, 0.3112)));
}
fn to_rgb(c: vec3f) -> vec3f {
  return vec3f(c.x + 0.956 * c.y + 0.619 * c.z, c.x - 0.272 * c.y - 0.647 * c.z, c.x - 1.106 * c.y + 1.703 * c.z);
}

// The picture at x (pixels, fractional) on a row, linear between pixels.
fn pic(x: f32, row: i32) -> vec3f {
  if (x < -0.5 || x > u.w - 0.5) { return vec3f(0.0); }
  let xc = clamp(x, 0.0, u.w - 1.0);
  let i = i32(floor(xc)); let f = xc - floor(xc);
  let a = textureLoad(src, vec2i(i, row), 0).rgb;
  let b = textureLoad(src, vec2i(min(i + 1, i32(u.w) - 1), row), 0).rgb;
  return to_yiq(mix(a, b, f));
}

fn gw(k: f32, sg: f32) -> f32 { return exp(-0.5 * (k / sg) * (k / sg)); }
// Gaussian sigma in pixels for a -3 dB point at fc MHz
fn sig_px(fc: f32) -> f32 { return 0.8326 / (2.0 * PI * fc) * u.w / ${ACTIVE_US}; }

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (f32(id.x) >= u.w || f32(id.y) >= u.h) { return; }
  let ppu = u.w / ${ACTIVE_US};                 // pixels per µs
  let l = 21.0 + (f32(id.y) + 0.5) * 240.0 / u.h;

  // ---- vertical: which line of the field is drawn here ----
  var lr = l + u.roll;
  lr = lr - ${FIELD_LINES} * floor(lr / ${FIELD_LINES});
  if (lr < 21.0 || lr >= 261.0) {               // the vertical blanking bar
    textureStore(dst, vec2i(id.xy), vec4f(0.0, 0.0, 0.0, 1.0)); return;
  }
  let row = clamp(i32(round((lr - 21.0) * u.h / 240.0 - 0.5)), 0, i32(u.h) - 1);

  // ---- horizontal: where on the line, after the line oscillator ----
  var dx = u.shift;
  if (u.slip != 0.0) { dx += u.slip * lr + u.hphase; }
  dx += u.flag * 8.0 * exp(-(lr - 21.0) / 10.0);
  var t = ${BLANK_US} + (f32(id.x) + 0.5) / ppu - dx;   // µs since the line began
  t = t - ${LINE_US} * floor(t / ${LINE_US});
  if (t < ${BLANK_US}) {                         // line blanking: sync and burst
    textureStore(dst, vec2i(id.xy), vec4f(0.0, 0.0, 0.0, 1.0)); return;
  }
  let xs = (t - ${BLANK_US}) * ppu - 0.5;
  let tus = t - ${BLANK_US};

  // ---- tuner ----
  var c = pic(xs, row);
  let tu = u.tuning;
  if (tu > 0.0) {                                // soft and faded
    let sg = sig_px(4.2 - 3.4 * tu); let r = i32(ceil(3.0 * sg));
    if (r > 0) {
      var a = vec3f(0.0); var ws = 0.0;
      for (var k = -r; k <= r; k++) { let w = gw(f32(k), sg); a += pic(xs + f32(k), row) * w; ws += w; }
      c = a / ws;
    }
    c = vec3f(c.x, c.yz * (1.0 - tu));
  } else if (tu < 0.0) {                         // ringing, crawling fringes, sound bars
    let a = -tu;
    let sg = max(0.5, sig_px(1.5)); let r = i32(ceil(3.0 * sg));
    var lp = 0.0; var ws = 0.0;
    for (var k = -r; k <= r; k++) { let w = gw(f32(k), sg); lp += pic(xs + f32(k), row).x * w; ws += w; }
    let hp = c.x - lp / ws;
    c.x += a * 1.4 * hp;
    let ph = PI * 0.5 * floor(tus * 14.31818) + PI * f32((i32(lr) + i32(u.frame)) & 1);
    c = vec3f(c.x, c.yz * (1.0 + 0.4 * a) + a * 0.5 * hp * vec2f(cos(ph), sin(ph)));
    c.x += a * 0.08 * sin(2.0 * PI * (lr / ${FIELD_LINES} * 3.0 + u.sphase));
  }
  if (u.ghost > 0.0) { c = (c + u.ghost * pic(xs - u.gdelay * ppu, row)) / (1.0 + u.ghost); }
  if (u.interf > 0.0) {
    let beat = 0.6 + 0.4 * sin(lr * 0.05 + u.iphase * 6.0);
    c.x += u.interf * 0.15 * beat * sin(2.0 * PI * (tus * 1.7 + lr * 0.37 + u.iphase));
  }
  let snow = pow(1.0 - u.signal, 1.3);
  if (snow > 0.0) {
    let f = i32(u.frame);
    let sx = tus / 0.12;
    c.x = mix(c.x, vn(sx, row, f * 3) * 1.1 - 0.05, snow);
    c = vec3f(c.x, c.yz + snow * 0.3 * vec2f(vn(sx * 0.5, row, f * 3 + 1) - 0.5, vn(sx * 0.5, row, f * 3 + 2) - 0.5));
  }
  c = vec3f(c.x, c.yz * (1.0 - u.kill));

  // ---- knobs ----
  c = vec3f(c.x * u.contrast + u.bright, c.yz * u.contrast);
  textureStore(dst, vec2i(id.xy), vec4f(max(to_rgb(c), vec3f(0.0)), 1.0));
}`;

export function tvPipeline(device) {
  return device.createComputePipeline({ layout: "auto",
    compute: { module: device.createShaderModule({ code: SHADER }), entryPoint: "main" } });
}

function hashf(n) { let h = (n * 2654435761) >>> 0; h ^= h >>> 15; h = Math.imul(h, 2246822519) >>> 0; h ^= h >>> 13; return (h >>> 0) / 4294967296; }

// Records the stage into compute pass `cp`; returns the output texture.
export function encodeTv(engine, cp, tex, tv, frame) {
  const d = engine.device, W = tex.width, H = tex.height, s = syncState(tv, frame);
  // the colour killer switches off below ~0.3, flickering at the edge
  const sEff = tv.signal + 0.04 * (hashf(frame) - 0.5);
  const kill = Math.min(1, Math.max(0, (0.3 - sEff) / 0.1));
  const fract = (x) => x - Math.floor(x);
  d.queue.writeBuffer(engine.ubuf.tv, 0, new Float32Array([
    W, H, frame & 0xffff, tv.signal,
    tv.tuning, tv.ghost, tv.ghostDelay, tv.interference,
    s.roll, s.shift, s.slip, s.phase,
    tv.flagging * (0.75 + 0.25 * Math.sin(frame * 0.9)), tv.brightness, tv.contrast, kill,
    fract(frame * 0.21), fract(frame * 0.15), 0, 0]));
  const out = engine._pooled("tv", W, H);
  engine._dispatch(cp, engine.tvPipe, [{ buffer: engine.ubuf.tv }, tex.createView(), out.createView()], W, H);
  return out;
}
