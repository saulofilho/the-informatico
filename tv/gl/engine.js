// The WebGPU engine: source -> crop -> stages -> screen.
//
// Colour: textures hold gamma-encoded values (what a camera and an NTSC
// signal carry), not linear light. The canvas is a non-sRGB format, so values
// reach the screen unchanged. Stages that need light (the CRT's beam, mask
// and glow) decode to linear inside their shader and encode again.
//
// Textures:
//   srcTex      rgba8unorm   the source as decoded, at its own size
//   orig        rgba16float  the cropped source: input of the chain and the
//                            right half of the compare split
//   pool[key]   rgba16float  stage outputs, sized per stage
//   crt.out[2]  rgba16float  the tube at screen size; the other one is the
//                            previous frame, for phosphor persistence
//
// Determinism: the engine never draws a random number of its own. Stages
// get `frame` (an integer the app sets) and seed their noise from it, so the
// same look, source and frame give the same pixels.

import { cropRect, fitRect, downscaleSize, crtScale } from "./geometry.js";
import { isHealthy, isIdle } from "./look.js";
import { ntscPipelines, encodeNtsc } from "./ntsc.js";
import { vcrPipelines, encodeVcr } from "./vcr.js";
import { tvPipeline, encodeTv } from "./tv.js";
import { DigitalStage } from "./digital.js";

const GAMMA = /* wgsl */ `
fn dec(c: vec3f) -> vec3f { return pow(max(c, vec3f(0.0)), vec3f(2.2)); }
fn enc(c: vec3f) -> vec3f { return pow(max(c, vec3f(0.0)), vec3f(1.0 / 2.2)); }`;

const CROP_WGSL = /* wgsl */ `
struct CropU { src_size: vec2f, out_size: vec2f, origin: vec2f, extent: vec2f }
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var dst: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<uniform> u: CropU;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (f32(id.x) >= u.out_size.x || f32(id.y) >= u.out_size.y) { return; }
  let uv = u.origin + (vec2f(id.xy) + 0.5) / u.out_size * u.extent;
  let c = textureSampleLevel(src, samp, uv, 0.0);
  textureStore(dst, vec2i(id.xy), vec4f(c.rgb, 1.0));
}`;

// The identity stage: used by the tests to exercise the ping-pong chain.
const COPY_WGSL = /* wgsl */ `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let s = textureDimensions(dst);
  if (id.x >= s.x || id.y >= s.y) { return; }
  textureStore(dst, vec2i(id.xy), textureLoad(src, vec2i(id.xy), 0));
}`;

// Downscale. Chunky: the exact area average of each output pixel's footprint
// (hard block edges). Smooth: a Gaussian prefilter, sigma = 0.6 output
// pixels, which removes detail above the new Nyquist limit before sampling,
// so fine stripes fade instead of aliasing and video stays steady.
const DOWNSCALE_WGSL = /* wgsl */ `
struct DownU { in_size: vec2f, out_size: vec2f, mode: f32, sigma: f32, pad: vec2f }
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> u: DownU;

fn px(p: vec2i) -> vec3f {
  return textureLoad(src, clamp(p, vec2i(0), vec2i(u.in_size) - 1), 0).rgb;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (f32(id.x) >= u.out_size.x || f32(id.y) >= u.out_size.y) { return; }
  let scale = u.in_size / u.out_size;
  var acc = vec3f(0.0);
  var ws = 0.0;
  if (u.mode < 0.5) {
    let a = vec2f(id.xy) * scale;
    let b = a + scale;
    let i0 = vec2i(floor(a));
    let i1 = vec2i(ceil(b));
    for (var y = i0.y; y < i1.y; y++) {
      let wy = min(b.y, f32(y + 1)) - max(a.y, f32(y));
      for (var x = i0.x; x < i1.x; x++) {
        let w = wy * (min(b.x, f32(x + 1)) - max(a.x, f32(x)));
        acc += px(vec2i(x, y)) * w;
        ws += w;
      }
    }
  } else {
    let c = (vec2f(id.xy) + 0.5) * scale;
    let sig = max(u.sigma * scale, vec2f(0.3));
    let r = vec2i(ceil(3.0 * sig));
    let ci = vec2i(floor(c));
    for (var y = ci.y - r.y; y <= ci.y + r.y; y++) {
      let dy = (f32(y) + 0.5 - c.y) / sig.y;
      let wy = exp(-0.5 * dy * dy);
      for (var x = ci.x - r.x; x <= ci.x + r.x; x++) {
        let dx = (f32(x) + 0.5 - c.x) / sig.x;
        let w = wy * exp(-0.5 * dx * dx);
        acc += px(vec2i(x, y)) * w;
        ws += w;
      }
    }
  }
  textureStore(dst, vec2i(id.xy), vec4f(acc / ws, 1.0));
}`;

// Separable Gaussian in linear light, for the CRT's glow (halation).
const BLUR_WGSL = /* wgsl */ `
${GAMMA}
struct BlurU { size: vec2f, dir: vec2f, sigma: f32, decode: f32, pad: vec2f }
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> u: BlurU;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (f32(id.x) >= u.size.x || f32(id.y) >= u.size.y) { return; }
  let r = i32(ceil(3.0 * u.sigma));
  let d = vec2i(u.dir);
  var acc = vec3f(0.0);
  var ws = 0.0;
  for (var i = -r; i <= r; i++) {
    let p = clamp(vec2i(id.xy) + d * i, vec2i(0), vec2i(u.size) - 1);
    var c = textureLoad(src, p, 0).rgb;
    if (u.decode > 0.5) { c = dec(c); }
    let t = f32(i) / u.sigma;
    let w = exp(-0.5 * t * t);
    acc += c * w;
    ws += w;
  }
  textureStore(dst, vec2i(id.xy), vec4f(acc / ws, 1.0));
}`;

// The tube. For each screen pixel: bend through the glass (curvature), find
// the two nearest scanlines, light them with a beam whose width grows with
// brightness, spread it sideways (softness, convergence), filter through the
// phosphor mask, add the glow, darken the edges, keep some of the last frame
// (persistence). With every parameter healthy it is a nearest-neighbour
// upscale, so the picture is untouched (tested).
const CRT_WGSL = /* wgsl */ `
${GAMMA}
struct CrtU {
  in_size: vec2f, out_size: vec2f,
  scan: f32, bloom: f32, soft: f32, mask_type: f32,
  mask: f32, glow: f32, conv: f32, curve: f32,
  vignette: f32, persist: f32, gain: f32, has_prev: f32,
}
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var glow_tex: texture_2d<f32>;
@group(0) @binding(2) var prev: texture_2d<f32>;
@group(0) @binding(3) var dst: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<uniform> u: CrtU;
@group(0) @binding(5) var samp: sampler;

fn texel(p: vec2i) -> vec3f {
  return dec(textureLoad(src, clamp(p, vec2i(0), vec2i(u.in_size) - 1), 0).rgb);
}

fn hline(line: i32, x: f32) -> vec3f {
  if (u.soft < 0.001) { return texel(vec2i(i32(floor(x)), line)); }
  let sig = mix(0.15, 0.9, u.soft);
  let xi = i32(floor(x));
  var acc = vec3f(0.0);
  var ws = 0.0;
  for (var i = -2; i <= 2; i++) {
    let p = xi + i;
    let d = (f32(p) + 0.5 - x) / sig;
    let w = exp(-0.5 * d * d);
    acc += texel(vec2i(p, line)) * w;
    ws += w;
  }
  return acc / ws;
}

fn line_color(line: i32, x: f32) -> vec3f {
  if (u.conv < 0.001) { return hline(line, x); }
  return vec3f(hline(line, x - u.conv).r, hline(line, x).g, hline(line, x + u.conv).b);
}

fn beam(c: vec3f, d: f32) -> f32 {
  let lum = dot(c, vec3f(0.299, 0.587, 0.114));
  let sig = mix(0.25, 0.5, u.bloom * sqrt(clamp(lum, 0.0, 1.0)));
  let t = d / sig;
  return exp(-0.5 * t * t);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (f32(id.x) >= u.out_size.x || f32(id.y) >= u.out_size.y) { return; }
  var uv = (vec2f(id.xy) + 0.5) / u.out_size;
  var cc = uv * 2.0 - 1.0;
  var edge = 1.0;
  if (u.curve > 0.0) {
    let k = u.curve * vec2f(0.11, 0.15);
    cc = cc * (1.0 + k * cc.yx * cc.yx);
    let rc = 0.03 + 0.06 * u.curve;
    let q = abs(cc) - (1.0 - rc);
    let sd = length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0) - rc;
    edge = clamp(0.5 - sd * min(u.out_size.x, u.out_size.y) * 0.5, 0.0, 1.0);
    uv = cc * 0.5 + 0.5;
  }
  let pos = uv * u.in_size;
  let x = pos.x;
  var col = line_color(i32(floor(pos.y)), x);
  if (u.scan > 0.0) {
    let yl = pos.y - 0.5;
    let l0 = i32(floor(yl));
    let f = yl - floor(yl);
    let a = line_color(l0, x);
    let b = line_color(l0 + 1, x);
    let lit = a * beam(a, f) + b * beam(b, 1.0 - f);
    col = mix(col, lit, u.scan);
  }
  let mt = u32(u.mask_type + 0.5);
  if (u.mask > 0.0 && mt > 0u) {
    let dark = 1.0 - u.mask;
    var m = vec3f(dark);
    var ch = id.x % 3u;
    if (mt == 3u) { ch = (id.x + (id.y % 2u) * 2u) % 3u; }
    m[ch] = 1.0;
    if (mt == 2u) {
      let triad = id.x / 3u;
      if (((id.y + (triad % 2u) * 2u) % 4u) == 0u) { m = vec3f(dark); }
    }
    col = col * m / ((1.0 + 2.0 * dark) / 3.0);
  }
  if (u.glow > 0.0) {
    col += u.glow * 0.8 * textureSampleLevel(glow_tex, samp, uv, 0.0).rgb;
  }
  if (u.vignette > 0.0) {
    col *= 1.0 - u.vignette * 0.65 * smoothstep(0.2, 1.7, dot(cc, cc));
  }
  col *= u.gain;
  if (u.persist > 0.0 && u.has_prev > 0.5) {
    col = max(col, dec(textureLoad(prev, vec2i(id.xy), 0).rgb) * u.persist);
  }
  col *= edge;
  textureStore(dst, vec2i(id.xy), vec4f(enc(clamp(col, vec3f(0.0), vec3f(1.0))), 1.0));
}`;

// Packs a texture into RGBA8 bytes for reading back (tests, scopes, export).
const PACK_WGSL = /* wgsl */ `
struct PackU { out_size: vec2u, in_size: vec2u }
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> outp: array<u32>;
@group(0) @binding(2) var<uniform> u: PackU;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= u.out_size.x || id.y >= u.out_size.y) { return; }
  let sp = vec2u((vec2f(id.xy) + 0.5) * vec2f(u.in_size) / vec2f(u.out_size));
  let c = clamp(textureLoad(src, vec2i(min(sp, u.in_size - 1u)), 0), vec4f(0.0), vec4f(1.0));
  outp[id.y * u.out_size.x + id.x] = pack4x8unorm(vec4f(c.rgb, 1.0));
}`;

const PRESENT_WGSL = /* wgsl */ `
struct PresentU { rect: vec4f, bg: vec4f, split: f32, compare: f32, line: f32, pad: f32 }
@group(0) @binding(0) var fin: texture_2d<f32>;
@group(0) @binding(1) var orig: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<uniform> u: PresentU;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(p[i], 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let r = u.rect;
  if (pos.x < r.x || pos.y < r.y || pos.x >= r.z || pos.y >= r.w) { return u.bg; }
  let uv = (pos.xy - r.xy) / (r.zw - r.xy);
  let a = textureSampleLevel(fin, samp, uv, 0.0).rgb;
  let b = textureSampleLevel(orig, samp, uv, 0.0).rgb;
  if (u.compare > 0.5) {
    let sx = r.x + u.split * (r.z - r.x);
    if (abs(pos.x - sx) < u.line) { return vec4f(1.0, 1.0, 1.0, 1.0); }
    if (pos.x > sx) { return vec4f(b, 1.0); }
  }
  return vec4f(a, 1.0);
}`;

const MASKS = { none: 0, aperture: 1, slot: 2, shadow: 3 };

export class GpuUnavailable extends Error {}

export class Engine {
  static async create(canvas) {
    if (!navigator.gpu) throw new GpuUnavailable("This browser has no WebGPU.");
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new GpuUnavailable("WebGPU is present but no graphics adapter is available.");
    const device = await adapter.requestDevice();
    return new Engine(canvas, adapter, device);
  }

  constructor(canvas, adapter, device) {
    this.device = device;
    this.canvas = canvas;
    this.ctx = canvas.getContext("webgpu");
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.ctx.configure({ device, format: this.format, alphaMode: "opaque" });
    const info = adapter.info || {};
    this.gpuName = [info.vendor, info.architecture].filter(Boolean).join(" ") || "WebGPU";

    this.linear = device.createSampler({ magFilter: "linear", minFilter: "linear" });
    this.nearest = device.createSampler({ magFilter: "nearest", minFilter: "nearest" });

    const compute = (code) => device.createComputePipeline({
      layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
    });
    this.pipes = {
      crop: compute(CROP_WGSL), copy: compute(COPY_WGSL), down: compute(DOWNSCALE_WGSL),
      blur: compute(BLUR_WGSL), crt: compute(CRT_WGSL), pack: compute(PACK_WGSL),
    };
    this.ntscPipes = ntscPipelines(device);
    this.vcrPipes = vcrPipelines(device);
    this.tvPipe = tvPipeline(device);
    this.digital = new DigitalStage(this);
    this.sourceId = 0;
    this.buffers = {};
    const pm = device.createShaderModule({ code: PRESENT_WGSL });
    this.presentPipe = device.createRenderPipeline({
      layout: "auto",
      vertex: { module: pm, entryPoint: "vs" },
      fragment: { module: pm, entryPoint: "fs", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list" },
    });

    const ub = (size) => device.createBuffer({ size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.ubuf = { crop: ub(32), ntsc: ub(64), down: ub(32), blurX: ub(32), blurY: ub(32), crt: ub(64), present: ub(48), vcr: [ub(96), ub(96), ub(96)], tv: ub(80) };
    this.dummy = this._tex(1, 1);

    this.source = null;
    this.look = null;
    // crtScale: null = the preview's choice ("integer" when integer is on,
    // else "fit"); a number = that many screen pixels per source pixel.
    this.view = { compare: false, split: 0.5, background: [0, 0, 0], integer: false, margin: 0, crtScale: null };
    this.frame = 0;
    this.debugIdentityPasses = 0;
    this.srcTex = null;
    this.orig = null;
    this.pool = {};
    this.crtOut = [null, null];
    this.crtCur = 0;
    this.historyValid = false;
    this.signal = null; // the picture going into the tube
    this.final = null;
    this.outputSize = { w: 0, h: 0 }; // after crop
    this.signalSize = { w: 0, h: 0 }; // after downscale: the lines the tube sees
    this.screenSize = { w: 0, h: 0 }; // the final picture
    this.rect = null; // where the picture sits on the canvas, in device pixels
    this.rendered = 0;
    this.errors = [];
    device.addEventListener("uncapturederror", (e) => {
      this.errors.push(e.error.message);
      console.error("WebGPU:", e.error.message);
    });
    this.lost = device.lost;
  }

  setLook(look) { this.look = look; }

  setView(v) { Object.assign(this.view, v); }

  // keepHistory: a new picture of the same scene (tests of persistence).
  setSource(src, { keepHistory = false } = {}) {
    this.source = src;
    if (!keepHistory) { this.historyValid = false; this.sourceId++; }  // a new stream: the codec starts over
    if (src) this._upload(true);
  }

  _tex(w, h) {
    return this.device.createTexture({
      size: [w, h], format: "rgba16float",
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
  }

  _pooled(key, w, h) {
    const t = this.pool[key];
    if (t && t.width === w && t.height === h) return t;
    t?.destroy();
    return (this.pool[key] = this._tex(w, h));
  }

  _pooledBuffer(key, bytes) {
    const b = this.buffers[key];
    if (b && b.size === bytes) return b;
    b?.destroy();
    return (this.buffers[key] = this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE }));
  }

  _ensureSrcTex(w, h) {
    if (this.srcTex && this.srcTex.width === w && this.srcTex.height === h) return;
    this.srcTex?.destroy();
    this.srcTex = this.device.createTexture({
      size: [w, h], format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
  }

  // Copies the current picture of the source to srcTex. Stills are copied
  // once; video and camera on every render. Returns false if no frame yet.
  _upload(force = false) {
    const s = this.source, el = s.element;
    if (s.kind === "image" && !force && this.srcTex) return true;
    let w = s.width, h = s.height;
    if (s.kind !== "image") {
      if (el.readyState < 2 || !el.videoWidth) return false;
      w = el.videoWidth; h = el.videoHeight; s.width = w; s.height = h;
    }
    this._ensureSrcTex(w, h);
    this.device.queue.copyExternalImageToTexture({ source: el }, { texture: this.srcTex }, [w, h]);
    return true;
  }

  _dispatch(cp, pipe, entries, w, h) {
    cp.setPipeline(pipe);
    cp.setBindGroup(0, this.device.createBindGroup({ layout: pipe.getBindGroupLayout(0),
      entries: entries.map((r, i) => ({ binding: i, resource: r })) }));
    cp.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
  }

  // The chain, in signal order. Each step reads `tex` and returns its output.
  _chain(cp, tex) {
    const d = this.device, L = this.look;
    for (let i = 0; i < this.debugIdentityPasses; i++) {
      const out = this._pooled(`id${i % 2}`, tex.width, tex.height);
      this._dispatch(cp, this.pipes.copy, [tex.createView(), out.createView()], out.width, out.height);
      tex = out;
    }

    // Digital: skipped when idle (a perfect sensor, no move, full size, no codec).
    if (L.digital.on && !isIdle(L, "digital")) {
      tex = this.digital.encode(cp, tex, L.digital, this.frame, this.source?.kind === "image", this.sourceId);
    }

    // NTSC: skipped when healthy (an ideal link leaves the picture untouched).
    this.ntscSamples = 0;
    if (L.ntsc.on && !isHealthy(L, "ntsc")) {
      const out = this._pooled("ntsc", tex.width, tex.height);
      this.ntscSamples = encodeNtsc(this, cp, tex, out, L.ntsc, this.frame);
      tex = out;
    }

    if (L.downscale.on) {
      const s = downscaleSize(tex.width, tex.height, L.downscale.width);
      if (s.w !== tex.width || s.h !== tex.height) {
        const out = this._pooled("down", s.w, s.h);
        d.queue.writeBuffer(this.ubuf.down, 0, new Float32Array([tex.width, tex.height, s.w, s.h,
          L.downscale.mode === "chunky" ? 0 : 1, 0.6, 0, 0]));
        this._dispatch(cp, this.pipes.down, [tex.createView(), out.createView(), { buffer: this.ubuf.down }], s.w, s.h);
        tex = out;
      }
    }
    // VCR: skipped when idle (a lossless recorder and a perfect tape).
    if (L.vcr.on && !isIdle(L, "vcr")) tex = encodeVcr(this, cp, tex, L.vcr, this.frame);

    // TV: skipped when idle (a strong, well-tuned station, a set in good order).
    if (L.tv.on && !isIdle(L, "tv")) tex = encodeTv(this, cp, tex, L.tv, this.frame);

    this.signal = tex;
    this.signalSize = { w: tex.width, h: tex.height };

    if (L.crt.on) {
      const c = L.crt, W = tex.width, H = tex.height;
      const want = this.view.crtScale ?? (this.view.integer ? "integer" : "fit");
      const m = this.view.margin * 2;
      const s = crtScale(W, H, want, Math.max(1, this.canvas.width - m), Math.max(1, this.canvas.height - m));
      let glow = this.dummy;
      if (c.glow > 0) {
        const a = this._pooled("glowA", W, H), b = this._pooled("glowB", W, H);
        const sigma = Math.max(1.5, W / 120);
        d.queue.writeBuffer(this.ubuf.blurX, 0, new Float32Array([W, H, 1, 0, sigma, 1, 0, 0]));
        d.queue.writeBuffer(this.ubuf.blurY, 0, new Float32Array([W, H, 0, 1, sigma, 0, 0, 0]));
        this._dispatch(cp, this.pipes.blur, [tex.createView(), a.createView(), { buffer: this.ubuf.blurX }], W, H);
        this._dispatch(cp, this.pipes.blur, [a.createView(), b.createView(), { buffer: this.ubuf.blurY }], W, H);
        glow = b;
      }
      for (let i = 0; i < 2; i++) {
        const t = this.crtOut[i];
        if (!t || t.width !== s.w || t.height !== s.h) { t?.destroy(); this.crtOut[i] = this._tex(s.w, s.h); this.historyValid = false; }
      }
      const out = this.crtOut[this.crtCur], prev = this.crtOut[1 - this.crtCur];
      const hasPrev = this.historyValid && c.persistence > 0;
      d.queue.writeBuffer(this.ubuf.crt, 0, new Float32Array([
        W, H, s.w, s.h,
        c.scanlines, c.bloom, c.softness, MASKS[c.mask] ?? 0,
        c.maskStrength, c.glow, c.convergence, c.curvature,
        c.vignette, c.persistence, c.gain, hasPrev ? 1 : 0]));
      this._dispatch(cp, this.pipes.crt, [tex.createView(), glow.createView(), (hasPrev ? prev : this.dummy).createView(),
        out.createView(), { buffer: this.ubuf.crt }, this.linear], s.w, s.h);
      this.crtCur = 1 - this.crtCur;
      this.historyValid = true;
      tex = out;
    }
    return tex;
  }

  render() {
    const d = this.device, bg = this.view.background;
    const enc = d.createCommandEncoder();
    const ready = this.source && this.look && this._upload();
    if (ready) {
      const c = cropRect(this.srcTex.width, this.srcTex.height, this.look.crop.on ? this.look.crop : { aspect: "source", zoom: 1, x: 0.5, y: 0.5 });
      if (!this.orig || this.orig.width !== c.outW || this.orig.height !== c.outH) {
        this.orig?.destroy(); this.orig = this._tex(c.outW, c.outH);
      }
      this.outputSize = { w: c.outW, h: c.outH };
      d.queue.writeBuffer(this.ubuf.crop, 0, new Float32Array([this.srcTex.width, this.srcTex.height, c.outW, c.outH, c.ox, c.oy, c.ew, c.eh]));
      const cp = enc.beginComputePass();
      this._dispatch(cp, this.pipes.crop, [this.srcTex.createView(), this.linear, this.orig.createView(), { buffer: this.ubuf.crop }], c.outW, c.outH);
      this.final = this._chain(cp, this.orig);
      cp.end();
      this.screenSize = { w: this.final.width, h: this.final.height };
    }

    const W = this.canvas.width, H = this.canvas.height;
    const tex = this.ctx.getCurrentTexture();
    const rp = enc.beginRenderPass({ colorAttachments: [{
      view: tex.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: bg[0], g: bg[1], b: bg[2], a: 1 } }] });
    if (ready) {
      const { w, h } = this.screenSize;
      const r = fitRect(w, h, W, H, this.view.margin, this.view.integer);
      this.rect = r;
      d.queue.writeBuffer(this.ubuf.present, 0, new Float32Array([
        r.x, r.y, r.x + r.w, r.y + r.h, bg[0], bg[1], bg[2], 1,
        this.view.split, this.view.compare ? 1 : 0, Math.max(0.5, devicePixelRatio * 0.5), 0]));
      rp.setPipeline(this.presentPipe);
      rp.setBindGroup(0, d.createBindGroup({ layout: this.presentPipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: this.final.createView() }, { binding: 1, resource: this.orig.createView() },
        { binding: 2, resource: this.view.integer && r.scale >= 1 ? this.nearest : this.linear },
        { binding: 3, resource: { buffer: this.ubuf.present } }] }));
      rp.draw(3);
    }
    rp.end();
    d.queue.submit([enc.finish()]);
    this.rendered++;
    return ready;
  }

  // Reads a texture back as RGBA8: "final" (the screen picture), "signal"
  // (what goes into the tube), "orig" (after the crop) or "source" (as
  // decoded). With maxW, scales down by nearest sampling at block centres.
  async readPixels(which = "final", maxW = 0) {
    const tex = { source: this.srcTex, orig: this.orig, signal: this.signal, final: this.final }[which];
    if (!tex) throw new Error("nothing rendered yet");
    const inW = tex.width, inH = tex.height;
    let w = inW, h = inH;
    if (maxW && inW > maxW) { w = maxW; h = Math.max(1, Math.round(inH * maxW / inW)); }
    const d = this.device, bytes = w * h * 4;
    const store = d.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const read = d.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const ub = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(ub, 0, new Uint32Array([w, h, inW, inH]));
    const enc = d.createCommandEncoder();
    const cp = enc.beginComputePass();
    this._dispatch(cp, this.pipes.pack, [tex.createView(), { buffer: store }, { buffer: ub }], w, h);
    cp.end();
    enc.copyBufferToBuffer(store, 0, read, 0, bytes);
    d.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const data = new Uint8Array(read.getMappedRange().slice(0));
    read.unmap();
    for (const b of [store, read, ub]) b.destroy();
    return { width: w, height: h, data };
  }
}
