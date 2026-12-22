// A "look" is the whole setup of the chain: for each stage, whether it is on
// and the value of each param. Pure data: no DOM, so Node tests can import it.
//
//   { crop: { on: true, aspect: "source", zoom: 1, x: 0.5, y: 0.5 }, ntsc: { on: true }, ... }

import { STAGES, SCHEMA_VERSION } from "./schema.js";

export const APP_TAG = "generation-loss";

export function defaultLook() {
  const look = {};
  for (const s of STAGES) {
    const st = { on: s.defaultOn };
    for (const p of s.params) st[p.id] = p.default;
    look[s.id] = st;
  }
  return look;
}

// Every stage on, every param at its healthy value: must leave the picture
// untouched (the CRT only scales it up by a whole number). Tested on the GPU.
export function healthyLook() {
  const look = {};
  for (const s of STAGES) {
    const st = { on: true };
    for (const p of s.params) st[p.id] = p.healthy;
    look[s.id] = st;
  }
  return look;
}

function cleanValue(p, v) {
  if (p.type === "range") {
    const n = typeof v === "number" ? v : typeof v === "string" && v.trim() !== "" ? Number(v) : NaN;
    if (!Number.isFinite(n)) return p.default;
    return Math.min(p.max, Math.max(p.min, n));
  }
  if (p.type === "choice") return p.options.includes(v) ? v : p.default;
  if (p.type === "bool") return typeof v === "boolean" ? v : p.default;
  return p.default;
}

// Accepts anything (a preset from disk, a share link, an older version) and
// returns a complete, valid look. Unknown stages and params are dropped,
// missing ones take their defaults, numbers are clamped to their range.
export function normalizeLook(input) {
  const look = defaultLook();
  if (!input || typeof input !== "object") return look;
  for (const s of STAGES) {
    const src = input[s.id];
    if (!src || typeof src !== "object") continue;
    if (typeof src.on === "boolean") look[s.id].on = src.on;
    for (const p of s.params) if (p.id in src) look[s.id][p.id] = cleanValue(p, src[p.id]);
  }
  return look;
}

export function setParam(look, stageId, paramId, value) {
  const s = STAGES.find((x) => x.id === stageId);
  if (!s) throw new Error(`unknown stage ${stageId}`);
  const next = structuredClone(look);
  if (paramId === "on") next[stageId].on = Boolean(value);
  else {
    const p = s.params.find((x) => x.id === paramId);
    if (!p) throw new Error(`unknown param ${stageId}.${paramId}`);
    next[stageId][paramId] = cleanValue(p, value);
  }
  return next;
}

// True when every param of the stage sits at its healthy value.
export function isHealthy(look, stageId) {
  const s = STAGES.find((x) => x.id === stageId);
  return s.params.every((p) => look[stageId][p.id] === p.healthy);
}

// True when the stage would leave the picture untouched: every param healthy
// except the inert ones, which only matter once another param is not (the
// cassette number, the ghost's delay).
export function isIdle(look, stageId) {
  const s = STAGES.find((x) => x.id === stageId);
  return s.params.every((p) => p.inert || look[stageId][p.id] === p.healthy);
}

// Only what differs from the defaults: keeps presets and links short.
export function diffFromDefault(look) {
  const def = defaultLook(), out = {};
  for (const s of STAGES) {
    const d = {};
    for (const k of Object.keys(def[s.id])) if (look[s.id][k] !== def[s.id][k]) d[k] = look[s.id][k];
    if (Object.keys(d).length) out[s.id] = d;
  }
  return out;
}

export function looksEqual(a, b) {
  return JSON.stringify(normalizeLook(a)) === JSON.stringify(normalizeLook(b));
}

// ---- presets (JSON files) ----

export function toPreset(look, name = "") {
  return { app: APP_TAG, version: SCHEMA_VERSION, name, look: diffFromDefault(look) };
}

export function fromPreset(obj) {
  if (!obj || obj.app !== APP_TAG) throw new Error("Not a GENERATION LOSS preset.");
  if (typeof obj.version !== "number" || obj.version > SCHEMA_VERSION) {
    throw new Error(`Preset version ${obj.version} is newer than this app (${SCHEMA_VERSION}).`);
  }
  return normalizeLook(obj.look);
}

// ---- share links (URL hash) ----

function b64urlEncode(str) {
  const bytes = new TextEncoder().encode(str);
  let bin = "";
  for (const b of bytes) bin += String.fromCharCode(b);
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function b64urlDecode(s) {
  const bin = atob(s.replace(/-/g, "+").replace(/_/g, "/"));
  return new TextDecoder().decode(Uint8Array.from(bin, (c) => c.charCodeAt(0)));
}

export function encodeShare(look) {
  const diff = diffFromDefault(look);
  return Object.keys(diff).length ? b64urlEncode(JSON.stringify(diff)) : "";
}

// Returns a look, or null when the string is not a valid link.
export function decodeShare(s) {
  if (!s) return defaultLook();
  try {
    return normalizeLook(JSON.parse(b64urlDecode(s)));
  } catch {
    return null;
  }
}

// "#t=c&l=..." <-> { theme, look }
export function parseHash(hash) {
  const q = new URLSearchParams(String(hash || "").replace(/^#/, ""));
  const t = q.get("t");
  return { theme: ["a", "b", "c"].includes(t) ? t : null, look: q.has("l") ? decodeShare(q.get("l")) : null };
}

export function buildHash(theme, look) {
  const q = new URLSearchParams();
  if (theme) q.set("t", theme);
  const l = encodeShare(look);
  if (l) q.set("l", l);
  return "#" + q.toString();
}
