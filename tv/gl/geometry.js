// Pure geometry, shared by the engine and the tests.

export const MAX_WORK_EDGE = 2048;

function aspectValue(aspect, srcW, srcH) {
  if (aspect === "source") return srcW / srcH;
  const [a, b] = aspect.split(":").map(Number);
  return a / b;
}

// The crop as a rectangle in source UV (0..1) and the size of the picture it
// produces. The rectangle is the largest of that aspect that fits the source,
// shrunk by zoom, centred on (x, y) and kept inside the source.
export function cropRect(srcW, srcH, crop) {
  const target = aspectValue(crop.aspect, srcW, srcH);
  let wPx = srcW, hPx = srcW / target;
  if (hPx > srcH) { hPx = srcH; wPx = srcH * target; }
  wPx /= crop.zoom; hPx /= crop.zoom;
  const ew = wPx / srcW, eh = hPx / srcH;
  const ox = Math.min(1 - ew, Math.max(0, crop.x - ew / 2));
  const oy = Math.min(1 - eh, Math.max(0, crop.y - eh / 2));
  let outW = Math.max(1, Math.round(wPx)), outH = Math.max(1, Math.round(hPx));
  const long = Math.max(outW, outH);
  if (long > MAX_WORK_EDGE) {
    const k = MAX_WORK_EDGE / long;
    outW = Math.max(1, Math.round(outW * k)); outH = Math.max(1, Math.round(outH * k));
  }
  return { ox, oy, ew, eh, outW, outH };
}

// The size after Downscale: the chosen width, the height from the picture's
// shape. It never scales up.
export function downscaleSize(w, h, width) {
  if (width === "source") return { w, h };
  const tw = Number(width);
  if (!(tw > 0) || tw >= w) return { w, h };
  return { w: tw, h: Math.max(1, Math.round(tw * h / w)) };
}

export const MAX_CRT_EDGE = 4096;

// How many screen pixels the tube draws per source pixel. `want` is a number
// (exports, tests) or, for the preview, "fit" (fill the view exactly) or
// "integer" (the largest whole multiple that fits). Capped so the output
// stays under MAX_CRT_EDGE.
export function crtScale(w, h, want, viewW = 0, viewH = 0) {
  const cap = MAX_CRT_EDGE / Math.max(w, h);
  let k;
  if (want === "fit" || want === "integer") {
    k = Math.min(viewW / w, viewH / h);
    if (want === "integer") k = Math.max(1, Math.floor(k));
  } else k = Number(want);
  if (!(k > 0)) k = 1;
  k = Math.min(k, cap);
  if (want !== "fit") k = Math.max(1, Math.floor(k));
  return { k, w: Math.max(1, Math.round(w * k)), h: Math.max(1, Math.round(h * k)) };
}

// Where a picture of (w, h) sits inside a view of (vw, vh): centred, fitted,
// with a margin in device pixels. With `integer`, the scale snaps down to a
// whole multiple when the picture is smaller than the view.
export function fitRect(w, h, vw, vh, margin = 0, integer = false) {
  const aw = Math.max(1, vw - 2 * margin), ah = Math.max(1, vh - 2 * margin);
  let s = Math.min(aw / w, ah / h);
  if (integer && s >= 1) s = Math.floor(s);
  const dw = Math.round(w * s), dh = Math.round(h * s);
  const x = Math.round((vw - dw) / 2), y = Math.round((vh - dh) / 2);
  return { x, y, w: dw, h: dh, scale: s };
}
