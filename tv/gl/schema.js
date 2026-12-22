// The single source of truth for every control.
// The sidebar, presets, share links and (later) keyframes and the CLI are all
// built from this list. Stages run top to bottom in signal order.
//
// A param:
//   id, label, type ('range' | 'choice' | 'bool'), default, healthy,
//   range: min, max, step, unit   choice: options
//   help: one line, shown as a tooltip and in the manual theme
//
// `healthy` is the value at which the param leaves the picture untouched.
// A stage whose params are all healthy must be an identity (tested).
//
// `ready: false` stages are declared now so presets stay stable, but the
// engine skips them until their phase lands.

export const SCHEMA_VERSION = 1;

export const STAGES = [
  {
    id: "crop", label: "Crop", short: "CROP", phase: 0, ready: true, defaultOn: true,
    help: "Cuts the picture to a shape before anything else sees it.",
    params: [
      { id: "aspect", label: "Aspect", type: "choice", default: "source", healthy: "source",
        options: ["source", "4:3", "1:1", "3:4", "16:9", "9:16", "2:1", "1:2"],
        help: "The shape of the picture after the crop." },
      { id: "zoom", label: "Zoom", type: "range", min: 1, max: 4, step: 0.01, default: 1, healthy: 1, unit: "×",
        help: "Zooms in, to cut black borders." },
      { id: "x", label: "Center X", type: "range", min: 0, max: 1, step: 0.001, default: 0.5, healthy: 0.5,
        help: "Where the crop sits, left to right." },
      { id: "y", label: "Center Y", type: "range", min: 0, max: 1, step: 0.001, default: 0.5, healthy: 0.5,
        help: "Where the crop sits, top to bottom." },
    ],
  },
  {
    id: "digital", label: "Digital video", short: "CAMERA", phase: 5, ready: true, defaultOn: false,
    help: "A digital camera and its codec, ahead of the analog signal: sensor, capture size, compression with keyframes and predicted frames.",
    // Healthy = a perfect sensor, no camera move, full size, no codec: the
    // stage is skipped. The codec's own settings are inert without a codec.
    params: [
      { id: "sensor", label: "Sensor", type: "choice", default: "bayer", healthy: "ideal", options: ["ideal", "bayer", "camcorder"],
        help: "Ideal: three chips, full colour at every pixel. Bayer: one chip under a red/green/blue mosaic, colour guessed between (zipper edges, false colour on fine detail). Camcorder: a 90s one-chip camera that takes colour from two lines at once (colour smears down, fringes on edges)." },
      { id: "noise", label: "Low light", type: "range", min: 0, max: 1, step: 0.01, default: 0.3, healthy: 0,
        help: "Gain turned up in a dim room: grain in the darks and coloured speckle." },
      { id: "smear", label: "Highlight smear", type: "range", min: 0, max: 1, step: 0.01, default: 0, healthy: 0,
        help: "A CCD's overexposed pixels bleed up and down their column: a bright vertical streak through lamps and suns." },
      { id: "move", label: "Camera move", type: "choice", default: "none", healthy: "none", options: ["none", "pan", "zoom", "swirl", "shake"],
        help: "Moves the camera over the picture, so a still has motion for the codec to predict (and to datamosh)." },
      { id: "moveAmount", label: "Move amount", type: "range", min: 0, max: 1, step: 0.01, default: 0.5, healthy: 0.5, inert: true,
        help: "How far and fast the camera moves." },
      { id: "width", label: "Capture width", type: "choice", default: "320", healthy: "source", options: ["source", "160", "176", "240", "320", "352", "480", "640", "720"],
        help: "The camera's picture width; the height follows the shape. 176 is QCIF, 352 CIF, 720 DV." },
      { id: "codec", label: "Codec", type: "choice", default: "dct", healthy: "none", options: ["none", "dct", "video1"],
        help: "DCT: 8 × 8 blocks of cosines, keyframes and motion-predicted frames (MPEG, DV, webcams). Video 1: 4 × 4 blocks of two 15-bit colours, unchanged blocks skipped (early CD-ROM and desktop video)." },
      { id: "quality", label: "Quality", type: "range", min: 1, max: 100, step: 1, default: 35, healthy: 35, inert: true,
        help: "How finely the blocks are kept: low is blocky and smeared, with ringing around edges." },
      { id: "bitrate", label: "Bitrate cap", type: "range", min: 0, max: 3000, step: 10, default: 300, healthy: 300, unit: "kbit/s", inert: true,
        help: "A budget per second. When the picture moves or changes the codec runs out and drops quality until it catches up. 0: no cap, fixed quality." },
      { id: "gop", label: "Keyframe every", type: "range", min: 1, max: 300, step: 1, default: 60, healthy: 60, unit: "frames", inert: true,
        help: "A whole picture every N frames; in between, only what moved and changed." },
      { id: "chroma", label: "Chroma", type: "choice", default: "4:2:0", healthy: "4:2:0", options: ["4:4:4", "4:2:2", "4:2:0", "4:1:1"], inert: true,
        help: "How much colour is kept: 4:2:0 halves it both ways, 4:1:1 (DV) keeps a quarter across." },
      { id: "range", label: "Motion search", type: "range", min: 0, max: 32, step: 1, default: 12, healthy: 12, unit: "px", inert: true,
        help: "How far the encoder looks for where each 16 × 16 block came from. 0: no motion prediction." },
      { id: "loss", label: "Packet loss", type: "range", min: 0, max: 1, step: 0.01, default: 0, healthy: 0, inert: true,
        help: "Lost runs of blocks. On a keyframe they decode green; after it they keep stale pixels, and the damage travels with the motion until the next keyframe." },
      { id: "datamosh", label: "Datamosh", type: "choice", default: "off", healthy: "off", options: ["off", "on"], inert: true,
        help: "Drops every keyframe but the first: the decoder keeps applying motion to old pixels while the picture moves on." },
      { id: "generations", label: "Recompressions", type: "range", min: 1, max: 10, step: 1, default: 1, healthy: 1, inert: true,
        help: "Download, edit, upload again: each pass re-encodes the picture, its block grid shifted a little." },
    ],
    // Era presets: the format menu sets these and turns the stage on.
    formats: [
      { name: "Webcam 2005", values: { sensor: "bayer", noise: 0.35, smear: 0, width: "320", codec: "dct", quality: 30, bitrate: 300, gop: 60, chroma: "4:2:0", range: 8, loss: 0, datamosh: "off", generations: 1 } },
      { name: "Video call", values: { sensor: "bayer", noise: 0.2, smear: 0, width: "640", codec: "dct", quality: 50, bitrate: 250, gop: 120, chroma: "4:2:0", range: 16, loss: 0.03, datamosh: "off", generations: 1 } },
      { name: "MiniDV", values: { sensor: "camcorder", noise: 0.15, smear: 0.2, width: "720", codec: "dct", quality: 85, bitrate: 0, gop: 1, chroma: "4:1:1", range: 0, loss: 0, datamosh: "off", generations: 1 } },
      { name: "Early web", values: { sensor: "bayer", noise: 0.1, smear: 0, width: "176", codec: "dct", quality: 20, bitrate: 40, gop: 150, chroma: "4:2:0", range: 8, loss: 0, datamosh: "off", generations: 2 } },
      { name: "CD-ROM", values: { sensor: "ideal", noise: 0.05, smear: 0, width: "160", codec: "video1", quality: 40, bitrate: 0, gop: 15, chroma: "4:4:4", range: 0, loss: 0, datamosh: "off", generations: 1 } },
    ],
  },
  {
    id: "ntsc", label: "NTSC signal", short: "NTSC ENC", phase: 2, ready: true, defaultOn: true,
    help: "The composite signal: brightness and colour share one wire, on a 3.58 MHz subcarrier.",
    // Simulated on the real sample grid: 4 × 3.579545 MHz, 754 samples per
    // active line, whatever the picture's width. Healthy = an ideal link
    // (a component cable): the stage is skipped and the picture untouched.
    params: [
      { id: "decoder", label: "Decoder", type: "choice", default: "notch", healthy: "ideal", options: ["ideal", "notch", "comb"],
        help: "How the TV splits brightness from colour. Ideal: no crosstalk. Notch: a cheap set, rainbows on fine stripes and crawling dots on colour edges. Comb: a better set, dots only where colour changes from line to line." },
      { id: "lumaBw", label: "Luma bandwidth", type: "range", min: 1.5, max: 6, step: 0.05, default: 4.2, healthy: 6, unit: "MHz",
        help: "Fine detail the signal carries: 4.2 MHz is broadcast, about 330 lines across the picture; 6 means no limit." },
      { id: "chromaBw", label: "Chroma bandwidth", type: "range", min: 0.2, max: 2, step: 0.05, default: 1.3, healthy: 2, unit: "MHz",
        help: "The colour's own detail on the I axis (Q gets 0.4/1.3 of it). 1.3 MHz is broadcast; lower smears colour sideways." },
      { id: "ringing", label: "Ringing", type: "range", min: 0, max: 1, step: 0.01, default: 0.4, healthy: 0,
        help: "Sharp filters overshoot: pale and dark echoes beside hard edges." },
      { id: "sharpen", label: "TV sharpness", type: "range", min: 0, max: 1, step: 0.01, default: 0.25, healthy: 0,
        help: "The set's peaking circuit: crisper detail, white halos round dark shapes." },
      { id: "noise", label: "Noise", type: "range", min: 0, max: 1, step: 0.01, default: 0.08, healthy: 0,
        help: "Noise on the wire: grain in the brightness, coarse blotches in the colour." },
      { id: "chromaDelay", label: "Chroma delay", type: "range", min: -0.5, max: 0.5, step: 0.01, default: 0.08, healthy: 0, unit: "µs",
        help: "Colour arrives late and slips right of the shape it belongs to." },
      { id: "hue", label: "Hue error", type: "range", min: -45, max: 45, step: 1, default: 0, healthy: 0, unit: "°",
        help: "The decoder's subcarrier phase is off: every colour turns round the colour wheel." },
      { id: "saturation", label: "Saturation", type: "range", min: 0, max: 2, step: 0.01, default: 1, healthy: 1,
        help: "The colour knob: 0 is black and white." },
    ],
  },
  {
    id: "downscale", label: "Downscale", short: "DOWNSCALE", phase: 1, ready: true, defaultOn: true,
    help: "The retro resolution the tube sees.",
    params: [
      { id: "width", label: "Width", type: "choice", default: "320", healthy: "source",
        options: ["source", "256", "320", "360", "480", "512", "640", "720"],
        help: "Pixels per line: 256 for a SNES, 320 for VGA, 640 for a sharp studio feed. The height follows the picture's shape." },
      { id: "mode", label: "Filter", type: "choice", default: "smooth", healthy: "smooth", options: ["smooth", "chunky"],
        help: "Smooth filters fine detail away first, steady on video; Chunky averages each block, hard pixel edges." },
    ],
  },
  {
    id: "vcr", label: "VCR", short: "VCR REC/PB", phase: 3, ready: true, defaultOn: false,
    help: "A VHS tape recorded and played back by a simulated deck. Flaws live on the tape, so they come back in the same place.",
    // Healthy = a lossless recorder with a perfect tape: the stage is skipped.
    params: [
      { id: "speed", label: "Tape speed", type: "choice", default: "SP", healthy: "lossless", options: ["lossless", "SP", "LP", "EP"],
        help: "SP, LP, EP: 2, 4, 6 hours on a tape. Slower means narrower tracks: less detail, more noise, and flaws that linger over more frames. Lossless is a perfect recorder." },
      { id: "generations", label: "Generations", type: "range", min: 1, max: 3, step: 1, default: 1, healthy: 1,
        help: "Copies of copies: each dub records the last playback onto another tape." },
      { id: "cassette", label: "Cassette", type: "range", min: 1, max: 99, step: 1, default: 7, healthy: 7, inert: true,
        help: "Which tape. Each one has its own flaws in its own places." },
      { id: "noise", label: "Tape noise", type: "range", min: 0, max: 1, step: 0.01, default: 0.3, healthy: 0,
        help: "The FM noise floor: streaky grain in brightness, blotchy colour that wobbles in hue." },
      { id: "dropouts", label: "Dropouts", type: "range", min: 0, max: 1, step: 0.01, default: 0.2, healthy: 0,
        help: "Specks where the oxide is gone: short white streaks, one line high." },
      { id: "scratches", label: "Scratches", type: "range", min: 0, max: 1, step: 0.01, default: 0.1, healthy: 0,
        help: "Scratches along the tape: they cross every track at the same point, so they sit at a fixed height." },
      { id: "creases", label: "Creases", type: "range", min: 0, max: 1, step: 0.01, default: 0, healthy: 0,
        help: "Folds across the tape: a band of noise that climbs up the picture as the heads cross it." },
      { id: "mold", label: "Mold", type: "range", min: 0, max: 1, step: 0.01, default: 0, healthy: 0,
        help: "Patches of mold: speckled blotches that drift up through the picture for a second or two." },
      { id: "headDirt", label: "Head dirt", type: "range", min: 0, max: 1, step: 0.01, default: 0.1, healthy: 0,
        help: "Dirt on the video heads. Head A is dirtier than head B, so alternate fields differ." },
      { id: "clogs", label: "Head clogs", type: "range", min: 0, max: 1, step: 0.01, default: 0, healthy: 0,
        help: "Oxide shed by the tape clogs a head for a moment, then knocks loose: its fields turn to snow." },
      { id: "tracking", label: "Tracking", type: "range", min: -1, max: 1, step: 0.01, default: 0, healthy: 0,
        help: "The heads ride off their tracks: a noise bar at the bottom (+) or the top (−)." },
      { id: "jitter", label: "Transport wobble", type: "range", min: 0, max: 1, step: 0.01, default: 0.3, healthy: 0,
        help: "A worn transport: lines wobble sideways and the tracking drifts." },
      { id: "skew", label: "Tension skew", type: "range", min: 0, max: 1, step: 0.01, default: 0.35, healthy: 0,
        help: "Tape tension: the top lines bend sideways." },
      { id: "headSwitch", label: "Head switch", type: "range", min: 0, max: 1, step: 0.01, default: 0.6, healthy: 0,
        help: "The jagged noisy band at the very bottom, where one head hands over to the other." },
      { id: "sharpness", label: "Playback sharpness", type: "range", min: 0, max: 1, step: 0.01, default: 0.3, healthy: 0,
        help: "The deck's picture control: crisper detail, halos and sharper noise." },
      { id: "doc", label: "Dropout comp.", type: "choice", default: "on", healthy: "on", options: ["on", "off"],
        help: "The dropout compensator fills a dropout with the line above, leaving only a spark at its start. Off: raw white streaks." },
    ],
  },
  {
    id: "tv", label: "TV set", short: "TV", phase: 4, ready: true, defaultOn: true,
    help: "The set's tuner and sync circuits: snow, ghosts, interference, a picture that rolls or tears.",
    // Healthy = a strong, well-tuned station and a set in good order: skipped.
    params: [
      { id: "signal", label: "Signal strength", type: "range", min: 0, max: 1, step: 0.01, default: 0.92, healthy: 1,
        help: "How much station reaches the antenna. Weaker: snow, and below about 0.3 the colour killer drops the colour. A weak signal also loosens the sync." },
      { id: "tuning", label: "Fine tuning", type: "range", min: -1, max: 1, step: 0.01, default: 0, healthy: 0,
        help: "Off to one side (+) the picture goes soft and the colour fades. Off to the other (−) edges ring, fringes crawl and sound bars drift through." },
      { id: "ghost", label: "Ghost", type: "range", min: 0, max: 1, step: 0.01, default: 0, healthy: 0,
        help: "A second copy of the signal bounced off a building, arriving late: a faint picture to the right." },
      { id: "ghostDelay", label: "Ghost delay", type: "range", min: 0.5, max: 6, step: 0.1, default: 2.5, healthy: 2.5, unit: "µs", inert: true,
        help: "How much later the reflection arrives: 1 µs is 150 m of extra path." },
      { id: "interference", label: "Interference", type: "range", min: 0, max: 1, step: 0.01, default: 0, healthy: 0,
        help: "A nearby transmitter beats with the station: fine diagonal stripes that crawl." },
      { id: "hhold", label: "Horizontal hold", type: "range", min: -1, max: 1, step: 0.01, default: 0, healthy: 0,
        help: "The line oscillator. Near the middle it locks and only shifts the picture; past the lock range the lines slip and the picture tears into diagonal bands." },
      { id: "vhold", label: "Vertical hold", type: "range", min: -1, max: 1, step: 0.01, default: 0, healthy: 0,
        help: "The field oscillator. Past the lock range the picture rolls, the black blanking bar running through it." },
      { id: "flagging", label: "Flagging", type: "range", min: 0, max: 1, step: 0.01, default: 0, healthy: 0,
        help: "Weak sync at the start of the field: the top of the picture bends and waves." },
      { id: "brightness", label: "Brightness", type: "range", min: -0.5, max: 0.5, step: 0.01, default: 0, healthy: 0,
        help: "The set's brightness knob." },
      { id: "contrast", label: "Contrast", type: "range", min: 0.5, max: 1.5, step: 0.01, default: 1, healthy: 1,
        help: "The set's contrast knob (picture)." },
    ],
  },
  {
    id: "crt", label: "CRT", short: "CRT", phase: 1, ready: true, defaultOn: true,
    help: "The tube: beam, scanlines, phosphor mask, glow, curvature.",
    params: [
      { id: "scanlines", label: "Scanlines", type: "range", min: 0, max: 1, step: 0.01, default: 0.7, healthy: 0,
        help: "How much the beam narrows between lines: 0 is a flat picture, 1 leaves dark gaps." },
      { id: "bloom", label: "Beam bloom", type: "range", min: 0, max: 1, step: 0.01, default: 0.35, healthy: 0,
        help: "Bright lines widen and fill their gaps, dark lines stay thin, as a real beam does." },
      { id: "softness", label: "Softness", type: "range", min: 0, max: 1, step: 0.01, default: 0.35, healthy: 0,
        help: "Spreads the beam sideways: softens hard pixel edges along each line." },
      { id: "mask", label: "Mask", type: "choice", default: "aperture", healthy: "none",
        options: ["none", "aperture", "slot", "shadow"],
        help: "The phosphor pattern: aperture grille stripes, slot mask bricks or shadow mask dots." },
      { id: "maskStrength", label: "Mask strength", type: "range", min: 0, max: 1, step: 0.01, default: 0.35, healthy: 0,
        help: "How dark the gaps between phosphors are." },
      { id: "glow", label: "Glow", type: "range", min: 0, max: 1, step: 0.01, default: 0.3, healthy: 0,
        help: "Halation: light scattered in the glass around bright parts." },
      { id: "convergence", label: "Convergence error", type: "range", min: 0, max: 1, step: 0.01, default: 0, healthy: 0,
        help: "Red and blue beams miss green: colour fringes on edges, up to one source pixel." },
      { id: "curvature", label: "Curvature", type: "range", min: 0, max: 1, step: 0.01, default: 0.2, healthy: 0,
        help: "The bulge of the glass; corners round off into the bezel." },
      { id: "vignette", label: "Vignette", type: "range", min: 0, max: 1, step: 0.01, default: 0.3, healthy: 0,
        help: "Darker towards the edges, where the beam lands at an angle." },
      { id: "persistence", label: "Persistence", type: "range", min: 0, max: 0.9, step: 0.01, default: 0.15, healthy: 0,
        help: "Phosphors keep glowing: moving bright things leave a short trail." },
      { id: "gain", label: "Brightness", type: "range", min: 0.5, max: 2, step: 0.01, default: 1.2, healthy: 1,
        help: "Drive the tube harder to make up for dark gaps and mask." },
      { id: "scale", label: "Export scale", type: "range", min: 2, max: 8, step: 1, default: 4, healthy: 4, unit: "×",
        help: "Screen pixels per source pixel in exports. The preview uses your screen's own pixels." },
    ],
  },
];

export const stageById = Object.fromEntries(STAGES.map((s) => [s.id, s]));

// Short reference code for a control, as in a service manual's parts list:
// R + stage number + param number (R101 = stage 1, param 1).
export function paramRef(stageIndex, paramIndex) {
  return `R${stageIndex + 1}${String(paramIndex + 1).padStart(2, "0")}`;
}
