// Draws img/banner.svg and img/signoff.svg: pixel type and the channel's flower as plain paths, animated in CSS.
// Needs ffmpeg/ffprobe and the folders films/ (the flower) and cold-case-fm1/ (the PRECINCT font, OFL 1.1).
// usage: node tools/make-banner.mjs
import fs from 'node:fs';
import { execFileSync } from 'node:child_process';
process.chdir(new URL('..', import.meta.url).pathname);

function loadFlower() { // read the pixel grid back out of the drawing
  const src = '../films/style-b-flower/assets/flower-source.png';
  const [sw, sh] = execFileSync('ffprobe', ['-v', 'error', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', src]).toString().trim().split(',').map(Number);
  const g = execFileSync('ffmpeg', ['-v', 'error', '-i', src, '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], { maxBuffer: 64 << 20 });
  let x0 = sw, x1 = 0, y0 = sh, y1 = 0;
  for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) if (g[y * sw + x] < 128) {
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  const w = Math.round((x1 - x0 + 1) / 12.38), h = Math.round((y1 - y0 + 1) / 12.38);
  const on = (x, y) => g[Math.floor(y0 + (y + 0.5) * (y1 - y0 + 1) / h) * sw + Math.floor(x0 + (x + 0.5) * (x1 - x0 + 1) / w)] < 128;
  return { w, h, on };
}
const font = {};
for (const g of fs.readFileSync('../cold-case-fm1/assets/fonts/precinct.bdf', 'utf8').split('STARTCHAR').slice(1)) {
  const [, bw, bh, bx, by] = g.match(/BBX (\S+) (\S+) (\S+) (\S+)/).map(Number);
  font[+g.match(/ENCODING (\d+)/)[1]] = { bw, bh, bx, top: 12 - bh - by, rows: g.split('BITMAP\n')[1].split('\n').slice(0, bh).map((r) => parseInt(r, 16) << (16 - r.length * 4)) };
}
// every horizontal run of lit pixels becomes one rectangle in a single path
function runs(w, h, on, x, y, s) {
  let d = '';
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) if (on(i, j)) {
    let n = 1; while (i + n < w && on(i + n, j)) n++;
    d += `M${x + i * s} ${y + j * s}h${n * s}v${s}h${-n * s}z`; i += n;
  }
  return d;
}
const type = (str, x, y, s) => [...str].map((c, k) => {
  const g = font[c.charCodeAt(0)];
  return runs(g.bw, g.bh, (i, j) => (g.rows[j] >> (15 - i)) & 1, x + (k * 8 + g.bx) * s, y + g.top * s, s);
}).join('');
const flower = loadFlower();
const drawFlower = (x, y, s) => runs(flower.w, flower.h, flower.on, x, y, s);

// ---------- banner: 1280 x 480, the palette is recut every two seconds ----------
const cuts = [['#0a0612', '#ff3fd0', '#f4eefc'], ['#04120c', '#3dff7a', '#eafff0'], ['#c9c4f4', '#2a1fa0', '#17105c'], ['#120303', '#ff2f1f', '#ffeeea'], ['#030d18', '#31e6e6', '#eaffff']];
const frames = (prop, k) => cuts.map((c, i) => `${i * 20}%{${prop}:${c[k]}}`).join('') + `100%{${prop}:${cuts[0][k]}}`;
const fs_ = 8, fx = 1280 - flower.w * fs_ + 24, fy = -14;
const sub = 'hard, soft and firm wares;';
fs.writeFileSync('img/banner.svg', `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 480" role="img" aria-label="the informatico: hard, soft and firm wares" shape-rendering="crispEdges">
<style>
.b{fill:${cuts[0][0]};animation:b 10s step-end infinite}.f{fill:${cuts[0][1]};animation:f 10s step-end infinite}.t{fill:${cuts[0][2]};animation:t 10s step-end infinite}
.c{animation:c 1.1s step-end infinite}
@keyframes b{${frames('fill', 0)}}@keyframes f{${frames('fill', 1)}}@keyframes t{${frames('fill', 2)}}@keyframes c{50%{opacity:0}}
@media (prefers-reduced-motion:reduce){.b,.f,.t,.c{animation:none}}
</style>
<rect class="b" width="1280" height="480"/>
<path class="f" d="${drawFlower(fx, fy, fs_)}"/>
<path class="t" d="${type('the', 56, 70, 8)}${type('informatico', 56, 186, 8)}"/>
<path class="f" d="${type(sub, 60, 352, 3)}"/>
<g class="c"><rect class="f" x="${60 + sub.length * 24 + 3}" y="358" width="21" height="30"/></g>
</svg>\n`);

// ---------- sign-off: the station closes ----------
fs.writeFileSync('img/signoff.svg', `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 240" role="img" aria-label="beep boop" shape-rendering="crispEdges">
<style>.o{animation:o 2.4s step-end infinite}.p{animation:p 2.4s step-end infinite}@keyframes o{50%{opacity:.25}}@keyframes p{0%{opacity:.25}50%{opacity:1}}
@media (prefers-reduced-motion:reduce){.o,.p{animation:none}}</style>
<rect width="1280" height="240" fill="#0a0612"/>
<path fill="#ff3fd0" d="${drawFlower(Math.round(640 - flower.w), Math.round(120 - flower.h), 2)}"/>
<path class="o" fill="#f4eefc" d="${type('beep', 260, 80, 5)}"/>
<path class="p" fill="#f4eefc" d="${type('boop', 860, 80, 5)}"/>
</svg>\n`);
console.log(`flower ${flower.w}x${flower.h}`, fs.statSync('img/banner.svg').size, fs.statSync('img/signoff.svg').size);
