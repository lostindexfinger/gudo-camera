// 구도 판단 엔진. 근거는 ../구도원칙.md 에 정리되어 있다.
// 좌표는 모두 화면 비율(0~1). x는 오른쪽, y는 아래쪽이 크다.

const T1 = 1 / 3, T2 = 2 / 3;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const nearest = (v, list) => list.reduce((a, b) => Math.abs(b - v) < Math.abs(a - v) ? b : a);

/* ───────── 1. 화면 픽셀에서 수평선·유도선·대칭·시선 끄는 곳 찾기 ───────── */

export function readPixels(img, boxes = []) {
  const { width: w, height: h, data: d } = img, n = w * h;
  const G = new Float32Array(n);
  let sum = 0, dark = 0;
  for (let i = 0; i < n; i++) {
    const g = .299 * d[i * 4] + .587 * d[i * 4 + 1] + .114 * d[i * 4 + 2];
    G[i] = g; sum += g; if (g < 28) dark++;
  }
  const gx = new Float32Array(n), gy = new Float32Array(n), mag = new Float32Array(n);
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x;
    gx[i] = (G[i - w + 1] + 2 * G[i + 1] + G[i + w + 1] - G[i - w - 1] - 2 * G[i - 1] - G[i + w - 1]) / 4;
    gy[i] = (G[i + w - 1] + 2 * G[i + w] + G[i + w + 1] - G[i - w - 1] - 2 * G[i - w] - G[i - w + 1]) / 4;
    mag[i] = Math.hypot(gx[i], gy[i]);
  }
  const masked = (x, y) => boxes.some(b => x / w > b.x0 - .02 && x / w < b.x1 + .02 && y / h > b.y0 - .02 && y / h < b.y1 + .02);
  const lines = findLines(gx, gy, mag, w, h, masked);
  return {
    mean: sum / n, dark: dark / n, G, gx, mag, w, h,
    horizon: findHorizon(d, G, mag, w, h, masked),
    lines, vp: findVanishing(gx, gy, mag, w, h, masked),
    symmetry: mirrorMatch(G, w, h), salient: findSalient(d, w, h)
  };
}

// 화면을 가로지르며 위아래 색이 한결같이 달라지는 경계
function findHorizon(d, G, mag, w, h, masked) {
  const col = new Float32Array((h + 1) * w * 3);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++)
    col[((y + 1) * w + x) * 3 + c] = col[(y * w + x) * 3 + c] + d[(y * w + x) * 4 + c];
  const k = Math.max(4, Math.round(h * .04));
  const at0 = []; // 높이별 최고 후보
  for (let s = -.06; s <= .061; s += .02) for (let y = Math.round(h * .12); y < h * .88; y++) {
    let used = 0, hit = 0; const v = [0, 0, 0];
    for (let x = 1; x < w; x += 3) {
      const yc = Math.round(y + s * (x - w / 2));
      if (yc < k || yc > h - k || masked(x, yc)) continue;
      used++; let len = 0;
      for (let c = 0; c < 3; c++) {
        const at = yy => col[(yy * w + x) * 3 + c];
        const t = (at(yc + k) - 2 * at(yc) + at(yc - k)) / k; v[c] += t; len += t * t;
      }
      if (len > 200) hit++;
    }
    if (used < w / 3 * .4) continue;
    const m = Math.hypot(...v) / used, f = hit / used, score = m * f * f;
    if (f >= .65 && m >= 14 && (!at0[y] || score > at0[y].score)) at0[y] = { score, m, f, y, s, v };
  }
  const peaks = at0.filter(c => c && !at0.slice(Math.max(0, c.y - k), c.y + k + 1).some(o => o && o.score > c.score));
  if (!peaks.length) return null;
  // 능선은 들쭉날쭉하고 수평선은 곧다: 열마다 경계가 같은 줄에 놓이는 비율
  for (const c of peaks) {
    let hit = 0, used = 0;
    for (let x = 2; x < w - 2; x += 2) {
      const yc = Math.round(c.y + c.s * (x - w / 2)); if (yc < 3 || yc > h - 4 || masked(x, yc)) continue;
      used++; let e = 0; for (let j = -1; j <= 1; j++) e = Math.max(e, Math.abs(G[(yc + j + 1) * w + x] - G[(yc + j - 1) * w + x])); if (e > 14) hit++;
    }
    c.sharp = used ? hit / used : 0;
  }
  const strong = Math.max(...peaks.map(c => c.score));
  const best = peaks.filter(c => c.score > strong * .3).sort((a, b) => b.score * (.15 + b.sharp ** 2) - a.score * (.15 + a.sharp ** 2))[0];
  const ridge = peaks.filter(c => c.score > strong * .3).sort((a, b) => a.y - b.y)[0]; // 하늘이 끝나는 곳
  // 위쪽이 하늘다운가: 더 밝거나 푸르고, 결이 매끈하다
  const area = (a, b) => {
    let l = 0, e = 0, sat = 0, blue = 0, c = 0;
    for (let y = Math.max(1, Math.round(a)); y < Math.min(h - 1, b); y++) for (let x = 1; x < w - 1; x++) {
      if (masked(x, y)) continue;
      const i = y * w + x, r = d[i * 4], g = d[i * 4 + 1], bl = d[i * 4 + 2];
      l += G[i]; e += Math.min(mag[i], 60); sat += Math.max(r, g, bl) - Math.min(r, g, bl); blue += bl - (r + g) / 2; c++;
    }
    c ||= 1; return { l: l / c, e: e / c, sat: sat / c, blue: blue / c };
  };
  const up = area(0, best.y - 2), down = area(best.y + 2, h), top = area(0, ridge.y - 2), low = area(ridge.y + 2, h);
  const sky = top.e < 16 && (top.l > low.l + 8 || top.blue > low.blue + 12);
  return {
    y: best.y / h, slope: best.s, sky, reflect: reflection(G, w, h, best.y),
    skyInterest: up.e * 2 + up.sat * .25, groundInterest: down.e * 1.2 + down.sat * .15
  };
}

function ncc(a, b) {
  let ab = 0, aa = 0, bb = 0;
  for (let i = 0; i < a.length; i++) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i]; }
  return aa / a.length < 20 || bb / b.length < 20 ? 0 : ab / Math.sqrt(aa * bb);
}
function rowDelta(G, w, y) { // 줄 평균을 뺀 값. 하늘의 단순한 밝기 변화에 속지 않게 한다
  let m = 0; const r = [];
  for (let x = 0; x < w - 3; x += 4) { const v = (G[y * w + x] + G[y * w + x + 1] + G[y * w + x + 2] + G[y * w + x + 3]) / 4; r.push(v); m += v; }
  return r.map(v => v - m / r.length);
}
function reflection(G, w, h, y0) {
  const len = Math.min(y0, h - y0, Math.round(h * .3)) - 2; if (len < h * .12) return 0;
  const a = [], b = [];
  for (let k = 3; k < len; k += 2) { a.push(...rowDelta(G, w, y0 - k)); b.push(...rowDelta(G, w, y0 + k)); }
  return ncc(a, b);
}
function mirrorMatch(G, w, h) {
  const a = [], b = [];
  for (let y = 2; y < h; y += 4) { const r = rowDelta(G, w, y); a.push(...r); b.push(...r.slice().reverse()); }
  return ncc(a, b);
}

// 허프 변환. 직선은 x·cosθ + y·sinθ = ρ
function findLines(gx, gy, mag, w, h, masked) {
  const nT = 90, R = Math.ceil(Math.hypot(w, h)), acc = new Float32Array(nT * (2 * R + 1));
  const cos = [], sin = []; for (let t = 0; t < nT; t++) { cos[t] = Math.cos(t * Math.PI / nT); sin[t] = Math.sin(t * Math.PI / nT); }
  const s = Float32Array.from(mag).sort(), thr = Math.max(14, s[Math.floor(s.length * .78)]);
  for (let y = 2; y < h - 2; y++) for (let x = 2; x < w - 2; x++) {
    const i = y * w + x; if (mag[i] < thr || masked(x, y)) continue;
    const t0 = Math.round(((Math.atan2(gy[i], gx[i]) + Math.PI) % Math.PI) / Math.PI * nT);
    for (let k = -1; k <= 1; k++) { const t = (t0 + k + nT) % nT; acc[t * (2 * R + 1) + Math.round(x * cos[t] + y * sin[t]) + R]++; }
  }
  const out = [], min = Math.min(w, h) * .24;
  for (let k = 0; k < 20; k++) {
    let bi = 0; for (let i = 1; i < acc.length; i++) if (acc[i] > acc[bi]) bi = i;
    const votes = acc[bi]; if (votes < min) break;
    const t = Math.floor(bi / (2 * R + 1)), r = bi % (2 * R + 1) - R;
    out.push({ cos: cos[t], sin: sin[t], r, votes, lean: Math.abs(t * 180 / nT - 90) }); // lean: 0=가로선, 90=세로선
    for (let a = -4; a <= 4; a++) for (let b = -7; b <= 7; b++) {
      let tt = t + a, rr = r + b; if (tt < 0) { tt += nT; rr = -rr; } else if (tt >= nT) { tt -= nT; rr = -rr; }
      if (Math.abs(rr) <= R) acc[tt * (2 * R + 1) + rr + R] = 0;
    }
  }
  return out;
}

// 유도선이 모이는 점(소실점). 비스듬한 경계의 화소가 저마다 자기 방향으로 투표한다.
// 철길처럼 군데군데 끊긴 선도 찾을 수 있다.
function findVanishing(gx, gy, mag, w, h, masked) {
  const s = Float32Array.from(mag).sort(), thr = Math.max(12, s[Math.floor(s.length * .8)]);
  const P = [];
  for (let y = 2; y < h - 2; y++) for (let x = 2 + y % 2; x < w - 2; x += 2) {
    const i = y * w + x, m = mag[i]; if (m < thr || masked(x, y)) continue;
    const nx = gx[i] / m, ny = gy[i] / m; if (Math.abs(nx) < .2 || Math.abs(ny) < .2) continue; // 가로·세로선 제외
    P.push(x, y, nx, ny);
  }
  const total = P.length / 4; if (total < 120) return null;
  const near = (w * .12) ** 2, tol = .06;
  const cast = (vx, vy, bins) => {
    bins.fill(0);
    for (let i = 0; i < P.length; i += 4) {
      const dx = P[i] - vx, dy = P[i + 1] - vy, q = dx * dx + dy * dy; if (q < near) continue;
      const c = dx * P[i + 2] + dy * P[i + 3]; if (c * c > tol * tol * q) continue;
      bins[Math.floor((Math.atan2(dy, dx) + Math.PI) / (2 * Math.PI) * 72) % 72]++;
    }
    // 이웃 칸보다 두드러진 방향만 '선'으로 센다
    const rays = [];
    for (let k = 0; k < 72; k++) {
      const v = bins[k] + bins[(k + 1) % 72], side = (bins[(k + 69) % 72] + bins[(k + 70) % 72] + bins[(k + 3) % 72] + bins[(k + 4) % 72]) / 2;
      if (v - side > 12) rays.push({ a: (k + 1) / 72 * 2 * Math.PI - Math.PI, v: v - side });
    }
    rays.sort((a, b) => b.v - a.v);
    const keep = []; for (const r of rays) if (!keep.some(q => Math.abs(Math.sin((q.a - r.a) / 2)) < .1)) keep.push(r);
    return keep.slice(0, 4);
  };
  const bins = new Float32Array(72); let best = null;
  for (let vy = h * .14; vy < h * .86; vy += h * .03) for (let vx = w * .1; vx < w * .9; vx += w * .04) {
    const rays = cast(vx, vy, bins); if (rays.length < 2) continue;
    const l = rays.filter(r => Math.cos(r.a) < 0).reduce((t, r) => t + r.v, 0), r = rays.filter(r => Math.cos(r.a) > 0).reduce((t, r) => t + r.v, 0);
    const score = Math.min(l, r) * 2 + rays.reduce((t, r) => t + r.v, 0) * .5;
    if (!best || score > best.score) best = { score, x: vx, y: vy, rays, l, r };
  }
  if (!best) return null;
  const share = best.rays.reduce((t, r) => t + r.v, 0) / total, conf = share * Math.min(1, Math.min(best.l, best.r) / 25);
  if (conf < .03) return null; // 실제 사진 24장으로 정한 기준: 철길·골목·터널은 .037 이상, 산·들·바다는 .023 이하
  return {
    x: best.x / w, y: best.y / h, conf, share,
    rays: best.rays.map(({ a }) => { // 모이는 점에서 화면 끝까지
      const dx = Math.cos(a), dy = Math.sin(a);
      const t = Math.min(dx > 0 ? (w - best.x) / dx : dx < 0 ? -best.x / dx : 1e9, dy > 0 ? (h - best.y) / dy : dy < 0 ? -best.y / dy : 1e9);
      return { x: (best.x + dx * t) / w, y: (best.y + dy * t) / h };
    })
  };
}

// 전체 색과 가장 다른 덩어리
function findSalient(d, w, h) {
  const n = w * h, m = [0, 0, 0]; for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) m[c] += d[i * 4 + c] / n;
  const s = new Float32Array(n); for (let i = 0; i < n; i++) s[i] = Math.hypot(d[i * 4] - m[0], d[i * 4 + 1] - m[1], d[i * 4 + 2] - m[2]);
  const thr = Math.max(50, Float32Array.from(s).sort()[Math.floor(n * .94)]);
  let X = 0, Y = 0, W = 0, XX = 0, YY = 0;
  for (let i = 0; i < n; i++) if (s[i] >= thr) { const x = (i % w) / w, y = Math.floor(i / w) / h; X += x; Y += y; XX += x * x; YY += y * y; W++; }
  if (W < n * .01) return null; X /= W; Y /= W;
  const spread = Math.sqrt(Math.max(0, XX / W - X * X + YY / W - Y * Y));
  return spread < .13 ? { x: X, y: Y, r: spread * 1.6 } : null;
}

/* ───────── 2. 인물 읽기 ───────── */

export function readPerson(lm, box, aspect) {
  const mid = (a, b) => ({ x: (lm[a].x + lm[b].x) / 2, y: (lm[a].y + lm[b].y) / 2 });
  const eye = mid(2, 5), mouth = mid(9, 10), ear = mid(7, 8), sh = mid(11, 12), hip = mid(23, 24), knee = mid(25, 26), ankle = mid(27, 28);
  const earGap = Math.abs(lm[7].x - lm[8].x) * aspect;
  const head = Math.max((mouth.y - eye.y) * 3, earGap * 1.45, (sh.y - eye.y) * .75, .015);
  const ys = lm.map(p => p.y), xs = lm.map(p => p.x);
  const b = box ?? { x0: Math.min(...xs), x1: Math.max(...xs), y0: eye.y - head * .55, y1: Math.max(...ys) };
  const top = Math.max(b.y0, eye.y - head * .8);
  const f = (lm[0].x - ear.x) * aspect / head;
  return {
    eye, head, sh, hip, knee, ankle, top, facing: head < .045 ? 0 : f > .2 ? 1 : f < -.2 ? -1 : 0,
    box: { x0: clamp(b.x0, 0, 1), x1: clamp(b.x1, 0, 1), y0: clamp(top, 0, 1), y1: clamp(b.y1, 0, 1) }
  };
}

// 몸은 찾았지만 자세를 읽지 못한 사람(단체 사진의 뒷사람 등): 평균 비례로 어림한다
export function guessPerson(b) {
  const H = b.y1 - b.y0, x = (b.x0 + b.x1) / 2, whole = H > (b.x1 - b.x0) * 1.6 && b.y1 < .985;
  const at = k => ({ x, y: b.y0 + H * k }), head = whole ? H * .13 : H * .3;
  return { eye: at(whole ? .07 : .18), head, sh: at(whole ? .18 : .4), hip: at(whole ? .52 : 1.2), knee: at(whole ? .73 : 1.8), ankle: at(whole ? .95 : 2.4), top: b.y0, facing: 0, box: b, guessed: true };
}

/* ───────── 3. 장면을 정하고 한 번에 한 가지만 안내하기 ───────── */

const FLAT = ['pizza', 'bowl', 'donut'], TALL = ['cup', 'wine glass', 'bottle', 'cake', 'sandwich', 'hot dog'];
const FOOD = [...FLAT, ...TALL, 'banana', 'apple', 'orange', 'broccoli', 'carrot'];
const ANIMAL = ['cat', 'dog', 'bird', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe'];
const DULL = ['chair', 'dining table', 'bench', 'tv', 'laptop', 'keyboard', 'mouse', 'remote', 'fork', 'knife', 'spoon', 'refrigerator', 'oven', 'sink', 'microwave', 'bed', 'couch', 'toilet', 'person'];

const SOFT = ['lens', 'neck', 'pole', 'high', 'back', 'angle', 'eye', 'stand'];

const cx = b => (b.x0 + b.x1) / 2, cy = b => (b.y0 + b.y1) / 2;
const union = bs => ({ x0: Math.min(...bs.map(b => b.x0)), x1: Math.max(...bs.map(b => b.x1)), y0: Math.min(...bs.map(b => b.y0)), y1: Math.max(...bs.map(b => b.y1)) });

export class Composer {
  constructor() { this.reset(); }
  reset() { this.aim = null; this.shown = null; this.wait = null; this.count = 0; this.high = null; this.kind = null; this.told = {}; }

  // 가장 덜 움직여도 되는 자리를 고르되, 한 번 고른 자리는 쉽게 바꾸지 않는다
  pick(v, options) {
    const b = nearest(v, options);
    if (this.aim != null && options.includes(this.aim) && Math.abs(v - this.aim) < Math.abs(v - b) + .1) return this.aim;
    return this.aim = b;
  }

  /* s: { people, objects, px, roll, pitch, front, chosen, mode, zoom, zoomMax }
     pitch는 아래를 볼수록 +, 정면 0. mode는 손으로 고른 종류: auto·person·land·thing */
  judge(s) {
    const mode = s.chosen ? 'auto' : s.mode ?? 'auto'; // 화면을 눌러 고른 주인공이 탭보다 먼저다
    const people = mode === 'land' || mode === 'thing' ? [] : s.people ?? [], onTable = (s.objects ?? []).some(o => o.name === 'dining table' && o.score > .4);
    const objects = (s.objects ?? []).filter(o => o.score > (onTable && FOOD.includes(o.name) ? .2 : .4));
    const big = Math.max(0, ...people.map(p => p.box.y1 - p.box.y0));
    const crowd = mode === 'auto' && !s.chosen && (big < .25 && s.px.vp || big < .16 && s.px.horizon?.sky); // 풍경 속 작은 행인은 주인공이 아니다
    const main = crowd ? [] : people.filter(p => p.box.y1 - p.box.y0 > big * .55);
    const food = objects.filter(o => FOOD.includes(o.name)), animal = objects.filter(o => ANIMAL.includes(o.name));
    const table = (food.length || (onTable && s.pitch > 20)) && (big < .35 || !people.length);
    const thing = objects.filter(o => !DULL.includes(o.name) && !FOOD.includes(o.name)).sort((a, b) => area(b.box) - area(a.box))[0];
    const plain = objects.filter(o => DULL.includes(o.name) && o.name !== 'person' && o.name !== 'dining table').sort((a, b) => area(b.box) - area(a.box))[0];
    const { px } = s, sky = px.horizon && (px.horizon.sky || mode === 'land') ? px.horizon : null;

    const kind = main.length > 1 ? 'group' : main.length ? 'person' : mode === 'person' ? 'none'
      : mode === 'land' ? (sky ? 'land' : px.vp ? 'lines' : px.salient ? 'spot' : 'none')
      : mode === 'thing' ? (table ? 'food' : animal.length ? 'animal' : thing || plain ? 'thing' : px.salient ? 'spot' : 'none')
      : table ? 'food' : animal.length ? 'animal'
      : thing && area(thing.box) > (px.vp ? .25 : .04) ? 'thing' : sky ? 'land' : px.vp ? 'lines' : plain && area(plain.box) > .08 ? 'thing' : px.salient ? 'spot' : 'none';
    if (kind !== this.kind) { this.aim = null; this.high = null; this.kind = kind; this.told = {}; }

    const r = { kind, guides: [], todo: [], why: '', ...this[kind]({ ...s, mode, main, food, animal, thing: thing ?? plain, sky }) };

    if (s.zoom < s.zoomMax && kind !== 'food') for (const x of r.todo) if (x[0] === 'near') x[1] = '다가가거나 확대하세요';

    // 모든 장면에 앞서는 것: 빛과 수평
    const first = [];
    if (px.mean < 38 && px.dark > .6) first.push(['dark', '더 밝은 곳으로 가세요', '너무 어두워 주인공이 보이지 않아요']);
    if (s.roll != null && Math.abs(s.pitch ?? 0) < 50 && Math.abs(s.roll) > 2.5)
      first.push(['roll', s.roll > 0 ? '폰을 시계 방향으로 조금 돌리세요' : '폰을 시계 반대 방향으로 조금 돌리세요', '기울어진 화면은 불안해 보여요']);
    // 당장 바꾸기 어려운 조언은 몇 초만 알려 주고, 그래도 그대로면 찍을 수 있게 넘어간다
    for (const k of SOFT) if (!r.todo.some(t => t[0] === k)) this.told[k] = Math.max(0, (this.told[k] ?? 0) - 1);
    const next = [...first, ...r.todo].find(t => !SOFT.includes(t[0]) || (this.told[t[0]] ?? 0) < 14);
    if (next && SOFT.includes(next[0])) this.told[next[0]] = (this.told[next[0]] ?? 0) + 1;
    const [key, say, why] = next ?? ['ok', r.none ? r.say : '지금 찍으세요', r.why];
    const out = this.settle({ ...r, key, say, why, ready: key === 'ok' && !r.none });
    return { ...out, seen: this.shown.r.kind };
  }

  // 같은 판단이 두 번 이어질 때만 문장을 바꿔 깜빡임을 막는다
  settle(r) {
    const id = r.kind + r.key + r.say;
    if (!this.shown || id === this.shown.id) { this.shown = { id, r }; this.wait = null; return r; }
    this.count = this.wait === id ? this.count + 1 : 1; this.wait = id;
    if (this.count >= 2) { this.shown = { id, r }; this.wait = null; return r; }
    const o = this.shown.r; return { ...r, key: o.key, say: o.say, why: o.why, ready: o.ready && r.ready };
  }

  // 주인공을 목표점으로 보내는 말. 화면 속 물체를 오른쪽으로 보내려면 폰은 왼쪽을 향해야 한다
  move(from, to, why, front, tol = .055) {
    const dx = to.x - from.x, dy = to.y - from.y, ax = Math.abs(dx), ay = Math.abs(dy);
    if (ax < tol && ay < tol) return [];
    if (front) return [['move', '얼굴을 동그라미에 맞추세요', why]];
    const far = Math.max(ax, ay) > .16 ? '' : '조금 ';
    if (ax >= ay) return [['move', `폰을 ${dx > 0 ? '왼쪽' : '오른쪽'}으로 ${far}돌리세요`, why]];
    return [['move', `폰을 ${dy > 0 ? '위' : '아래'}로 ${far}향하세요`, why]];
  }

  person({ main, px, sky, pitch, front, zoom, zoomMax }) {
    const p = main[0], { box: b, eye, head, facing } = p, H = b.y1 - b.y0, todo = [];
    const full = p.ankle.y < .985 && b.y1 < .985, close = head > .3;
    const scenic = full && H < .5;
    const even = px.symmetry > .55;
    let xs, why;
    if (facing) { xs = [close ? (facing > 0 ? .42 : .58) : facing > 0 ? T1 : T2]; why = '바라보는 쪽을 비워 두면 시선이 트여요'; }
    else if (close || even) { xs = [.5]; why = even && !close ? '좌우가 대칭인 배경은 가운데가 힘 있어요' : '정면 얼굴은 가운데가 안정적이에요'; }
    else if (scenic) { xs = [T1, T2]; why = '한쪽에 서면 풍경과 균형이 맞아요'; }
    else { xs = [T1, .5, T2]; }
    const at = { x: full ? cx(b) : eye.x, y: scenic ? cy(b) : full ? cy(b) : eye.y };
    const to = { x: this.pick(at.x, xs), y: scenic ? .62 : full ? .93 - H / 2 : T1 };
    why ??= to.x === .5 ? '가운데에 세우면 인물에 집중돼요' : '삼분할 선에 두면 배경과 균형이 맞아요';
    const eyeWhy = '눈이 위에서 3분의 1에 오면 자연스러워요';

    if (head > .55) todo.push(['far', '한 걸음 뒤로 가세요', '너무 가까우면 얼굴이 왜곡돼요']);
    else if (b.y0 < .012 && !close) todo.push(['top', full || b.y1 < .985 ? '한 걸음 뒤로 가세요' : '폰을 조금 위로 향하세요', '머리 위가 잘렸어요']);
    else if (full && H > .9) todo.push(['far', '한 걸음 뒤로 가세요', '머리 위와 발밑에 숨 쉴 틈이 필요해요']);
    else if (H < .16) todo.push(['near', '몇 걸음 다가가세요', '인물이 작아 주인공으로 보이지 않아요']);
    if (b.y1 > .985 && !close) {
      const tol = Math.max(.02, (p.hip.y - p.sh.y) * .17);
      if (Math.abs(p.knee.y - 1) < tol) todo.push(['joint', '폰을 조금 위로 향하세요', '무릎에서 잘려요. 허벅지까지만 담으세요']);
      else if (Math.abs(p.ankle.y - 1) < tol * 1.3) todo.push(['joint', '한 걸음 뒤로 가세요', '발목에서 잘려요. 발끝까지 담으세요']);
    }
    if (!front && zoom < .9 && !scenic) todo.push(['lens', '1배로 바꾸세요', '넓은 렌즈는 얼굴과 몸을 늘려요']);
    else if (!front && zoom < 1.5 && zoomMax >= 2 && head > .16 && !full) todo.push(['lens', '2배로 확대하고 뒤로 물러나세요', '얼굴이 자연스럽고 배경이 정리돼요']);
    const vertical = Math.abs(to.y - at.y) > Math.abs(to.x - at.x);
    if (!todo.length) todo.push(...this.move(at, to, vertical ? (scenic ? '발밑의 땅이 보이면 안정돼요' : full ? '발밑은 좁게, 머리 위는 넉넉하게 두세요' : eyeWhy) : why, front));
    if (px.horizon && !close && px.horizon.y > b.y0 + head * .25 && px.horizon.y < p.sh.y + head * .1)
      todo.push(['neck', '폰을 조금 낮게 드세요', '배경의 가로선이 머리를 가로질러요']);
    if (!close && poleBehind(px, p)) todo.push(['pole', '옆으로 한 걸음 옮기세요', '머리 뒤에 기둥 같은 선이 있어요']);
    if (full && !scenic && pitch > 14) todo.push(['high', '폰을 허리 높이로 내리고 세우세요', '위에서 찍으면 다리가 짧아 보여요']);
    if (backlit(px, p)) todo.push(['back', '얼굴이 빛을 보게 도세요', '역광이라 얼굴이 어두워요']);

    if (px.vp && Math.abs(px.vp.x - at.x) < .1) why = '배경의 선이 인물에게 모여요';
    const guides = [{ v: to.x }]; if (!full) guides.push({ h: T1 }); else if (sky && scenic) guides.push({ h: nearest(sky.y, [T1, T2]) });
    return { todo, why, guides, box: b, from: at, to, rays: px.vp };
  }

  group({ main, px, front }) {
    const b = union(main.map(p => p.box)), eyes = main.reduce((s, p) => s + p.eye.y, 0) / main.length, todo = [];
    const full = b.y1 < .985, H = b.y1 - b.y0;
    const at = { x: cx(b), y: full ? cy(b) : eyes }, to = { x: .5, y: full ? clamp(.92 - H / 2, .5, .62) : .36 };
    if ((b.x0 < .03 && b.x1 > .97) || (b.x1 - b.x0 > .94)) todo.push(['far', '한 걸음 뒤로 가세요', '양 끝 사람에게 여백이 필요해요']);
    else if (b.y0 < .012) todo.push(['top', full ? '한 걸음 뒤로 가세요' : '폰을 조금 위로 향하세요', '머리 위가 잘렸어요']);
    else if (H < .25 && b.x1 - b.x0 < .5) todo.push(['near', '몇 걸음 다가가세요', '얼굴이 잘 보이지 않아요']);
    if (!todo.length) todo.push(...this.move(at, to, '모두를 가운데에 두면 고르게 보여요', front, .06));
    if (main.some(p => backlit(px, p))) todo.push(['back', '모두 빛을 보게 도세요', '역광이라 얼굴이 어두워요']);
    const tops = main.map(p => p.top), flat = main.length > 2 && Math.max(...tops) - Math.min(...tops) < main[0].head * .25;
    return { todo, why: flat ? '머리 높이를 다르게 하면 더 생동감 있어요' : '여백과 균형이 좋아요', guides: [{ v: .5 }], box: b, from: at, to };
  }

  food({ food, pitch }) {
    if (!food.length) return { none: true, say: '음식을 동그라미에 맞추세요', why: pitch > 58 && pitch < 78 ? '비스듬히 45도나 바로 위가 좋아요' : '그릇 둘레에 여백을 조금 두세요', guides: [{ v: .5 }, { h: .5 }], from: { x: .5, y: .5 }, to: { x: .5, y: .5 } };
    const main = food.slice().sort((a, b) => area(b.box) - area(a.box))[0], b = food.length > 1 ? union(food.map(f => f.box)) : main.box, todo = [];
    const tall = TALL.includes(main.name), size = Math.max(b.x1 - b.x0, b.y1 - b.y0);
    if (pitch != null) {
      if (tall && pitch > 52) todo.push(['angle', '폰을 낮춰 비스듬히 보세요', '높이가 있는 음식은 옆모습이 보여야 해요']);
      else if (!tall && pitch < 32) todo.push(['angle', '더 위에서 내려다보세요', '납작한 음식은 윗면이 보여야 해요']);
      else if (!tall && pitch > 58 && pitch < 78) todo.push(['angle', '바로 위에서 내려다보세요', '어중간한 각도보다 수직이 깔끔해요']);
    }
    if (size > .97) todo.push(['far', '조금 뒤로 가세요', '그릇 둘레에 여백이 필요해요']);
    else if (size < .33) todo.push(['near', '더 가까이 가세요', '음식이 화면의 주인공이 되게 하세요']);
    const at = { x: cx(b), y: cy(b) }, over = pitch > 75, one = food.length === 1 && size < .55;
    const to = { x: this.pick(at.x, one ? [T1, .5, T2] : [.5]), y: over || !one ? .5 : .55 };
    if (!todo.length) todo.push(...this.move(at, to, to.x === .5 ? '가운데에 두면 음식에 집중돼요' : '한쪽에 두고 여백을 살리세요', false, .07));
    return { todo, why: over ? '위에서 보면 배치가 그림처럼 보여요' : '음식의 입체감이 잘 보여요', guides: [{ v: to.x }, { h: to.y }], box: b, from: at, to };
  }

  animal(s) {
    const o = s.animal.slice().sort((a, b) => area(b.box) - area(a.box))[0], r = this.subject(o.box, '동물');
    if (s.pitch > 28) r.todo.unshift(['eye', '동물의 눈높이로 낮추세요', '같은 눈높이에서 표정이 살아나요']);
    return r;
  }
  thing(s) { return this.subject(s.thing.box, '주인공'); }
  subject(b, name) {
    const a = area(b), at = { x: cx(b), y: cy(b) }, large = a > .3, todo = [];
    const to = { x: this.pick(at.x, large ? [.5] : [T1, T2]), y: large ? .5 : nearest(at.y, [T1, .5, T2]) };
    if (Math.max(b.x1 - b.x0, b.y1 - b.y0) > .97) todo.push(['far', '한 걸음 뒤로 가세요', '둘레에 여백이 필요해요']);
    else if (a < .035) todo.push(['near', '더 가까이 가세요', `${name}이 작아 눈에 띄지 않아요`]);
    if (!todo.length) todo.push(...this.move(at, to, large ? '크게 담을 때는 가운데가 힘 있어요' : '삼분할 자리에 두면 눈길이 머물러요', false, .065));
    return { todo, why: large ? '화면을 채워 힘이 있어요' : '여백과 균형이 좋아요', guides: [{ v: to.x }, { h: to.y }], box: b, from: at, to };
  }

  land({ sky, px }) {
    const todo = [], ratio = sky.skyInterest / (sky.groundInterest + 1);
    let y, why;
    if (sky.reflect > .5) { y = .5; why = '반영은 수평선을 가운데 두면 대칭이 살아나요'; }
    else {
      if (this.high == null || (this.high ? ratio > 1.25 : ratio < .8)) this.high = ratio < 1; // high: 수평선을 위쪽에
      y = this.high ? T1 : T2;
      why = this.high ? '땅과 앞쪽 풍경이 더 볼만해요' : '하늘이 더 볼만해요';
    }
    todo.push(...this.move({ x: .5, y: sky.y }, { x: .5, y }, why, false, .05));
    const out = { todo, why: y === .5 ? '위아래 대칭이 잘 맞아요' : '수평선이 삼분할 선에 맞았어요', guides: [{ h: y }], level: { y: sky.y, slope: sky.slope }, rays: px.vp };
    if (px.vp) this.vanish(px, out);
    else if (px.salient && Math.abs(px.salient.y - sky.y) < .35) {
      const at = px.salient, x = this.pick(at.x, [T1, T2]);
      todo.push(...this.move({ x: at.x, y: 0 }, { x, y: 0 }, '눈에 띄는 곳을 삼분할 선에 두세요', false, .07));
      Object.assign(out, { from: at, to: { x, y: at.y } }); out.guides.push({ v: x });
    }
    return out;
  }

  lines({ px, pitch }) {
    const out = { todo: [], why: '', guides: [], rays: px.vp };
    this.vanish(px, out);
    if (pitch < -12 && px.lines.filter(l => l.lean > 78).length >= 2) out.todo.push(['stand', '뒤로 물러나 폰을 똑바로 세우세요', '올려 찍으면 건물이 뒤로 넘어가 보여요']);
    return out;
  }
  vanish(px, out) {
    const v = px.vp, x = this.pick(v.x, px.symmetry > .45 ? [.5] : [T1, .5, T2]);
    const why = x === .5 ? '선이 가운데로 모이면 깊이가 살아나요' : '선이 모이는 곳을 삼분할 선에 두세요';
    out.todo.push(...this.move({ x: v.x, y: 0 }, { x, y: 0 }, why, false, .06));
    out.guides.push({ v: x }); out.from = { x: v.x, y: v.y }; out.to = { x, y: v.y }; out.why = '선이 시선을 안쪽으로 이끌어요';
  }

  spot({ px }) {
    const s = px.salient, r = this.subject({ x0: s.x - s.r, x1: s.x + s.r, y0: s.y - s.r, y1: s.y + s.r }, '주인공');
    r.todo = r.todo.filter(t => t[0] === 'move'); return r;
  }
  none({ mode }) {
    const [say, why] = { person: ['사람을 화면에 담으세요', '얼굴이 보이면 자리를 잡아 드려요'], land: ['지평선이나 길이 보이게 담으세요', '기준선이 있으면 풍경이 안정돼요'], thing: ['찍을 사물을 화면에 담으세요', '못 알아보면 사물을 눌러 주세요'] }[mode]
      ?? ['주인공을 하나 정해 담아 보세요', '무엇을 보여 줄지 정하면 구도가 잡혀요'];
    return { none: true, say, why, guides: [{ v: T1 }, { v: T2 }, { h: T1 }, { h: T2 }] };
  }
}

const area = b => (b.x1 - b.x0) * (b.y1 - b.y0);

function lumaIn(px, x0, x1, y0, y1) {
  let s = 0, n = 0;
  for (let y = Math.floor(clamp(y0, 0, 1) * px.h); y < clamp(y1, 0, 1) * px.h; y++) for (let x = Math.floor(clamp(x0, 0, 1) * px.w); x < clamp(x1, 0, 1) * px.w; x++) { s += px.G[y * px.w + x]; n++; }
  return n ? s / n : null;
}
function backlit(px, p) {
  const r = p.head * .3, hw = r * px.h / px.w, f = lumaIn(px, p.eye.x - hw, p.eye.x + hw, p.eye.y - r * .5, p.eye.y + r);
  const l = lumaIn(px, p.eye.x - hw * 6, p.eye.x - hw * 3, p.eye.y - r * 2, p.eye.y + r), m = lumaIn(px, p.eye.x + hw * 3, p.eye.x + hw * 6, p.eye.y - r * 2, p.eye.y + r);
  const bg = Math.max(l ?? 0, m ?? 0);
  return f != null && f < 62 && bg > 165;
}
// 머리 바로 위로 이어지는 세로선
function poleBehind(px, p) {
  const y1 = Math.floor((p.top - .01) * px.h), y0 = Math.max(1, Math.floor(y1 - px.h * .3)); if (y1 - y0 < px.h * .1) return false;
  const hw = p.head * .35 * px.h, c = p.eye.x * px.w;
  for (let x = Math.max(2, Math.round(c - hw)); x <= Math.min(px.w - 3, c + hw); x++) {
    let hit = 0; for (let y = y0; y < y1; y++) if (Math.max(Math.abs(px.gx[y * px.w + x]), Math.abs(px.gx[y * px.w + x + 1])) > 26) hit++;
    if (hit > (y1 - y0) * .85) return true;
  }
  return false;
}
