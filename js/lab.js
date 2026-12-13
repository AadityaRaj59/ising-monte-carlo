/* Ising Model Lab: live simulator, temperature scan and results gallery (lab view). */
{
const TC = 2 / Math.log(1 + Math.SQRT2);
const $ = id => document.getElementById(id);
const f3 = x => (x < 0 ? '−' : '') + Math.abs(x).toFixed(3);

/* ---------- exact results ---------- */
function ellipK(k) { let a = 1, b = Math.sqrt(1 - k * k); for (let i = 0; i < 30; i++) { const a2 = (a + b) / 2; b = Math.sqrt(a * b); a = a2; } return Math.PI / (2 * a); }
function ellipKE(k) { let a = 1, b = Math.sqrt(1 - k * k), c = k, s = .5 * k * k, p = .5; for (let i = 0; i < 30; i++) { const a2 = (a + b) / 2; c = (a - b) / 2; b = Math.sqrt(a * b); a = a2; p *= 2; s += p * c * c; } const K = Math.PI / (2 * a); return [K, K * (1 - s)]; }
function exactE(t) { const b2 = 2 / t, k = Math.min(2 * Math.sinh(b2) / Math.cosh(b2) ** 2, 1 - 1e-12), th = Math.tanh(b2); return -1 / th * (1 + 2 / Math.PI * (2 * th * th - 1) * ellipK(k)); }
function exactM(t) { return t >= TC ? 0 : Math.pow(1 - Math.sinh(2 / t) ** -4, 0.125); }
function exactC(t) { const be = 1 / t, b2 = 2 * be, k = Math.min(2 * Math.sinh(b2) / Math.cosh(b2) ** 2, 1 - 1e-12), [K, E] = ellipKE(k), t2 = Math.tanh(b2) ** 2;
  return 4 / Math.PI * (be / Math.tanh(b2)) ** 2 * (K - E - (1 - t2) * (Math.PI / 2 + (2 * t2 - 1) * K)); }

/* ---------- simulation engine ---------- */
const cv = $('lattice'), ctx = cv.getContext('2d');
let L, N, s, img, stack, T = 2.269, h = 0, alg = 'M', E = 0, M = 0, sweeps = 0, since = 0, kCl = 1, warmC = 0, warmN = 0;
const DISCARD = 200, HIST = 400;
let acc, histE = [], histM = [];
let rs = (Date.now() ^ 0x9e3779b9) >>> 0 || 1;
const rnd = () => { rs ^= rs << 13; rs >>>= 0; rs ^= rs >>> 17; rs ^= rs << 5; rs >>>= 0; return rs / 4294967296; };
const table = new Float64Array(10);
function buildTable() { for (let a = 0; a < 2; a++) for (let b = 0; b < 5; b++) { const sp = 2 * a - 1, dE = 2 * sp * (2 * b - 4 + h); table[a * 5 + b] = dE > 0 ? Math.exp(-dE / T) : 1; } }
function resetStats() { since = 0; warmC = 0; warmN = 0; acc = {n: 0, e: 0, e2: 0, m: 0, m2: 0}; }
function recompute() { let b = 0, m = 0; for (let i = 0; i < L; i++) for (let j = 0; j < L; j++) { const v = s[i * L + j]; b += v * (s[((i + 1) % L) * L + j] + s[i * L + (j + 1) % L]); m += v; } E = -b - h * m; M = m; }
function setup(size, kind) {
  L = size; N = L * L; s = new Int8Array(N); stack = new Int32Array(N);
  for (let i = 0; i < N; i++) s[i] = kind === 'hot' ? (rnd() < .5 ? -1 : 1) : 1;
  cv.width = cv.height = L; img = ctx.createImageData(L, L); histE = []; histM = [];
  recompute(); resetStats();
}
function metropolisSweep() {
  for (let t = 0; t < N; t++) {
    const k = (rnd() * N) | 0, i = (k / L) | 0, j = k - i * L, si = s[k];
    const nn = s[((i + 1) % L) * L + j] + s[((i - 1 + L) % L) * L + j] + s[i * L + (j + 1) % L] + s[i * L + (j - 1 + L) % L];
    const p = table[((si + 1) >> 1) * 5 + ((nn + 4) >> 1)];
    if (p >= 1 || rnd() < p) { s[k] = -si; E += 2 * si * (nn + h); M -= 2 * si; }
  }
}
function wolffCluster() {
  const pAdd = 1 - Math.exp(-2 / T), k0 = (rnd() * N) | 0, seed = s[k0];
  s[k0] = -seed; stack[0] = k0; let top = 1, size = 1;
  while (top > 0) {
    const k = stack[--top], i = (k / L) | 0, j = k - i * L;
    const a = ((i + 1) % L) * L + j, b = ((i - 1 + L) % L) * L + j, c = i * L + (j + 1) % L, d = i * L + (j - 1 + L) % L;
    if (s[a] === seed && rnd() < pAdd) { s[a] = -seed; stack[top++] = a; size++; }
    if (s[b] === seed && rnd() < pAdd) { s[b] = -seed; stack[top++] = b; size++; }
    if (s[c] === seed && rnd() < pAdd) { s[c] = -seed; stack[top++] = c; size++; }
    if (s[d] === seed && rnd() < pAdd) { s[d] = -seed; stack[top++] = d; size++; }
  }
  return size;
}
function wolffSweep() {
  // learn <cluster size> while discarding, then use a FIXED number of clusters per sweep (unbiased)
  if (since < DISCARD) { let f = 0; while (f < N) { const c = wolffCluster(); f += c; warmC += c; warmN++; } kCl = Math.max(1, Math.round(N / (warmC / warmN))); }
  else for (let c = 0; c < kCl; c++) wolffCluster();
  recompute();
}
function sweep() {
  alg === 'M' ? metropolisSweep() : wolffSweep();
  sweeps++; since++;
  const e = E / N, m = M / N;
  histE.push(e); histM.push(m); if (histE.length > HIST) { histE.shift(); histM.shift(); }
  if (since > DISCARD) { const am = Math.abs(m); acc.n++; acc.e += e; acc.e2 += e * e; acc.m += am; acc.m2 += am * am; }
  if (scan) scanTick(e, m);
}
function draw() {
  const d = img.data;
  for (let k = 0; k < N; k++) { const o = 4 * k; if (s[k] > 0) { d[o] = 57; d[o + 1] = 230; d[o + 2] = 107; } else { d[o] = 2; d[o + 1] = 8; d[o + 2] = 4; } d[o + 3] = 255; }
  ctx.putImageData(img, 0, 0);
}

/* ---------- charts ---------- */
function plot(svg, o) {
  const W = svg.clientWidth, H = svg.clientHeight; if (!W || !H) return;
  const narrow = W < 300, pl = 44, pr = 10, pt = 10, pb = 26;
  const [x0, x1] = o.x, [y0, y1] = o.y;
  const X = v => pl + (W - pl - pr) * (v - x0) / (x1 - x0), Y = v => pt + (H - pt - pb) * (y1 - v) / (y1 - y0);
  const cl = v => Math.max(y0, Math.min(y1, v));
  let g = '';
  for (const t of o.yt) g += `<line x1="${pl}" x2="${W - pr}" y1="${Y(t)}" y2="${Y(t)}" stroke="#14281b"/><text x="${pl - 7}" y="${Y(t) + 4}" text-anchor="end">${o.yf ? o.yf(t) : t}</text>`;
  for (const t of (narrow && o.xtN ? o.xtN : o.xt)) g += `<text x="${X(t)}" y="${H - 7}" text-anchor="middle">${o.xf ? o.xf(t) : t}</text>`;
  if (o.tc) g += `<line x1="${X(TC)}" x2="${X(TC)}" y1="${pt}" y2="${H - pb}" stroke="#5d7565" stroke-dasharray="2 3"/>`;
  if (o.ref != null) g += `<line x1="${pl}" x2="${W - pr}" y1="${Y(o.ref)}" y2="${Y(o.ref)}" stroke="#fff" stroke-opacity=".85" stroke-dasharray="6 4" stroke-width="1.3"/>`;
  if (o.fn) { const p = []; for (let i = 0; i <= 300; i++) { const x = x0 + (x1 - x0) * i / 300, v = o.fn(x); if (isFinite(v)) p.push(`${X(x).toFixed(1)},${Y(cl(v)).toFixed(1)}`); }
    g += `<polyline fill="none" stroke="#fff" stroke-opacity=".85" stroke-width="1.4" stroke-dasharray="6 4" points="${p.join(' ')}"/>`; }
  if (o.line && o.line.length > 1) g += `<polyline fill="none" stroke="#39e66b" stroke-width="2" stroke-linejoin="round" points="${o.line.map(([x, y]) => `${X(x).toFixed(1)},${Y(cl(y)).toFixed(1)}`).join(' ')}"/>`;
  if (o.pts) for (const [x, y, tip] of o.pts) g += `<circle cx="${X(x)}" cy="${Y(cl(y))}" r="5" fill="#39e66b" stroke="#030603" stroke-width="2"><title>${tip}</title></circle><circle cx="${X(x)}" cy="${Y(cl(y))}" r="12" fill="transparent"><title>${tip}</title></circle>`;
  if (o.cur != null) g += `<line x1="${X(o.cur)}" x2="${X(o.cur)}" y1="${pt}" y2="${H - pb}" stroke="#c2ff5c" stroke-opacity=".6"/>`;
  svg.innerHTML = g;
}
function traces() {
  const n = histE.length, off = HIST - n;
  const xt = [0, HIST / 2, HIST - 1], xf = t => t === HIST - 1 ? 'now' : t === 0 ? `−${HIST}` : `−${HIST / 2}`;
  plot($('cE'), {x: [0, HIST - 1], y: [-2, 0], yt: [-2, -1, 0], yf: f3, xt, xf, ref: h === 0 ? exactE(T) : null, line: histE.map((v, i) => [i + off, v])});
  plot($('cM'), {x: [0, HIST - 1], y: [-1, 1], yt: [-1, 0, 1], yf: v => v < 0 ? '−1' : v, xt, xf, line: histM.map((v, i) => [i + off, v])});
}

/* ---------- temperature scan ---------- */
let scan = null, scanRes = [];
const SEQ = 300, SMEAS = 1000;
function scanCharts() {
  const xt = [1.5, 2, 2.5, 3, 3.5], cur = scan ? T : null;
  const pts = k => scanRes.map(r => [r.T, r[k], `T = ${r.T.toFixed(3)} · ${k === 'm' ? '⟨|m|⟩' : k === 'e' ? '⟨e⟩' : 'cᵥ'} = ${f3(r[k])}`]);
  plot($('sM'), {x: [1.5, 3.5], y: [0, 1], yt: [0, .5, 1], xt, tc: true, fn: exactM, pts: pts('m'), cur});
  plot($('sE'), {x: [1.5, 3.5], y: [-2, -.6], yt: [-2, -1.6, -1.2, -.8], yf: v => '−' + Math.abs(v).toFixed(1), xt, tc: true, fn: exactE, pts: pts('e'), cur});
  plot($('sC'), {x: [1.5, 3.5], y: [0, 2.6], yt: [0, 1, 2], xt, tc: true, fn: t => Math.abs(t - TC) < 2e-3 ? NaN : exactC(t), pts: pts('c'), cur});
}
function lock(on) { ['T', 'h', 'L', 'step', 'hot', 'cold', 'sL', 'sN', 'algM', 'algW'].forEach(i => $(i).disabled = on); document.querySelectorAll('[data-t]').forEach(b => b.disabled = on); }
function startScan() {
  const n = +$('sN').value, temps = Array.from({length: n}, (_, i) => 1.5 + 2 * i / (n - 1));
  h = 0; $('h').value = 0; $('hout').textContent = '0.00';
  $('L').value = $('sL').value; setup(+$('sL').value, 'cold');
  scanRes = []; scan = {temps, i: 0, n: 0, a: null};
  setT(temps[0]); lock(true); running = true; $('play').textContent = 'Pause';
  $('scanBtn').textContent = 'Stop scan'; scanCharts();
}
function stopScan(done) {
  scan = null; lock(false); $('scanBtn').textContent = 'Run scan';
  $('scanNote').textContent = done ? `Scan complete: ${scanRes.length} points on a ${L} × ${L} lattice. The points round off near Tc where the exact curves have a kink or a spike: that is the finite-size effect the full study analyses.` : 'Scan stopped.';
  scanCharts();
}
function scanTick(e, m) {
  scan.n++;
  if (scan.n <= SEQ) return;
  if (!scan.a) scan.a = {n: 0, e: 0, e2: 0, m: 0};
  const a = scan.a; a.n++; a.e += e; a.e2 += e * e; a.m += Math.abs(m);
  if (a.n >= SMEAS) {
    const me = a.e / a.n;
    scanRes.push({T, m: a.m / a.n, e: me, c: N * (a.e2 / a.n - me * me) / (T * T)});
    scan.i++; scan.n = 0; scan.a = null;
    $('scanBar').style.width = (100 * scan.i / scan.temps.length) + '%';
    if (scan.i >= scan.temps.length) { stopScan(true); return; }
    setT(scan.temps[scan.i]); scanCharts();
  }
  $('scanNote').textContent = `Scanning: T = ${T.toFixed(3)}, point ${scan.i + 1} of ${scan.temps.length} (${scan.n <= SEQ ? 'equilibrating' : 'measuring'}).`;
}

/* ---------- readouts & loop ---------- */
function readouts() {
  $('sweeps').textContent = sweeps.toLocaleString();
  const n = acc.n;
  if (n > 5) { const me = acc.e / n, mm = acc.m / n;
    $('eAvg').textContent = f3(me); $('mAvg').textContent = mm.toFixed(3);
    $('cv').textContent = (N * (acc.e2 / n - me * me) / (T * T)).toFixed(3); $('chi').textContent = (N * (acc.m2 / n - mm * mm) / T).toFixed(2);
  } else ['eAvg', 'mAvg', 'cv', 'chi'].forEach(i => $(i).textContent = '–');
  $('eEx').textContent = h === 0 ? `exact (L = ∞) ${f3(exactE(T))}` : 'exact values need h = 0';
  $('mEx').textContent = h === 0 ? `exact (L = ∞) ${exactM(T).toFixed(3)}` : 'exact values need h = 0';
  $('avgNote').textContent = n > 5 ? `Averaged over ${n.toLocaleString()} sweeps since your last change.` : `Equilibrating: ${Math.min(since, DISCARD)} of ${DISCARD} sweeps discarded before averaging.`;
  $('badge').textContent = `T = ${T.toFixed(3)}${h ? `  h = ${h.toFixed(2)}` : ''}  ·  ${L}²`;
}
const labOn = () => document.body.dataset.view === 'lab';  // the theory view pauses the lab
let running = true, spf = 2, last = performance.now(), cnt = 0, frame = 0;
function loop(now) {
  const on = labOn();
  if (running && on) {
    if (scan) { const t0 = performance.now(); let k = 0; while (scan && performance.now() - t0 < 14) { sweep(); k++; } cnt += k; }
    else { for (let i = 0; i < spf; i++) sweep(); cnt += spf; }
    draw();
  }
  if (on && ++frame % 4 === 0) { readouts(); traces(); if (scan) scanCharts(); }
  if (now - last > 1000) { $('rate').textContent = Math.round(cnt * 1000 / (now - last)); cnt = 0; last = now; }
  requestAnimationFrame(loop);
}

/* ---------- controls ---------- */
function setT(v) { T = +v; $('T').value = T; $('Tout').textContent = T.toFixed(3); buildTable(); resetStats(); }
function setAlg(a, msg) {
  alg = a; $('algM').setAttribute('aria-pressed', a === 'M'); $('algW').setAttribute('aria-pressed', a === 'W');
  $('algNote').textContent = msg || (a === 'M' ? 'Metropolis: single-spin flips. Slows down near Tc.' : 'Wolff: flips whole clusters, so it decorrelates far faster near Tc.');
  resetStats();
}
$('T').addEventListener('input', e => setT(e.target.value));
document.querySelectorAll('[data-t]').forEach(b => b.addEventListener('click', () => setT(b.dataset.t)));
$('h').addEventListener('input', e => { h = +e.target.value; $('hout').textContent = h.toFixed(2); if (h !== 0 && alg === 'W') setAlg('M', 'Switched to Metropolis: the Wolff algorithm here needs h = 0.'); buildTable(); recompute(); resetStats(); });
$('spf').addEventListener('input', e => { spf = +e.target.value; $('spfOut').textContent = `${spf} sweep${spf > 1 ? 's' : ''}/frame`; });
$('L').addEventListener('change', e => { setup(+e.target.value, 'hot'); draw(); });
$('play').addEventListener('click', () => { running = !running; $('play').textContent = running ? 'Pause' : 'Play'; });
$('step').addEventListener('click', () => { sweep(); draw(); readouts(); traces(); });
$('hot').addEventListener('click', () => { setup(L, 'hot'); draw(); });
$('cold').addEventListener('click', () => { setup(L, 'cold'); draw(); });
$('algM').addEventListener('click', () => setAlg('M'));
$('algW').addEventListener('click', () => { if (h !== 0) { h = 0; $('h').value = 0; $('hout').textContent = '0.00'; buildTable(); recompute(); } setAlg('W'); });
$('scanBtn').addEventListener('click', () => scan ? stopScan(false) : startScan());
document.addEventListener('keydown', e => {
  if (!labOn() || e.target.closest('input,select,textarea,button') || e.metaKey || e.ctrlKey) return;
  if (e.key === ' ') { e.preventDefault(); $('play').click(); }
  else if (e.key === 'r' && !scan) $('hot').click();
});
$('copy').addEventListener('click', async () => {
  const txt = $('cmds').textContent.split('\n').map(l => l.replace(/\s+#.*$/, '')).filter(l => l.trim() && !l.trim().startsWith('#')).join('\n');
  try { await navigator.clipboard.writeText(txt); $('copy').textContent = 'Copied'; } catch { $('copy').textContent = 'Select and copy'; }
  setTimeout(() => $('copy').textContent = 'Copy', 1800);
});

/* ---------- results gallery ---------- */
const figs = [
  ['observables.png', 'Thermodynamics across the transition', 'Energy, magnetisation, specific heat and susceptibility for L = 8 to 128 against the exact solution. The peaks sharpen and move toward Tc as the lattice grows.', true],
  ['snapshots.png', 'What the spins look like', 'One domain below Tc, clusters on every scale at Tc, noise above it.', true],
  ['binder.png', 'Binder cumulant crossing', 'U₄ is scale-free at Tc, so every lattice size crosses at one point: 2.2694 vs the exact 2.26919.'],
  ['m_histogram.png', 'Spontaneous symmetry breaking', 'P(m) has two peaks below Tc, broad shoulders at Tc, and one peak above it.'],
  ['fss_collapse.png', 'Data collapse', 'Rescaled with the exact exponents, five lattice sizes fall onto one universal curve.', true],
  ['fss_peaks.png', 'Critical exponents from scaling', 'χ_max ∝ L^1.752, |m|(Tc) ∝ L^−0.123, logarithmic c_v peak, and T*(L) → Tc.', true],
  ['autocorrelation.png', 'Critical slowing down', 'At Tc, Metropolis needs ~3 000 sweeps per independent sample on 128²; Wolff needs ~2.'],
  ['equilibration.png', 'Equilibration', 'Hot and cold starts reach the same equilibrium, which is why early sweeps are discarded.'],
  ['hysteresis.png', 'Hysteresis in a field', 'Below Tc a metastable state survives until it nucleates, so m(h) loops. Above Tc the loops close.', true],
];
$('gallery').innerHTML = figs.map(([f, t, c, w]) => `<figure class="${w ? 'wide' : ''}"><button class="img" data-src="figures/${f}" aria-label="Enlarge: ${t}"><img src="figures/${f}" alt="${t}" loading="lazy"></button><figcaption><b>${t}</b>${c}</figcaption></figure>`).join('');
$('gallery').addEventListener('click', e => { const b = e.target.closest('button.img'); if (!b) return; $('zoomImg').src = b.dataset.src; $('zoomImg').alt = b.getAttribute('aria-label'); $('zoom').showModal(); });
$('zoomClose').addEventListener('click', () => $('zoom').close());
$('zoom').addEventListener('click', e => { if (e.target === $('zoom')) $('zoom').close(); });

const ro = new ResizeObserver(() => { traces(); scanCharts(); });
['cE', 'cM', 'sM', 'sE', 'sC'].forEach(i => ro.observe($(i)));
setup(128, 'hot'); setT(2.269); draw(); scanCharts(); requestAnimationFrame(loop);
}
