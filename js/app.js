/* Ising Model Lab: the shell around the lab.
   - Two views, Theory and Lab, routed on plain #names.
   - Moving between them plays a "spin-flip wave": a grid of spins flips outward from
     the click point, covers the screen, the view changes underneath, and the wave reveals it.
   - Hover descriptions for anything with data-tip.
   - Live mini-lattices, scroll reveals and video autoplay on the theory view. */
{
const $ = id => document.getElementById(id);
const LAB = ['lab', 'simulator', 'scan', 'results', 'method', 'run'];
const viewOf = r => (LAB.includes(r) ? 'lab' : 'theory');
const reduce = matchMedia('(prefers-reduced-motion: reduce)');
const easeIO = p => (p < .5 ? 4 * p * p * p : 1 - (-2 * p + 2) ** 3 / 2);
const easeOut = p => 1 - (1 - p) ** 3;
let current = null, busy = false;

/* ---------- spin-flip wave transition ---------- */
const wave = (() => {
  const c = $('wave'), ctx = c.getContext('2d');
  let cells = [], W = 0, H = 0, size = 24;
  function build(ox, oy) {
    const dpr = Math.min(2, devicePixelRatio || 1);
    W = innerWidth; H = innerHeight; c.width = W * dpr; c.height = H * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    size = W < 600 ? 18 : 24;
    const cols = Math.ceil(W / size), rows = Math.ceil(H / size);
    const far = Math.hypot(Math.max(ox, W - ox), Math.max(oy, H - oy)) || 1;
    cells = [];
    for (let r = 0; r < rows; r++) for (let q = 0; q < cols; q++) {
      const d = Math.hypot((q + .5) * size - ox, (r + .5) * size - oy) / far;
      cells.push({x: q * size, y: r * size, a: d * .78 + Math.random() * .12, up: Math.random() < .55});
    }
  }
  function frame(p, covering) {
    ctx.clearRect(0, 0, W, H);
    const P = p * 1.06;
    for (const k of cells) {
      let l = (P - k.a) / .14; l = l < 0 ? 0 : l > 1 ? 1 : l;
      const cover = covering ? l : 1 - l;
      if (cover > 0) { ctx.globalAlpha = cover; ctx.fillStyle = '#030603'; ctx.fillRect(k.x, k.y, size, size); }
      if (l > 0 && l < 1) {                       // the wavefront: spins flash green as they flip
        const f = Math.sin(l * Math.PI), s = size * (.3 + .5 * f), o = (size - s) / 2;
        ctx.globalAlpha = f * (k.up ? .95 : .3); ctx.fillStyle = '#39e66b';
        ctx.fillRect(k.x + o, k.y + o, s - 1, s - 1);
      }
    }
    ctx.globalAlpha = 1;
  }
  const run = (ms, fn) => new Promise(res => {
    const t0 = performance.now();
    const step = now => { const p = Math.min(1, (now - t0) / ms); fn(p); p < 1 ? requestAnimationFrame(step) : res(); };
    requestAnimationFrame(step);
  });
  return {
    async cover(o) { build(o.x, o.y); c.classList.add('on'); await run(640, p => frame(easeIO(p), true)); ctx.fillStyle = '#030603'; ctx.fillRect(0, 0, W, H); },
    async reveal() { await run(760, p => frame(easeOut(p), false)); c.classList.remove('on'); ctx.clearRect(0, 0, W, H); },
  };
})();

/* ---------- views & routing ---------- */
function showView(v) {
  document.body.dataset.view = v;
  $('view-theory').hidden = v !== 'theory';
  $('view-lab').hidden = v !== 'lab';
  current = v;
  if (v !== 'theory') $('storyVideo').pause();
}
function scrollToRoute(r, smooth) {
  const el = (r === 'theory' || r === 'lab') ? null : $(r);
  if (el) el.scrollIntoView({behavior: smooth ? 'smooth' : 'instant', block: 'start'});
  else window.scrollTo({top: 0, behavior: smooth ? 'smooth' : 'instant'});
}
function setHash(r) { try { if (location.hash.slice(1) !== r) history.pushState(null, '', '#' + r); } catch { /* sandboxed: keep going */ } }
function enterAnim(v) { const el = $('view-' + v); el.classList.remove('entering'); void el.offsetWidth; el.classList.add('entering'); }

async function go(r, origin, push = true) {
  if (busy) return;
  const v = viewOf(r);
  hideTip();
  if (v === current) { scrollToRoute(r, true); if (push) setHash(r); ink(r); return; }
  busy = true;
  if (reduce.matches || !current) {
    showView(v); scrollToRoute(r, false); ink(r); if (push) setHash(r); if (current) enterAnim(v);
  } else {
    const o = origin || {x: innerWidth / 2, y: innerHeight / 2};
    await wave.cover(o);
    showView(v); scrollToRoute(r, false); enterAnim(v); ink(r); if (push) setHash(r);
    await wave.reveal();
  }
  busy = false;
}
document.addEventListener('click', e => {
  const a = e.target.closest('[data-route]');
  if (a) {
    e.preventDefault();
    const rect = a.getBoundingClientRect();
    const o = e.clientX || e.clientY ? {x: e.clientX, y: e.clientY} : {x: rect.left + rect.width / 2, y: rect.top + rect.height / 2};
    go(a.dataset.route, o);
    return;
  }
  const s = e.target.closest('[data-scroll]');
  if (s) { e.preventDefault(); $(s.dataset.scroll).scrollIntoView({behavior: reduce.matches ? 'auto' : 'smooth', block: 'center'}); }
});
addEventListener('popstate', () => go(location.hash.slice(1) || 'theory', null, false));

/* ---------- sliding tab indicator ---------- */
const tabs = [...document.querySelectorAll('#tabs a')];
function ink(r) {
  const key = r === 'lab' ? 'simulator' : r;
  const a = tabs.find(t => t.dataset.route === key) || tabs[0];
  tabs.forEach(t => (t === a ? t.setAttribute('aria-current', 'true') : t.removeAttribute('aria-current')));
  $('ink').style.width = (a.offsetWidth - 20) + 'px';
  $('ink').style.transform = `translateX(${a.offsetLeft + 10}px)`;
}
addEventListener('resize', () => ink(location.hash.slice(1) || 'theory'));
const spy = new IntersectionObserver(es => {
  if (busy || current !== 'lab') return;
  for (const e of es) if (e.isIntersecting) ink(e.target.id);
}, {rootMargin: '-40% 0px -55% 0px'});
LAB.slice(1).forEach(id => $(id) && spy.observe($(id)));

/* ---------- hover descriptions ---------- */
const tip = $('tip');
let tipEl = null, tipTimer = 0;
function placeTip(el) {
  tip.textContent = el.dataset.tip; tip.classList.remove('above');
  const r = el.getBoundingClientRect(), tw = tip.offsetWidth, th = tip.offsetHeight;
  const x = Math.max(8, Math.min(innerWidth - tw - 8, r.left + r.width / 2 - tw / 2));
  let y = r.bottom + 10;
  if (y + th > innerHeight - 8) { y = r.top - th - 10; tip.classList.add('above'); }
  tip.style.left = x + 'px'; tip.style.top = y + 'px';
  tip.style.setProperty('--ax', Math.max(12, Math.min(tw - 12, r.left + r.width / 2 - x)) + 'px');
}
function showTip(el, delay) {
  clearTimeout(tipTimer);
  tipTimer = setTimeout(() => {
    if (busy) return;
    if (tipEl && tipEl !== el) tipEl.removeAttribute('aria-describedby');
    tipEl = el; placeTip(el); tip.classList.add('on'); tip.setAttribute('aria-hidden', 'false'); el.setAttribute('aria-describedby', 'tip');
  }, delay);
}
function hideTip() {
  clearTimeout(tipTimer); tip.classList.remove('on'); tip.setAttribute('aria-hidden', 'true');
  if (tipEl) tipEl.removeAttribute('aria-describedby'); tipEl = null;
}
document.addEventListener('pointerover', e => {
  const el = e.target.closest('[data-tip]');
  if (!el || el === tipEl) return;
  showTip(el, e.pointerType === 'touch' ? 0 : 280);
  if (e.pointerType === 'touch') setTimeout(() => { if (tipEl === el) hideTip(); }, 2800);
});
document.addEventListener('pointerout', e => { const el = e.target.closest('[data-tip]'); if (el && !el.contains(e.relatedTarget)) hideTip(); });
document.addEventListener('focusin', e => { const el = e.target.closest('[data-tip]'); if (el && el.matches(':focus-visible')) showTip(el, 0); });
document.addEventListener('focusout', hideTip);
document.addEventListener('keydown', e => { if (e.key === 'Escape') hideTip(); });
addEventListener('scroll', () => { if (tipEl) hideTip(); }, {passive: true});

/* ---------- theory view: scroll reveals ---------- */
const rvObs = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add('in'); rvObs.unobserve(e.target); } }), {rootMargin: '0px 0px -8% 0px'});
document.querySelectorAll('.rv').forEach(el => rvObs.observe(el));

/* ---------- theory view: video plays only while seen ---------- */
const vid = $('storyVideo');
const VIDEOS = {
  film: {src: 'figures/ising_film.mp4', poster: 'figures/ising_film_poster.jpg',
    label: '3D film: one spin flips among its neighbours, thousands of hot spins cool into order, clusters of every size appear at the tipping point, measured curves cross at Tc, and the title forms out of noise',
    cap: ''},
  real: {src: 'figures/ising_simulation.mp4', poster: 'figures/ising_simulation_poster.jpg',
    label: 'Simulation video: ten thousand spins cooled through the tipping point and heated again',
    cap: 'The real thing: this project\'s Metropolis simulation on 10 000 spins, cooled through the tipping point until it becomes a magnet, then heated until the order melts.'},
};
document.querySelectorAll('[data-video]').forEach(b => b.addEventListener('click', () => {
  const v = VIDEOS[b.dataset.video];
  if (vid.getAttribute('src') === v.src) return;
  document.querySelectorAll('[data-video]').forEach(x => x.setAttribute('aria-pressed', x === b));
  vid.poster = v.poster; vid.src = v.src; vid.setAttribute('aria-label', v.label); $('vcap').textContent = v.cap;
  if (!reduce.matches) vid.play().catch(() => {});
}));
new IntersectionObserver(([e]) => {
  if (e.isIntersecting && current === 'theory' && !reduce.matches) vid.play().catch(() => {});
  else vid.pause();
}, {threshold: .45}).observe(vid);

/* ---------- theory view: three live mini-lattices ---------- */
const minis = [...document.querySelectorAll('.mini canvas')].map(cv => {
  const L = cv.width, N = L * L, T = +cv.dataset.t, ctx = cv.getContext('2d');
  const m = {cv, L, N, T, ctx, img: ctx.createImageData(L, L), s: new Int8Array(N), seen: false, born: 0, spf: T < 2 ? 3 : T < 3 ? 2 : 1, tab: new Float64Array(5)};
  for (let b = 0; b < 5; b++) { const dE = 2 * (2 * b - 4); m.tab[b] = dE > 0 ? Math.exp(-dE / T) : 1; }
  const seed = () => { for (let i = 0; i < N; i++) m.s[i] = Math.random() < .5 ? -1 : 1; m.born = performance.now(); };
  m.seed = seed; seed();
  new IntersectionObserver(([e]) => { m.seen = e.isIntersecting; }).observe(cv);
  return m;
});
function miniSweep(m) {
  const {L, N, s, tab} = m;
  for (let t = 0; t < N; t++) {
    const k = (Math.random() * N) | 0, i = (k / L) | 0, j = k - i * L, si = s[k];
    const nn = s[((i + 1) % L) * L + j] + s[((i - 1 + L) % L) * L + j] + s[i * L + (j + 1) % L] + s[i * L + (j - 1 + L) % L];
    const p = tab[(si * nn + 4) >> 1];           // dE = 2 si nn, so index by si*nn
    if (p >= 1 || Math.random() < p) s[k] = -si;
  }
}
function miniDraw(m) {
  const d = m.img.data;
  for (let k = 0; k < m.N; k++) { const o = 4 * k, up = m.s[k] > 0; d[o] = up ? 57 : 2; d[o + 1] = up ? 230 : 8; d[o + 2] = up ? 107 : 4; d[o + 3] = 255; }
  m.ctx.putImageData(m.img, 0, 0);
}
function miniLoop(now) {
  if (current === 'theory') for (const m of minis) {
    if (!m.seen) continue;
    for (let i = 0; i < m.spf; i++) miniSweep(m);
    if (m.T < 2 && now - m.born > 22000) m.seed();    // the cold one replays its ordering story
    miniDraw(m);
  }
  requestAnimationFrame(miniLoop);
}
minis.forEach(miniDraw);
requestAnimationFrame(miniLoop);

/* ---------- start ---------- */
const start = location.hash.slice(1);
go(start && (LAB.includes(start) || start === 'theory') ? start : 'theory', null, false);
requestAnimationFrame(() => ink(start && LAB.includes(start) ? start : 'theory'));
}
