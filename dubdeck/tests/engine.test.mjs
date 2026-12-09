// Measures every effect of web/engine.js by rendering test signals offline in headless Chromium.
// Run: node tests/engine.test.mjs   (exit code 1 when a check fails)
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const web = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const types = { '.js': 'text/javascript', '.html': 'text/html' };
const server = http.createServer((req, res) => {
  const name = req.url === '/' ? '/blank.html' : req.url.split('?')[0];
  if (name === '/blank.html') { res.writeHead(200, { 'content-type': 'text/html' }); res.end('<!doctype html><title>t</title>'); return; }
  const file = path.join(web, path.basename(name));
  if (!fs.existsSync(file)) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'content-type': types[path.extname(file)] || 'application/octet-stream' });
  res.end(fs.readFileSync(file));
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${server.address().port}/`;
const browser = await chromium.launch();
const page = await browser.newPage();
page.on('console', (m) => { if (m.type() === 'error') console.log('  [page error]', m.text()); });
page.on('pageerror', (e) => console.log('  [page exception]', e.message));
await page.goto(base);
await page.addScriptTag({ url: base + 'engine.js' });

// helpers that live in the page
await page.evaluate(() => {
  const D = self.DubDeck, SR = 48000;
  const T = (self.T = { SR });
  T.fx = (changes) => {
    const fx = JSON.parse(JSON.stringify(D.DEFAULT_FX));
    for (const k in changes) Object.assign(fx[k], changes[k]);
    return fx;
  };
  // run `make(ctx)` -> source node through an engine set to `fx`; returns [left, right]
  T.run = async (seconds, fx, make, opts) => {
    const ctx = new OfflineAudioContext(2, Math.round(seconds * SR), SR);
    let worklet = false;
    try { await ctx.audioWorklet.addModule('worklet.js'); worklet = true; } catch (e) { T.workletError = String(e); }
    const engine = new D.Engine(ctx, Object.assign({ instant: true, worklet }, opts || {}));
    engine.apply(fx);
    if (opts && opts.tempo) engine.lockTempo(opts.tempo);
    await engine.ready();
    const src = make(ctx);
    src.connect(engine.input); engine.output.connect(ctx.destination);
    const out = await ctx.startRendering();
    await new Promise((r) => setTimeout(r, 30));
    T.last = engine;
    return [out.getChannelData(0), out.getChannelData(1)];
  };
  T.buffer = (ctx, fill, seconds, channels) => {
    const b = ctx.createBuffer(channels || 2, Math.round(seconds * SR), SR);
    for (let c = 0; c < b.numberOfChannels; c++) { const d = b.getChannelData(c); for (let i = 0; i < d.length; i++) d[i] = fill(i / SR, c, i); }
    const s = ctx.createBufferSource(); s.buffer = b; s.start(); return s;
  };
  T.sine = (freq, amp, seconds) => (ctx) => T.buffer(ctx, (t) => amp * Math.sin(2 * Math.PI * freq * t), seconds);
  T.rms = (d, from, to) => { let s = 0; const a = Math.round(from * SR), b = Math.round(to * SR); for (let i = a; i < b; i++) s += d[i] * d[i]; return Math.sqrt(s / (b - a)); };
  T.peak = (d, from, to) => { let m = 0; const a = Math.round((from || 0) * SR), b = to ? Math.round(to * SR) : d.length; for (let i = a; i < b; i++) m = Math.max(m, Math.abs(d[i])); return m; };
  T.db = (x) => 20 * Math.log10(x + 1e-12);
  T.rand = (seed) => { let a = seed >>> 0; return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };
  // pink-ish noise, two independent channels, about `amp` RMS
  T.pink = (amp, seconds, seed) => (ctx) => {
    const r = [T.rand(seed || 1), T.rand((seed || 1) + 99)], st = [[0, 0, 0], [0, 0, 0]];
    return T.buffer(ctx, (t, c) => {
      const w = r[c]() * 2 - 1, s = st[c];
      s[0] = 0.99765 * s[0] + w * 0.099046; s[1] = 0.963 * s[1] + w * 0.2965164; s[2] = 0.57 * s[2] + w * 1.0526913;
      return amp * 0.55 * (s[0] + s[1] + s[2] + w * 0.1848);
    }, seconds);
  };
  // gain of a sine through the engine, in dB (quiet enough to stay under the limiter)
  T.gainAt = async (freq, fx, amp) => {
    amp = amp || 0.01;
    const [l] = await T.run(1.2, fx, T.sine(freq, amp, 1.2));
    return T.db(T.rms(l, 0.6, 1.1) / (amp / Math.SQRT2));
  };
  // a drum loop with real timing: kicks, snares and hats at `bpm`
  T.drums = (bpm, pattern, seconds, swing) => (ctx) => {
    const n = Math.round(seconds * SR), L = new Float32Array(n), r = T.rand(5);
    const sixteenth = 60 / bpm / 4;
    const add = (t, make, len) => { const a = Math.round(t * SR); for (let i = 0; i < len * SR && a + i < n; i++) L[a + i] += make(i / SR); };
    const steps = Math.ceil(seconds / sixteenth);
    for (let s = 0; s < steps; s++) {
      const k = s % 16, t = s * sixteenth + (swing && s % 2 ? swing * sixteenth : 0);
      if (pattern.kick.includes(k)) add(t, (x) => 0.7 * Math.sin(2 * Math.PI * (48 * x + 9 * (1 - Math.exp(-x * 28)))) * Math.exp(-x * 13), 0.3);
      if (pattern.snare.includes(k)) add(t, (x) => 0.35 * (r() * 2 - 1) * Math.exp(-x * 28), 0.15);
      if (pattern.hat.includes(k)) { let last = 0; add(t, (x) => { const w = r() * 2 - 1, h = w - last; last = w; return 0.12 * h * Math.exp(-x * 90); }, 0.05); }
    }
    return T.buffer(ctx, (t, c, i) => L[i], seconds);
  };
});

const results = [];
function check(name, value, ok, note) {
  results.push({ name, value, ok });
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}: ${value}${note ? '  (' + note + ')' : ''}`);
}
const within = (v, lo, hi) => v >= lo && v <= hi;
const f1 = (v) => (v >= 0 ? '+' : '') + v.toFixed(1);

// 1. nothing switched on: the sound comes out as it went in
{
  const r = await page.evaluate(async () => {
    const g = {};
    for (const f of [40, 100, 1000, 8000, 16000]) g[f] = await T.gainAt(f, T.fx({}));
    const [l] = await T.run(1.5, T.fx({}), T.sine(1000, 0.5, 1.5));
    return { g, loud: T.db(T.rms(l, 0.8, 1.4) / (0.5 / Math.SQRT2)), worklet: T.last.beatNode !== null, err: T.workletError || '' };
  });
  check('worklet loads', r.worklet + (r.err ? ' ' + r.err : ''), r.worklet);
  for (const f in r.g) check(`flat at ${f} Hz with everything off`, f1(r.g[f]) + ' dB', within(r.g[f], f === '16000' ? -1.5 : -0.6, 0.6));
  check('a -6 dBFS tone passes at unity', f1(r.loud) + ' dB', within(r.loud, -0.6, 0.6));
}

// 2. bass, sub, EQ
{
  const r = await page.evaluate(async () => ({
    b50: await T.gainAt(50, T.fx({ bass: { gain: 12, freq: 100 } })),
    b1k: await T.gainAt(1000, T.fx({ bass: { gain: 12, freq: 100 } })),
    max50: await T.gainAt(50, T.fx({ bass: { gain: 24, freq: 100 } }), 0.002),
    sub48: await T.gainAt(48, T.fx({ bass: { sub: 10 } })),
    sub200: await T.gainAt(200, T.fx({ bass: { sub: 10 } })),
    off: await T.gainAt(50, T.fx({ bass: { on: false, gain: 12, sub: 10 } })),
    eq910: await T.gainAt(910, T.fx({ eq: { on: true, b: [0, 0, 6, 0, 0] } })),
    eq14k: await T.gainAt(14000, T.fx({ eq: { on: true, b: [0, 0, 0, 0, -9] } })),
  }));
  check('bass +12 dB at 100 Hz lifts 50 Hz', f1(r.b50) + ' dB', within(r.b50, 10.5, 12.5));
  check('bass leaves 1 kHz alone', f1(r.b1k) + ' dB', within(r.b1k, -0.6, 0.6));
  check('bass at max (+24 dB shelf at 100 Hz) lifts 50 Hz', f1(r.max50) + ' dB', within(r.max50, 19.5, 22.5), 'an octave under the corner a shelf has most of its gain');
  check('sub +10 dB lifts 48 Hz', f1(r.sub48) + ' dB', within(r.sub48, 9, 10.6));
  check('sub leaves 200 Hz nearly alone', f1(r.sub200) + ' dB', within(r.sub200, -0.5, 1.2));
  check('bass switched off does nothing', f1(r.off) + ' dB', within(r.off, -0.6, 0.6));
  check('EQ +6 dB at 910 Hz', f1(r.eq910) + ' dB', within(r.eq910, 5.4, 6.4));
  check('EQ -9 dB shelf at 14 kHz', f1(r.eq14k) + ' dB', within(r.eq14k, -8.5, -3.5));
}

// 3. beat boost: hits come up, held notes and the rest of the band do not
{
  const r = await page.evaluate(async () => {
    const kicks = (ctx) => T.buffer(ctx, (t) => { const x = t % 0.6; return 0.1 * Math.sin(2 * Math.PI * 55 * x) * Math.exp(-x * 9); }, 4.8);
    const on = T.fx({ beat: { on: true, amount: 100 } }), off = T.fx({});
    const [a] = await T.run(4.8, on, kicks), [b] = await T.run(4.8, off, kicks);
    const [s] = await T.run(3, on, T.sine(60, 0.1, 3));
    const [h] = await T.run(1.5, on, T.sine(2000, 0.05, 1.5));
    const [half] = await T.run(4.8, T.fx({ beat: { on: true, amount: 50 } }), kicks);
    let jump = 0;
    for (let i = 1; i < a.length; i++) jump = Math.max(jump, Math.abs(a[i] - a[i - 1]));
    return {
      hit: T.db(T.peak(a, 2.4, 4.8) / T.peak(b, 2.4, 4.8)), halfHit: T.db(T.peak(half, 2.4, 4.8) / T.peak(b, 2.4, 4.8)),
      body: T.db(T.rms(a, 2.4, 4.8) / T.rms(b, 2.4, 4.8)),
      held: T.db(T.rms(s, 2, 2.9) / (0.1 / Math.SQRT2)), high: T.db(T.rms(h, 0.8, 1.4) / (0.05 / Math.SQRT2)), jump,
    };
  });
  check('beat boost 100% lifts the peak of each kick', f1(r.hit) + ' dB', within(r.hit, 5, 10));
  check('beat boost 50% lifts it about half as far', f1(r.halfHit) + ' dB', within(r.halfHit, 1.5, r.hit - 1));
  check('a held bass note is not lifted', f1(r.held) + ' dB', within(r.held, -1, 1));
  check('2 kHz is not touched', f1(r.high) + ' dB', within(r.high, -0.6, 0.6));
  check('no click from the gain moving', r.jump.toFixed(4) + ' largest step', r.jump < 0.03);
}

// 4. drive: loudness stays about level while distortion rises
{
  const r = await page.evaluate(async () => {
    const out = {};
    const [ref] = await T.run(3, T.fx({}), T.pink(0.12, 3, 3));
    const base = T.rms(ref, 1, 2.9);
    for (const amount of [0, 25, 50, 75, 100]) {
      const [l] = await T.run(3, T.fx({ drive: { on: true, amount } }), T.pink(0.12, 3, 3));
      const [s] = await T.run(1.2, T.fx({ drive: { on: true, amount } }), T.sine(220, 0.25, 1.2));
      // share of the tone's power that is not at 220 Hz
      let re = 0, im = 0, tot = 0; const a = Math.round(0.6 * T.SR), b = Math.round(1.1 * T.SR);
      for (let i = a; i < b; i++) { const p = 2 * Math.PI * 220 * i / T.SR; re += s[i] * Math.cos(p); im += s[i] * Math.sin(p); tot += s[i] * s[i]; }
      const fund = 2 * (re * re + im * im) / (b - a);
      out[amount] = { level: T.db(T.rms(l, 1, 2.9) / base), thd: Math.sqrt(Math.max(0, tot - fund) / tot) * 100, peak: T.peak(l) };
    }
    return out;
  });
  for (const a of [0, 25, 50, 75, 100]) check(`drive ${a}%: loudness against bypass`, f1(r[a].level) + ' dB, distortion ' + r[a].thd.toFixed(1) + '%', within(r[a].level, -2, 2));
  check('drive at 0% is nearly clean', r[0].thd.toFixed(2) + '%', r[0].thd < 3);
  check('distortion grows with drive', [0, 25, 50, 75, 100].map((a) => r[a].thd.toFixed(1)).join(' < ') + ' %', r[25].thd > r[0].thd && r[50].thd > r[25].thd && r[100].thd > r[50].thd);
}

// 5. filter
{
  const r = await page.evaluate(async () => ({
    muffle4k: await T.gainAt(4000, T.fx({ filter: { on: true, muffle: 100 } })),
    muffle100: await T.gainAt(100, T.fx({ filter: { on: true, muffle: 100 } })),
    thin100: await T.gainAt(100, T.fx({ filter: { on: true, thin: 100 } })),
    thin5k: await T.gainAt(5000, T.fx({ filter: { on: true, thin: 100 } })),
  }));
  check('muffle at max removes 4 kHz', f1(r.muffle4k) + ' dB', r.muffle4k < -30);
  check('muffle keeps 100 Hz', f1(r.muffle100) + ' dB', within(r.muffle100, -1, 1));
  check('thin at max removes 100 Hz', f1(r.thin100) + ' dB', r.thin100 < -30);
  check('thin keeps 5 kHz', f1(r.thin5k) + ' dB', within(r.thin5k, -1, 1));
}

// 6. echo: the repeats land when asked, fall by the feedback, and ping-pong alternates sides
{
  const r = await page.evaluate(async () => {
    const burst = (ctx) => T.buffer(ctx, (t) => (t > 0.1 && t < 0.13 ? 0.2 * Math.sin(2 * Math.PI * 1500 * t) : 0), 3);
    const energy = (d, at) => T.rms(d, at - 0.01, at + 0.05);
    const first = (d) => { let best = 0, bi = 0; for (let i = Math.round(0.25 * T.SR); i < Math.round(0.7 * T.SR); i++) if (Math.abs(d[i]) > best) { best = Math.abs(d[i]); bi = i; } return bi / T.SR; };
    const plain = T.fx({ echo: { on: true, mix: 100, time: 300, fb: 50, tone: 100, sync: false, ping: false } });
    const [l, rr] = await T.run(3, plain, burst);
    const ping = T.fx({ echo: { on: true, mix: 100, time: 300, fb: 50, tone: 100, sync: false, ping: true } });
    const [pl, pr] = await T.run(3, ping, burst);
    const synced = T.fx({ echo: { on: true, mix: 100, fb: 50, tone: 100, sync: true, div: '1/8', ping: false } });
    const [sl] = await T.run(3, synced, burst, { tempo: 100 });
    const dotted = T.fx({ echo: { on: true, mix: 100, fb: 50, tone: 100, sync: true, div: '1/8.', ping: false } });
    const [dl] = await T.run(3, dotted, burst, { tempo: 120 });
    const maxed = T.fx({ echo: { on: true, mix: 100, time: 250, fb: 100, tone: 60, sync: false, ping: false } });
    const [ml] = await T.run(12, maxed, burst);
    const pingLong = await T.run(4, T.fx({ echo: { on: true, mix: 100, time: 300, fb: 95, tone: 100, sync: false, ping: true } }), burst);
    return {
      delay: first(l) - 0.1 - 0.015, dry: energy(l, 0.1), e1: energy(l, 0.4), e2: energy(l, 0.7), e3: energy(l, 1.0),
      p1l: energy(pl, 0.4), p1r: energy(pr, 0.4), p2l: energy(pl, 0.7), p2r: energy(pr, 0.7), p3l: energy(pl, 1.0), p3r: energy(pr, 1.0),
      sync: first(sl) - 0.1 - 0.015, dotted: first(dl) - 0.1 - 0.015,
      lateRatio: energy(ml, 10.1) / energy(ml, 5.1), late: energy(ml, 10.1), mid: energy(ml, 5.1), early: energy(ml, 0.35), peakMax: T.peak(ml), mid: energy(ml, 5.1), pingLate: energy(pingLong[0], 0.1 + 0.3 * 9) + energy(pingLong[1], 0.1 + 0.3 * 10), pingFirst: energy(pingLong[0], 0.4), extra: T.last.loopExtra * T.SR,
    };
  });
  check('echo at 300 ms repeats 300 ms after the sound', (r.delay * 1000).toFixed(0) + ' ms', within(r.delay, 0.29, 0.31));
  check('first repeat at 100% mix is as loud as the sound', f1(20 * Math.log10(r.e1 / r.dry)) + ' dB', within(20 * Math.log10(r.e1 / r.dry), -3, 1));
  check('each repeat falls by the feedback (50% -> about -6.5 dB)', f1(20 * Math.log10(r.e2 / r.e1)) + ' and ' + f1(20 * Math.log10(r.e3 / r.e2)) + ' dB', within(20 * Math.log10(r.e2 / r.e1), -8.5, -5) && within(20 * Math.log10(r.e3 / r.e2), -8.5, -5));
  check('ping-pong: first repeat on the left', f1(20 * Math.log10(r.p1l / r.p1r)) + ' dB left over right', r.p1l > r.p1r * 3);
  check('ping-pong: second repeat on the right', f1(20 * Math.log10(r.p2r / r.p2l)) + ' dB right over left', r.p2r > r.p2l * 3);
  check('ping-pong: third repeat back on the left', f1(20 * Math.log10(r.p3l / r.p3r)) + ' dB left over right', r.p3l > r.p3r * 3);
  check('ping-pong repeats also fall by the feedback', f1(20 * Math.log10(r.p2r / r.p1l)) + ' dB', within(20 * Math.log10(r.p2r / r.p1l), -8.5, -5));
  check('synced to 100 BPM, 1/8 note is 300 ms', (r.sync * 1000).toFixed(0) + ' ms', within(r.sync, 0.29, 0.31));
  check('synced to 120 BPM, dotted 1/8 is 375 ms', (r.dotted * 1000).toFixed(0) + ' ms', within(r.dotted, 0.365, 0.385));
check('the loop lateness of this browser is measured', r.extra.toFixed(0) + ' frames', within(r.extra, 0, 480));
  check('the 20th and 40th repeats are still on time (no drift)', (r.mid > 0.002 && r.late > 0.0005) ? 'both inside their 60 ms windows' : 'missed', r.mid > 0.002 && r.late > 0.0005);
  check('ping-pong: the 9th and 10th repeats are on time too', f1(20 * Math.log10(r.pingLate / r.pingFirst)) + ' dB under the first', r.pingLate > r.pingFirst * 0.3);
  check('feedback at max still dies away (never runs away)', f1(20 * Math.log10(r.lateRatio)) + ' dB over 5 s, peak ' + r.peakMax.toFixed(2), r.lateRatio < 0.7 && r.peakMax < 1);
}

// 7. reverb: the tail lasts as long as the size says
{
  const r = await page.evaluate(async () => {
    const click = (ctx) => T.buffer(ctx, (t) => (t > 0.05 && t < 0.052 ? 0.5 : 0), 0.1);
    const rt = async (size, seconds) => {
      const [l, rr] = await T.run(seconds, T.fx({ reverb: { on: true, mix: 100, size, damp: 30, pre: 0 } }), click);
      // energy decay curve (Schroeder), time from -5 to -35 dB, doubled
      const n = l.length, e = new Float64Array(n + 1);
      for (let i = n - 1; i >= 0; i--) e[i] = e[i + 1] + l[i] * l[i] + rr[i] * rr[i];
      const start = Math.round(0.07 * T.SR), ref = e[start];
      let t5 = -1, t35 = -1;
      for (let i = start; i < n; i++) { const d = 10 * Math.log10(e[i] / ref + 1e-30); if (t5 < 0 && d <= -5) t5 = i; if (d <= -35) { t35 = i; break; } }
      let corr = 0, pl = 0, pr = 0;
      for (let i = start; i < n; i++) { corr += l[i] * rr[i]; pl += l[i] * l[i]; pr += rr[i] * rr[i]; }
      return { rt60: t35 > 0 ? ((t35 - t5) / T.SR) * 2 : NaN, want: self.DubDeck.reverbDecay(size), width: corr / Math.sqrt(pl * pr) };
    };
    const music = T.pink(0.1, 4, 8);
    const [d0] = await T.run(4, T.fx({}), music);
    const [d30] = await T.run(4, T.fx({ reverb: { on: true, mix: 30, size: 55 } }), music);
    const [d100] = await T.run(4, T.fx({ reverb: { on: true, mix: 100, size: 55 } }), music);
    // when the room starts answering a short 3 kHz blip, with and without pre-delay
    const blip = (ctx) => T.buffer(ctx, (t) => (t > 0.05 && t < 0.053 ? 0.3 * Math.sin(2 * Math.PI * 3000 * (t - 0.05)) : 0), 0.1);
    const arrival = async (pre) => {
      const [x] = await T.run(0.8, T.fx({ reverb: { on: true, mix: 100, size: 40, pre } }), blip);
      const [d] = await T.run(0.8, T.fx({}), blip);
      for (let i = Math.round(0.05 * T.SR); i < x.length; i++) if (Math.abs(x[i] - d[i] * 0.45) > 0.004) return i / T.SR;
      return NaN;
    };
    const firstWet = (await arrival(120)) - (await arrival(0));
    return { small: await rt(20, 3), mid: await rt(55, 6), big: await rt(100, 14), l30: T.db(T.rms(d30, 2, 3.9) / T.rms(d0, 2, 3.9)), l100: T.db(T.rms(d100, 2, 3.9) / T.rms(d0, 2, 3.9)), preDelay: firstWet };
  });
  for (const [name, x] of [['small room (20%)', r.small], ['hall (55%)', r.mid], ['max (100%)', r.big]]) {
    check(`reverb ${name} rings for the time shown`, x.rt60.toFixed(2) + ' s measured, ' + x.want.toFixed(2) + ' s shown', within(x.rt60 / x.want, 0.7, 1.25));
  }
  check('reverb tail is wide (left and right differ)', r.mid.width.toFixed(2) + ' correlation', Math.abs(r.mid.width) < 0.3);
  check('reverb at 30% keeps the level close', f1(r.l30) + ' dB', within(r.l30, -1, 3));
  check('reverb at max keeps the level in reach', f1(r.l100) + ' dB', within(r.l100, -2, 7));
  check('pre-delay of 120 ms holds the room back by 120 ms', (r.preDelay * 1000).toFixed(0) + ' ms', within(r.preDelay, 0.11, 0.13));
}

// 8. 3D: wider, speakers around the head, and a source that circles
{
  const r = await page.evaluate(async () => {
    const leftOnly = (ctx) => T.buffer(ctx, (t, c) => (c === 0 ? 0.05 * Math.sin(2 * Math.PI * 700 * t) : 0), 1.2);
    const [wl, wr] = await T.run(1.2, T.fx({ space: { on: true, mode: 'wide', width: 100 } }), leftOnly);
    const [ml, mr] = await T.run(1.2, T.fx({ space: { on: true, mode: 'wide', width: 0 } }), leftOnly);
    const [nl, nr] = await T.run(1.2, T.fx({ space: { on: true, mode: 'wide', width: 50 } }), leftOnly);
    const a = 0.05 / Math.SQRT2;
    let sign = 0; for (let i = Math.round(0.6 * T.SR); i < Math.round(1.1 * T.SR); i++) sign += wl[i] * wr[i];
    const noise = T.pink(0.08, 3, 11);
    const [bl, br] = await T.run(3, T.fx({}), noise);
    const [sl, sr] = await T.run(3, T.fx({ space: { on: true, mode: 'surround', width: 60 } }), noise);
    const both = (x, y, f, t) => Math.sqrt((T.rms(x, f, t) ** 2 + T.rms(y, f, t) ** 2) / 2);
    const [sl2, sr2] = await T.run(1.2, T.fx({ space: { on: true, mode: 'surround', width: 100 } }), leftOnly);
    // orbit: one turn every 1/orbitHz seconds; the louder ear swaps sides
    const speed = 80, hz = self.DubDeck.orbitHz(speed), turn = 1 / hz;
    const mono = (ctx) => T.buffer(ctx, (t, c) => 0.05 * Math.sin(2 * Math.PI * 900 * t), turn * 2 + 0.5);
    const [ol, or] = await T.run(turn * 2 + 0.5, T.fx({ space: { on: true, mode: 'orbit', speed } }), mono);
    const ratio = (t) => T.db(T.rms(ol, t - 0.04, t + 0.04) / T.rms(or, t - 0.04, t + 0.04));
    const [nl2, nr2] = await T.run(turn * 2 + 0.5, T.fx({ space: { on: true, mode: 'orbit', speed } }), noise);
    return {
      wideL: T.rms(wl, 0.6, 1.1) / a, wideR: T.rms(wr, 0.6, 1.1) / a, flipped: sign < 0,
      monoL: T.rms(ml, 0.6, 1.1) / a, monoR: T.rms(mr, 0.6, 1.1) / a, natL: T.rms(nl, 0.6, 1.1) / a, natR: T.rms(nr, 0.6, 1.1) / a,
      surLevel: T.db(both(sl, sr, 1, 2.9) / both(bl, br, 1, 2.9)),
      surLeftEar: T.db(T.rms(sl2, 0.6, 1.1) / T.rms(sr2, 0.6, 1.1)), surFarEar: T.rms(sr2, 0.6, 1.1) > 0,
      right: ratio(turn * 0.25), back: ratio(turn * 0.5), left: ratio(turn * 0.75), again: ratio(turn * 1.25), turn,
      orbitLevel: T.db(both(nl2, nr2, 0.3, turn * 2) / both(bl, br, 1, 2.9)), hasOrbit: T.last.hasOrbit,
    };
  });
  check('wide at 100%: left grows to 1.5, the far side gets -0.5', r.wideL.toFixed(2) + ' and ' + r.wideR.toFixed(2) + (r.flipped ? ' (out of phase)' : ''), within(r.wideL, 1.45, 1.55) && within(r.wideR, 0.45, 0.55) && r.flipped);
  check('wide at 0%: mono, both sides equal', r.monoL.toFixed(2) + ' and ' + r.monoR.toFixed(2), within(r.monoL, 0.48, 0.52) && within(r.monoR, 0.48, 0.52));
  check('wide at 50%: as recorded', r.natL.toFixed(2) + ' and ' + r.natR.toFixed(2), within(r.natL, 0.98, 1.02) && r.natR < 0.02);
  check('surround keeps the loudness', f1(r.surLevel) + ' dB against bypass', within(r.surLevel, -2, 2));
  check('surround: a left sound reaches both ears, left louder', f1(r.surLeftEar) + ' dB', r.surFarEar && within(r.surLeftEar, 3, 30));
  check('8D supported here', String(r.hasOrbit), r.hasOrbit);
  check('8D: a quarter turn in, the sound is on the right', f1(r.right) + ' dB left over right', r.right < -4);
  check('8D: half a turn in, it is behind (centred)', f1(r.back) + ' dB', within(r.back, -3, 3));
  check('8D: three quarters in, it is on the left', f1(r.left) + ' dB', r.left > 4);
  check('8D: the next turn repeats', f1(r.again) + ' dB', r.again < -4);
  check('8D keeps the loudness', f1(r.orbitLevel) + ' dB against bypass', within(r.orbitLevel, -2.5, 2.5));
}

// 9. loudness: boost makes it louder, and nothing leaves above full scale
{
  const r = await page.evaluate(async () => {
    const music = T.pink(0.2, 4, 21);
    const [a] = await T.run(4, T.fx({}), music);
    const [b] = await T.run(4, T.fx({ loud: { boost: 12 } }), music);
    const [c] = await T.run(4, T.fx({ loud: { boost: 18 }, bass: { gain: 24, sub: 18 }, beat: { on: true, amount: 100 }, drive: { on: true, amount: 100 } }), music);
    const [d] = await T.run(4, T.fx({ loud: { boost: 18, limiter: false } }), music);
    const [q] = await T.run(1.5, T.fx({ loud: { boost: 6 } }), T.sine(1000, 0.005, 1.5));
    const [v] = await T.run(1.5, T.fx({}), T.sine(1000, 0.1, 1.5));
    T.last = null;
    const ctx = new OfflineAudioContext(2, T.SR * 1.5, T.SR);
    const e = new self.DubDeck.Engine(ctx, { instant: true }); e.setVolume(50); await e.ready();
    T.sine(1000, 0.1, 1.5)(ctx).connect(e.input); e.output.connect(ctx.destination);
    const half = (await ctx.startRendering()).getChannelData(0);
    const bad = (x) => { for (let i = 0; i < x.length; i++) if (!Number.isFinite(x[i])) return true; return false; };
    return {
      up: T.db(T.rms(b, 2, 3.9) / T.rms(a, 2, 3.9)), peakB: T.peak(b), peakC: T.peak(c), peakD: T.peak(d), levelC: T.db(T.rms(c, 2, 3.9) / T.rms(a, 2, 3.9)),
      bad: bad(c) || bad(d), quiet: T.db(T.rms(q, 0.8, 1.4) / (0.005 / Math.SQRT2)), vol: T.db(T.rms(half, 0.8, 1.4) / T.rms(v, 0.8, 1.4)),
    };
  });
  check('+12 dB boost on loud music makes it louder', f1(r.up) + ' dB', within(r.up, 5, 12));
  check('+6 dB boost on a quiet tone is +6 dB', f1(r.quiet) + ' dB', within(r.quiet, 5.4, 6.6));
  check('boosted output never passes full scale', 'peak ' + r.peakB.toFixed(3), r.peakB <= 1.0);
  check('everything at max never passes full scale', 'peak ' + r.peakC.toFixed(3) + ', ' + f1(r.levelC) + ' dB louder', r.peakC <= 1.0 && !r.bad);
  check('limiter off: the ceiling still holds', 'peak ' + r.peakD.toFixed(3), r.peakD <= 1.0);
  check('volume at 50% is -12 dB', f1(r.vol) + ' dB', within(r.vol, -12.5, -11.5));
}

// 10. tempo: the worklet and the estimate, on drum patterns with known tempo
{
  const r = await page.evaluate(async () => {
    const four = { kick: [0, 4, 8, 12], snare: [4, 12], hat: [2, 6, 10, 14] };
    const dancehall = { kick: [0, 6, 12], snare: [8], hat: [0, 2, 4, 6, 8, 10, 12, 14] };
    const trap = { kick: [0, 10], snare: [8], hat: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] };
    const boom = { kick: [0, 7, 10], snare: [4, 12], hat: [0, 2, 4, 6, 8, 10, 12, 14] };
    const out = {};
    for (const [name, bpm, pattern, swing] of [['four on the floor', 128, four, 0], ['dancehall', 100, dancehall, 0], ['dancehall slower', 92, dancehall, 0], ['trap', 140, trap, 0], ['boom bap, swung', 90, boom, 0.3], ['house', 122, four, 0]]) {
      await T.run(16, T.fx({}), T.drums(bpm, pattern, 16, swing));
      out[name] = { bpm, got: T.last.tempo };
    }
    await T.run(8, T.fx({}), T.sine(440, 0.1, 8));
    out.silence = { got: T.last.tempo };
    return out;
  });
  for (const name in r) {
    if (name === 'silence') { check('a steady tone gives no tempo', String(r[name].got), r[name].got === null); continue; }
    const { bpm, got } = r[name];
    // the echo lands on the grid when the tempo is right, or off by a factor of two
    const ratio = got ? got / bpm : 0, onGrid = [0.5, 1, 2].some((k) => Math.abs(ratio / k - 1) < 0.015);
    check(`tempo of ${name} at ${bpm} BPM`, got ? got.toFixed(1) + ' BPM' : 'none', onGrid, Math.abs(ratio - 1) < 0.015 ? 'exact' : 'a factor of two');
  }
}

// 11. the demo riddim renders and has what the effects need
{
  const r = await page.evaluate(async () => {
    const b = await self.DubDeck.renderDemo(44100), l = b.getChannelData(0), rr = b.getChannelData(1);
    let peak = 0, s = 0, diff = 0;
    for (let i = 0; i < l.length; i++) { peak = Math.max(peak, Math.abs(l[i]), Math.abs(rr[i])); s += l[i] * l[i]; diff += (l[i] - rr[i]) ** 2; }
    return { seconds: b.duration, peak, rms: 20 * Math.log10(Math.sqrt(s / l.length)), stereo: diff / (s + 1e-9) };
  });
  check('demo riddim renders', r.seconds.toFixed(1) + ' s, peak ' + r.peak.toFixed(2) + ', ' + r.rms.toFixed(1) + ' dBFS RMS', within(r.seconds, 25, 35) && within(r.peak, 0.35, 0.99));
  check('demo riddim is stereo', r.stereo.toFixed(3), r.stereo > 0.005);
}

await browser.close(); server.close();
const failed = results.filter((x) => !x.ok);
console.log(`\n${results.length - failed.length} of ${results.length} checks passed`);
process.exit(failed.length ? 1 : 0);
