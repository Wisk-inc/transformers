// DubDeck audio engine: every effect, built from the browser's own audio nodes.
// The only script that runs on the audio thread is worklet.js (Beat Boost and the tempo listener).
(function (root) {
  'use strict';

  const EQ_FREQS = [60, 230, 910, 3600, 14000];
  const DIVISIONS = { '1/16': 0.25, '1/8': 0.5, '1/8.': 0.75, '1/4': 1, '1/2': 2 };

  const DEFAULT_FX = {
    bass: { on: true, gain: 0, freq: 100, sub: 0 },
    beat: { on: false, amount: 50, focus: 160 },
    eq: { on: false, b: [0, 0, 0, 0, 0] },
    reverb: { on: false, mix: 30, size: 55, damp: 50, pre: 20 },
    echo: { on: false, mix: 30, time: 320, fb: 45, tone: 55, sync: true, div: '1/8', ping: true },
    space: { on: false, mode: 'wide', width: 60, speed: 30 },
    drive: { on: false, amount: 25 },
    filter: { on: false, muffle: 0, thin: 0 },
    speed: { on: false, rate: 100, keepPitch: false },
    loud: { on: true, boost: 0, limiter: true },
  };

  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const dbToGain = (db) => Math.pow(10, db / 20);
  const reverbDecay = (size) => 0.35 * Math.pow(30, clamp(size, 0, 100) / 100); // seconds to fall 60 dB
  const echoTone = (tone) => 600 * Math.pow(16000 / 600, clamp(tone, 0, 100) / 100);
  const muffleHz = (v, top) => top * Math.pow(250 / top, clamp(v, 0, 100) / 100);
  const thinHz = (v) => 10 * Math.pow(150, clamp(v, 0, 100) / 100);
  const orbitHz = (speed) => 0.03 * Math.pow(30, clamp(speed, 0, 100) / 100); // turns a second: 0.03 to 0.9

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  const OfflineCtx = root.OfflineAudioContext || root.webkitOfflineAudioContext;
  // The Web Audio API reads the Q of a lowpass or highpass as a resonance in dB, not as the usual Q.
  // 0.7071 (no peak at all) is -3 dB; passing 0.7071 itself would put a 2 dB bump at the cutoff.
  const passQ = (type, q) => (type === 'lowpass' || type === 'highpass' ? 20 * Math.log10(q) : q);

  // A room, as an impulse response: noise that dies away over `decay` seconds and darkens as it goes.
  function renderIR(sampleRate, opts) {
    const decay = clamp(opts.decay, 0.1, 12), damp = clamp(opts.damp, 0, 1);
    const tail = Math.min(decay * 1.2 + 0.15, 14);
    const n = Math.ceil(tail * sampleRate);
    const off = new OfflineCtx(2, n, sampleRate);
    const raw = off.createBuffer(2, n, sampleRate);
    const rnd = mulberry32(opts.seed || 20261209);
    const k = Math.log(1000) / (decay * sampleRate);
    const rise = 0.008 * sampleRate;
    for (let c = 0; c < 2; c++) {
      const d = raw.getChannelData(c);
      for (let i = 0; i < n; i++) d[i] = (rnd() * 2 - 1) * Math.exp(-k * i) * Math.min(1, 0.3 + i / rise);
      for (let e = 0; e < 7; e++) { // first reflections off the walls
        const j = Math.floor((0.011 + rnd() * 0.075 * Math.min(1, decay / 2)) * sampleRate);
        if (j < n) d[j] += (rnd() > 0.5 ? 1 : -1) * (0.9 - e * 0.1);
      }
    }
    const src = off.createBufferSource(); src.buffer = raw;
    const lp = off.createBiquadFilter(); lp.type = 'lowpass'; lp.Q.value = passQ('lowpass', 0.5);
    const top = Math.min(15000 - 9000 * damp, sampleRate * 0.45), bottom = Math.max(700, 6000 - 5200 * damp);
    lp.frequency.setValueAtTime(top, 0);
    lp.frequency.exponentialRampToValueAtTime(bottom, Math.min(decay, tail - 0.01));
    const hp = off.createBiquadFilter(); hp.type = 'highpass'; hp.frequency.value = 180; hp.Q.value = passQ('highpass', 0.5);
    src.connect(lp); lp.connect(hp); hp.connect(off.destination); src.start();
    return off.startRendering();
  }

  // Tempo from the worklet's onset stream: the beat length whose multiples the onsets repeat at.
  function tempoFromOnsets(onsets, rate, lo, hi) {
    lo = lo || 68; hi = hi || 180;
    const n = onsets.length;
    if (n < rate * 5) return null;
    let mean = 0;
    for (let i = 0; i < n; i++) mean += onsets[i];
    mean /= n;
    const x = new Float32Array(n);
    let energy = 0;
    for (let i = 0; i < n; i++) { x[i] = onsets[i] - mean; energy += x[i] * x[i]; }
    let hits = 0;
    for (let i = 0; i < n; i++) if (onsets[i] > 0) hits++;
    if (hits < 8 || energy / n < 1e-4) return null; // silence, or one long note
    const maxLag = Math.min(n - 2, Math.ceil((rate * 60 / lo) * 4) + 2);
    const ac = new Float32Array(maxLag + 2);
    for (let lag = 1; lag <= maxLag; lag++) {
      let s = 0;
      for (let i = lag; i < n; i++) s += x[i] * x[i - lag];
      ac[lag] = s / (energy * (n - lag) / n);
    }
    const at = (lag) => {
      const i = Math.floor(lag);
      if (i < 1 || i + 1 > maxLag) return 0;
      const f = lag - i;
      return Math.max(ac[i] * (1 - f) + ac[i + 1] * f, 0.5 * (ac[i - 1] + ac[i + 1]));
    };
    let best = null;
    for (let bpm = lo; bpm <= hi; bpm += 0.25) {
      const beat = rate * 60 / bpm;
      let s = 0.5 * at(beat / 2) + at(beat) + 0.9 * at(beat * 2) + 0.5 * at(beat * 3) + 0.8 * at(beat * 4);
      s *= 0.65 + 0.35 * Math.exp(-0.5 * Math.pow(Math.log2(bpm / 112) / 0.6, 2));
      if (!best || s > best.score) best = { bpm: bpm, score: s };
    }
    return best && best.score > 0.25 ? best : null;
  }

  // Two things browsers do differently, measured once per sample rate and then corrected for:
  // limiterTrim - the built-in compressor adds gain of its own to quiet sound; this takes it back out
  // loopExtra   - a delay fed back into itself comes round late by a fixed amount (128 frames in Chrome),
  //               which would let every echo repeat drift further behind the beat
  const calibrations = {};
  function calibrate(sampleRate) {
    if (calibrations[sampleRate]) return calibrations[sampleRate];
    calibrations[sampleRate] = (async () => {
      const found = { limiterTrim: 1, loopExtra: 0 };
      try {
        const off = new OfflineCtx(1, Math.round(sampleRate * 0.4), sampleRate);
        const osc = off.createOscillator(); osc.frequency.value = 1000;
        const g = off.createGain(); g.gain.value = 0.01;
        const c = off.createDynamicsCompressor(); setLimiter(c);
        osc.connect(g); g.connect(c); c.connect(off.destination); osc.start();
        const d = (await off.startRendering()).getChannelData(0);
        let sum = 0, m = 0;
        for (let i = Math.floor(d.length * 0.6); i < d.length; i++) { sum += d[i] * d[i]; m++; }
        const gain = Math.sqrt(sum / m) / (0.01 / Math.SQRT2);
        if (gain > 0.2 && gain < 8) found.limiterTrim = 1 / gain;
      } catch (e) { /* keep 1 */ }
      try {
        const n = Math.round(sampleRate * 0.2), off = new OfflineCtx(1, n, sampleRate);
        const click = off.createBuffer(1, n, sampleRate); click.getChannelData(0)[0] = 1;
        const src = off.createBufferSource(); src.buffer = click;
        const d = off.createDelay(1); d.delayTime.value = 0.02;
        const fb = off.createGain(); fb.gain.value = 0.9;
        src.connect(d); d.connect(fb); fb.connect(d); d.connect(off.destination); src.start();
        const y = (await off.startRendering()).getChannelData(0), first = Math.round(0.02 * sampleRate);
        for (let i = first + 8; i < n; i++) {
          if (Math.abs(y[i]) > 0.45) { found.loopExtra = clamp((i - 2 * first) / sampleRate, 0, 0.01); break; }
        }
      } catch (e) { /* keep 0 */ }
      return found;
    })();
    return calibrations[sampleRate];
  }
  function setLimiter(c) {
    c.threshold.value = -4; c.knee.value = 4; c.ratio.value = 20; c.attack.value = 0.002; c.release.value = 0.14;
  }

  // Soft ceiling: untouched up to 0.8 of full scale, then eased into 1.0. The curve covers +-4 so boosts fit.
  const CLIP_RANGE = 4;
  function clipCurve() {
    const n = 16385, curve = new Float32Array(n), t = 0.8;
    for (let i = 0; i < n; i++) {
      const x = ((i / (n - 1)) * 2 - 1) * CLIP_RANGE, a = Math.abs(x);
      curve[i] = a <= t ? x : Math.sign(x) * (t + (1 - t) * Math.tanh((a - t) / (1 - t)));
    }
    return curve;
  }
  function driveCurve() {
    const n = 4097, curve = new Float32Array(n), k = Math.tanh(2.5);
    for (let i = 0; i < n; i++) curve[i] = Math.tanh(((i / (n - 1)) * 2 - 1) * 2.5) / k;
    return curve;
  }
  const drivePre = (amount) => 0.2 * Math.pow(20, clamp(amount, 0, 100) / 100);
  // output trim that keeps the loudness of music about level as the drive goes up (measured, tests/engine.test.mjs)
  const DRIVE_TRIM = [[0.2, 1.97], [0.423, 0.9], [0.894, 0.46], [1.89, 0.25], [4, 0.16]];
  function driveTrim(pre) {
    const t = DRIVE_TRIM;
    if (pre <= t[0][0]) return t[0][1];
    for (let i = 1; i < t.length; i++) {
      if (pre <= t[i][0]) {
        const f = Math.log(pre / t[i - 1][0]) / Math.log(t[i][0] / t[i - 1][0]);
        return t[i - 1][1] * Math.pow(t[i][1] / t[i - 1][1], f);
      }
    }
    return t[t.length - 1][1];
  }
  const SURROUND_GAIN = 0.8, ORBIT_GAIN = 1.45; // level trims for the head-shaped panners (measured)

  class Engine {
    // `worklet` true when ctx.audioWorklet.addModule('worklet.js') has succeeded on this context
    constructor(ctx, opts) {
      opts = opts || {};
      this.ctx = ctx; this.instant = !!opts.instant; this.seed = opts.seed || 20261209;
      this.fx = JSON.parse(JSON.stringify(DEFAULT_FX));
      this.tempo = null; this.onTempo = null; this.tempoVotes = [];
      this.irKey = ''; this.irJob = Promise.resolve(); this.irTimer = 0; this.active = 0;
      const sr = ctx.sampleRate;
      const G = (v) => { const g = ctx.createGain(); g.gain.value = v === undefined ? 1 : v; return g; };
      const BQ = (type, f, q, gain) => {
        const b = ctx.createBiquadFilter();
        b.type = type; b.frequency.value = Math.min(f, sr * 0.46); b.gain.value = gain || 0;
        b.Q.value = passQ(type, q === undefined ? Math.SQRT1_2 : q);
        return b;
      };
      const chain = (...nodes) => { for (let i = 1; i < nodes.length; i++) nodes[i - 1].connect(nodes[i]); return nodes[nodes.length - 1]; };
      const stereo = (g) => { g.channelCount = 2; g.channelCountMode = 'explicit'; g.channelInterpretation = 'speakers'; return g; };
      this.top = Math.min(20000, sr * 0.46);

      // tone: rumble guard, sub, bass shelf, five bands
      this.input = stereo(G());
      this.sub = BQ('peaking', 48, 1.0);
      this.shelf = BQ('lowshelf', 100);
      this.eq = EQ_FREQS.map((f, i) => BQ(i === 0 ? 'lowshelf' : i === EQ_FREQS.length - 1 ? 'highshelf' : 'peaking', f, 1.0));
      const toned = chain(this.input, BQ('highpass', 24), this.sub, this.shelf, ...this.eq, G());

      // beat boost: split at `focus`, lift the hits of the low band, put the two halves back together
      this.beatDry = G(1); this.beatLow = G(0); this.beatHigh = G(0);
      this.xo = [BQ('lowpass', 160), BQ('lowpass', 160), BQ('highpass', 160), BQ('highpass', 160)];
      const beatSum = G();
      chain(toned, this.beatDry, beatSum);
      const lowBand = chain(toned, this.xo[0], this.xo[1]);
      chain(toned, this.xo[2], this.xo[3], this.beatHigh, beatSum);
      this.beatNode = null; this.beatAmount = null;
      if (opts.worklet && root.AudioWorkletNode) {
        try {
          this.beatNode = new AudioWorkletNode(ctx, 'dubdeck-beat', { numberOfInputs: 2, numberOfOutputs: 1, outputChannelCount: [2], channelCount: 2, channelCountMode: 'explicit' });
          this.beatAmount = this.beatNode.parameters.get('amount');
          this.beatNode.port.onmessage = (e) => this.hearTempo(e.data);
          lowBand.connect(this.beatNode, 0, 0); toned.connect(this.beatNode, 0, 1);
          chain(this.beatNode, this.beatLow, beatSum);
        } catch (e) { this.beatNode = null; }
      }
      if (!this.beatNode) chain(lowBand, this.beatLow, beatSum);

      // drive
      this.driveDry = G(1); this.driveWet = G(0); this.drivePre = G(0.2); this.drivePost = G(1);
      const shaper = ctx.createWaveShaper(); shaper.curve = driveCurve(); shaper.oversample = '4x';
      const driven = G();
      chain(beatSum, this.driveDry, driven);
      chain(beatSum, this.drivePre, shaper, this.drivePost, this.driveWet, driven);

      // filter
      this.muffle = BQ('lowpass', this.top); this.thin = BQ('highpass', 10);
      const tone = chain(driven, this.muffle, this.thin, G());

      // echo: one delay for both sides, or two that hand the repeat left and right
      this.echoSend = G(0); this.echoOut = G(0.3);
      chain(tone, BQ('highpass', 170, 0.6), this.echoSend);
      // sPre and pPre hold the sound back by the loop's own lateness, and the delay that takes the
      // feedback is that much shorter, so the first repeat and every later one land on time (see calibrate)
      this.loopExtra = 0;
      this.sIn = G(0); this.sPre = ctx.createDelay(0.05); this.sDelay = ctx.createDelay(2.6); this.sTone = BQ('lowpass', 4000, 0.6); this.sFb = G(0.4);
      chain(this.echoSend, this.sIn, this.sPre, this.sDelay, this.echoOut);
      chain(this.sDelay, this.sTone, this.sFb, this.sDelay);
      this.pIn = G(1); this.pIn.channelCount = 1; this.pIn.channelCountMode = 'explicit';
      this.pPre = ctx.createDelay(0.05); this.pA = ctx.createDelay(2.6); this.pB = ctx.createDelay(2.6);
      this.pAB = G(0.4); this.pBA = G(0.4); this.pTone = BQ('lowpass', 4000, 0.6);
      const panA = ctx.createStereoPanner(); panA.pan.value = -0.85;
      const panB = ctx.createStereoPanner(); panB.pan.value = 0.85;
      chain(this.echoSend, this.pIn, this.pPre, this.pA, panA, this.echoOut);
      chain(this.pA, this.pAB, this.pB, panB, this.echoOut);
      chain(this.pB, this.pBA, this.pTone, this.pA);
      const pre = stereo(G());
      tone.connect(pre); this.echoOut.connect(pre);

      // space: as it is, wider, two speakers placed around the head, or one source circling it
      const spaceSum = G();
      this.spaceOff = G(1); chain(pre, this.spaceOff, spaceSum);
      const split = ctx.createChannelSplitter(2), merge = ctx.createChannelMerger(2);
      this.wLL = G(1); this.wRR = G(1); this.wLR = G(0); this.wRL = G(0); this.wideOut = G(0);
      pre.connect(split);
      split.connect(this.wLL, 0); split.connect(this.wRL, 0); split.connect(this.wRR, 1); split.connect(this.wLR, 1);
      this.wLL.connect(merge, 0, 0); this.wLR.connect(merge, 0, 0); this.wRR.connect(merge, 0, 1); this.wRL.connect(merge, 0, 1);
      chain(merge, this.wideOut, spaceSum);
      const head = () => { const p = ctx.createPanner(); p.panningModel = 'HRTF'; p.distanceModel = 'inverse'; p.refDistance = 1; p.rolloffFactor = 0; return p; };
      this.surL = head(); this.surR = head(); this.surOut = G(0);
      const monoL = G(), monoR = G();
      split.connect(monoL, 0); split.connect(monoR, 1);
      chain(monoL, this.surL, this.surOut); chain(monoR, this.surR, this.surOut); this.surOut.connect(spaceSum);
      this.orbit = head(); this.orbitOut = G(0);
      chain(pre, this.orbit, this.orbitOut, spaceSum);
      this.lfoSin = ctx.createOscillator(); this.lfoCos = ctx.createOscillator();
      this.lfoSin.setPeriodicWave(ctx.createPeriodicWave(new Float32Array([0, 0]), new Float32Array([0, 1])));
      this.lfoCos.setPeriodicWave(ctx.createPeriodicWave(new Float32Array([0, 1]), new Float32Array([0, 0])));
      this.lfoSin.frequency.value = this.lfoCos.frequency.value = 0.15;
      const toX = G(1), toZ = G(-1);
      this.hasOrbit = !!(this.orbit.positionX && this.orbit.positionZ);
      if (this.hasOrbit) {
        this.orbit.positionX.value = 0; this.orbit.positionY.value = 0; this.orbit.positionZ.value = 0;
        chain(this.lfoSin, toX); toX.connect(this.orbit.positionX);
        chain(this.lfoCos, toZ); toZ.connect(this.orbit.positionZ);
        this.lfoSin.start(); this.lfoCos.start();
      }

      // reverb, heard beside the dry sound
      this.dry = G(1); this.revSend = G(0); this.revWet = G(0.4);
      this.revPre = ctx.createDelay(0.3); this.revPre.delayTime.value = 0.02;
      this.conv = [ctx.createConvolver(), ctx.createConvolver()]; this.convGain = [G(1), G(0)];
      const master = G();
      chain(spaceSum, this.dry, master);
      chain(pre, this.revSend, this.revPre);
      for (let i = 0; i < 2; i++) chain(this.revPre, this.conv[i], this.convGain[i], this.revWet);
      this.revWet.connect(master);

      // loudness: boost, a limiter that rides the gain down, then the soft ceiling
      this.boost = G(1); this.limiter = ctx.createDynamicsCompressor(); setLimiter(this.limiter);
      this.limOn = G(1); this.limOff = G(0); this.limTrim = G(1); this.push = G(1);
      const clipIn = G(1 / CLIP_RANGE), clip = ctx.createWaveShaper(); clip.curve = clipCurve(); clip.oversample = '4x';
      // the oversampled ceiling can overshoot a little on its way back down; this plain one cannot
      const stop = ctx.createWaveShaper(); stop.curve = new Float32Array([-1, 1]);
      chain(master, this.boost, this.limiter, this.limTrim, this.limOn, this.push, clipIn);
      chain(this.boost, this.limOff, this.push);
      this.volume = G(1); this.output = G(1);
      chain(clipIn, clip, stop, this.volume, this.output);
      this.analyser = ctx.createAnalyser(); this.analyser.fftSize = 2048; this.analyser.smoothingTimeConstant = 0.78;
      stop.connect(this.analyser);
      this.trimJob = calibrate(sr).then((found) => {
        this.limTrim.gain.value = found.limiterTrim; this.loopExtra = found.loopExtra; this.setEchoTime();
      });
      this.apply(this.fx);
    }

    set(param, value, seconds) {
      if (this.instant) param.value = value;
      else param.setTargetAtTime(value, this.ctx.currentTime, seconds || 0.02);
    }

    // everything the engine waits on before the sound is as asked (the limiter trim, a room being built)
    ready() { return Promise.all([this.trimJob, this.irJob]); }

    apply(fx) {
      this.fx = fx;
      const on = (m) => !!(m && m.on), set = (p, v, s) => this.set(p, v, s);

      set(this.shelf.gain, on(fx.bass) ? fx.bass.gain : 0);
      set(this.shelf.frequency, fx.bass.freq);
      set(this.sub.gain, on(fx.bass) ? fx.bass.sub : 0);
      fx.eq.b.forEach((v, i) => set(this.eq[i].gain, on(fx.eq) ? v : 0));

      const beat = on(fx.beat), amount = fx.beat.amount / 100;
      set(this.beatDry.gain, beat ? 0 : 1); set(this.beatHigh.gain, beat ? 1 : 0);
      // without the worklet there is no hit detector: the low band is lifted evenly instead
      set(this.beatLow.gain, beat ? (this.beatNode ? 1 : 1 + amount * 0.6) : 0);
      if (this.beatAmount) set(this.beatAmount, beat ? amount * 1.6 : 0);
      this.xo.forEach((b) => set(b.frequency, fx.beat.focus));

      const drive = on(fx.drive), pre = drivePre(fx.drive.amount);
      set(this.driveDry.gain, drive ? 0 : 1); set(this.driveWet.gain, drive ? 1 : 0);
      set(this.drivePre.gain, pre); set(this.drivePost.gain, driveTrim(pre));

      set(this.muffle.frequency, on(fx.filter) ? muffleHz(fx.filter.muffle, this.top) : this.top);
      set(this.thin.frequency, on(fx.filter) ? thinHz(fx.filter.thin) : 10);

      const echo = on(fx.echo), fb = (fx.echo.fb / 100) * 0.95;
      set(this.echoSend.gain, echo ? 1 : 0); set(this.echoOut.gain, fx.echo.mix / 100);
      const ring = echo ? fb : Math.min(fb, 0.35); // switched off, the repeats die away quickly
      set(this.sFb.gain, ring); set(this.pAB.gain, ring); set(this.pBA.gain, ring);
      set(this.sIn.gain, fx.echo.ping ? 0 : 1); set(this.pIn.gain, fx.echo.ping ? 1 : 0);
      set(this.sTone.frequency, echoTone(fx.echo.tone)); set(this.pTone.frequency, echoTone(fx.echo.tone));
      this.setEchoTime();

      const mode = on(fx.space) ? fx.space.mode : 'off';
      if (mode === 'orbit' && !this.hasOrbit) this.spaceNote = 'This browser cannot move a sound around the head, so 8D is off.';
      const m = mode === 'orbit' && !this.hasOrbit ? 'off' : mode;
      set(this.spaceOff.gain, m === 'off' ? 1 : 0); set(this.wideOut.gain, m === 'wide' ? 1 : 0);
      set(this.surOut.gain, m === 'surround' ? SURROUND_GAIN : 0); set(this.orbitOut.gain, m === 'orbit' ? ORBIT_GAIN : 0);
      const w = (fx.space.width / 100) * 2; // 0 mono, 1 as recorded, 2 widest
      set(this.wLL.gain, (1 + w) / 2); set(this.wRR.gain, (1 + w) / 2); set(this.wLR.gain, (1 - w) / 2); set(this.wRL.gain, (1 - w) / 2);
      const angle = ((30 + fx.space.width * 0.8) * Math.PI) / 180; // speakers from 30 to 110 degrees off centre
      this.place(this.surL, -Math.sin(angle), -Math.cos(angle)); this.place(this.surR, Math.sin(angle), -Math.cos(angle));
      set(this.lfoSin.frequency, orbitHz(fx.space.speed), 0.2); set(this.lfoCos.frequency, orbitHz(fx.space.speed), 0.2);

      const rev = on(fx.reverb), mix = fx.reverb.mix / 100;
      set(this.revSend.gain, rev ? 1 : 0);
      set(this.revWet.gain, Math.pow(mix, 1.2) * 1.5);
      set(this.dry.gain, rev ? 1 - 0.55 * mix * mix : 1);
      set(this.revPre.delayTime, clamp(fx.reverb.pre, 0, 250) / 1000, 0.05);
      this.shapeRoom(reverbDecay(fx.reverb.size), fx.reverb.damp / 100);

      const boost = on(fx.loud) ? fx.loud.boost : 0;
      set(this.boost.gain, dbToGain(boost));
      set(this.push.gain, dbToGain(Math.max(0, boost - 6) * 0.5)); // up to +6 dB is clean gain; beyond, it also leans on the ceiling
      const lim = fx.loud.limiter !== false;
      set(this.limOn.gain, lim ? 1 : 0); set(this.limOff.gain, lim ? 0 : 1);
    }

    place(panner, x, z) {
      if (panner.positionX) { this.set(panner.positionX, x, 0.05); this.set(panner.positionZ, z, 0.05); }
      else panner.setPosition(x, 0, z);
    }

    echoSeconds() {
      const e = this.fx.echo;
      if (e.sync && this.tempo) return clamp((60 / this.tempo) * (DIVISIONS[e.div] || 0.5), 0.03, 2.5);
      return clamp(e.time / 1000, 0.03, 2.5);
    }
    setEchoTime() {
      const t = this.echoSeconds(), x = Math.min(this.loopExtra, t / 2);
      this.sPre.delayTime.value = x; this.pPre.delayTime.value = x;
      this.set(this.sDelay.delayTime, t - x, 0.09); this.set(this.pA.delayTime, t - x, 0.09); this.set(this.pB.delayTime, t, 0.09);
    }

    setVolume(percent) { const v = clamp(percent, 0, 100) / 100; this.set(this.volume.gain, v * v); }

    shapeRoom(decay, damp) {
      const key = decay.toFixed(2) + '|' + damp.toFixed(2);
      if (key === this.irKey) return;
      this.irKey = key;
      const build = async () => {
        const buffer = await renderIR(this.ctx.sampleRate, { decay: decay, damp: damp, seed: this.seed });
        if (key !== this.irKey) return; // a newer room was asked for meanwhile
        const next = this.conv[this.active].buffer ? 1 - this.active : this.active;
        this.conv[next].buffer = buffer;
        this.set(this.convGain[next].gain, 1, 0.04); this.set(this.convGain[1 - next].gain, 0, 0.04);
        this.active = next;
      };
      if (this.instant) { this.irJob = build(); return; }
      clearTimeout(this.irTimer);
      this.irJob = new Promise((done) => { this.irTimer = setTimeout(() => build().then(done, done), 140); });
    }

    // onsets from the worklet -> tempo, changed only when three listens in a row agree
    hearTempo(data) {
      const found = tempoFromOnsets(data.onsets, data.rate);
      if (!found) return;
      const votes = this.tempoVotes;
      votes.push(found.bpm);
      if (votes.length > 3) votes.shift();
      if (this.tempoLock) return;
      const near = (a, b) => Math.abs(a - b) / b < 0.02;
      if (this.tempo && near(found.bpm, this.tempo)) this.tempo += 0.2 * (found.bpm - this.tempo);
      else if (votes.length === 3 && near(votes[0], votes[2]) && near(votes[1], votes[2])) this.tempo = votes[2];
      else return;
      this.setEchoTime();
      if (this.onTempo) this.onTempo(this.tempo, false);
    }
    // a tempo given by hand holds until it is released with null
    lockTempo(bpm) {
      this.tempoLock = !!bpm;
      if (bpm) { this.tempo = clamp(bpm, 40, 240); this.setEchoTime(); }
      if (this.onTempo) this.onTempo(this.tempo, this.tempoLock);
    }
    forgetTempo() { if (!this.tempoLock) { this.tempo = null; this.tempoVotes = []; if (this.onTempo) this.onTempo(null, false); } }
  }

  // An AudioBuffer played with the few controls the player needs (the demo, and files <audio> cannot open).
  class BufferDeck {
    constructor(ctx, destination) {
      this.ctx = ctx; this.destination = destination; this.buffer = null; this.node = null;
      this.offset = 0; this.startedAt = 0; this.rate = 1; this.paused = true; this.onended = null;
    }
    load(buffer) { this.halt(); this.buffer = buffer; this.offset = 0; }
    get duration() { return this.buffer ? this.buffer.duration : NaN; }
    get currentTime() {
      if (!this.buffer) return 0;
      if (this.paused) return this.offset;
      return Math.min(this.buffer.duration, this.offset + (this.ctx.currentTime - this.startedAt) * this.rate);
    }
    set currentTime(t) {
      const playing = !this.paused;
      this.halt();
      this.offset = clamp(t, 0, this.buffer ? this.buffer.duration : 0);
      if (playing) this.play();
    }
    play() {
      if (!this.buffer || !this.paused) return;
      if (this.offset >= this.buffer.duration - 0.03) this.offset = 0;
      const node = this.ctx.createBufferSource();
      node.buffer = this.buffer; node.playbackRate.value = this.rate; node.connect(this.destination);
      node.onended = () => {
        if (this.node !== node) return;
        this.node = null; this.paused = true; this.offset = 0;
        if (this.onended) this.onended();
      };
      node.start(0, this.offset);
      this.node = node; this.startedAt = this.ctx.currentTime; this.paused = false;
    }
    pause() { if (!this.paused) { this.offset = this.currentTime; this.halt(); } }
    halt() {
      const node = this.node;
      this.node = null; this.paused = true;
      if (node) { node.onended = null; try { node.stop(); } catch (e) { /* already stopped */ } node.disconnect(); }
    }
    setRate(rate) {
      if (!this.paused) { this.offset = this.currentTime; this.startedAt = this.ctx.currentTime; }
      this.rate = rate;
      if (this.node) this.node.playbackRate.value = rate;
    }
  }

  // The demo: a 100 BPM riddim made here from oscillators and noise, so there is something to play at once.
  function renderDemo(sampleRate) {
    const bpm = 100, eighth = 60 / bpm / 2, bar = eighth * 8, bars = 12;
    const ctx = new OfflineCtx(2, Math.ceil((bars * bar + 1.2) * sampleRate), sampleRate);
    const out = ctx.createGain(); out.gain.value = 0.8;
    const glue = ctx.createDynamicsCompressor();
    glue.threshold.value = -22; glue.ratio.value = 5; glue.attack.value = 0.006; glue.release.value = 0.13;
    out.connect(glue); glue.connect(ctx.destination);
    const noise = ctx.createBuffer(1, sampleRate, sampleRate), rnd = mulberry32(7);
    const nd = noise.getChannelData(0);
    for (let i = 0; i < nd.length; i++) nd[i] = rnd() * 2 - 1;
    const env = (t, peak, attack, decay) => {
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(peak, t + attack);
      g.gain.exponentialRampToValueAtTime(0.0001, t + attack + decay);
      return g;
    };
    const pan = (v) => { const p = ctx.createStereoPanner(); p.pan.value = v; p.connect(out); return p; };
    const centre = pan(0), left = pan(-0.7), right = pan(0.7);
    const kick = (t) => {
      const o = ctx.createOscillator(); o.frequency.setValueAtTime(150, t); o.frequency.exponentialRampToValueAtTime(46, t + 0.11);
      const g = env(t, 1.0, 0.002, 0.3); o.connect(g); g.connect(centre); o.start(t); o.stop(t + 0.4);
    };
    const hit = (t, freq, q, peak, decay, to) => {
      const s = ctx.createBufferSource(); s.buffer = noise; s.loop = true;
      const f = ctx.createBiquadFilter(); f.type = 'bandpass'; f.frequency.value = freq; f.Q.value = q;
      const g = env(t, peak, 0.001, decay); s.connect(f); f.connect(g); g.connect(to); s.start(t, rnd() * 0.5); s.stop(t + decay + 0.05);
    };
    const note = (t, freq, type, peak, decay, to, cutoff) => {
      const o = ctx.createOscillator(); o.type = type; o.frequency.value = freq;
      const f = ctx.createBiquadFilter(); f.type = 'lowpass'; f.frequency.value = cutoff;
      const g = env(t, peak, 0.004, decay); o.connect(f); f.connect(g); g.connect(to); o.start(t); o.stop(t + decay + 0.06);
    };
    const roots = [55, 55, 43.65, 49]; // A, A, F, G
    const chords = [[220, 261.63, 329.63], [220, 261.63, 329.63], [174.61, 220, 261.63], [196, 246.94, 293.66]];
    for (let b = 0; b < bars; b++) {
      const t0 = b * bar, c = b % 4, full = b >= 2;
      [0, 3, 6].forEach((e, i) => {
        kick(t0 + e * eighth);
        note(t0 + e * eighth, roots[c] * (i === 2 ? 1.5 : 1), 'triangle', 0.7, 0.5, centre, 320);
      });
      if (full) { hit(t0 + 4 * eighth, 1900, 0.8, 0.5, 0.13, centre); hit(t0 + 7 * eighth, 2400, 1.2, 0.16, 0.06, right); }
      for (let e = 0; e < 8; e++) hit(t0 + e * eighth, 8200, 1.4, e % 2 ? 0.2 : 0.1, 0.035, e % 2 ? right : left);
      if (b >= 1) [2, 6].forEach((e) => chords[c].forEach((f, i) => note(t0 + e * eighth, f, 'square', 0.11, 0.12, i === 1 ? right : left, 1700)));
      if (b >= 4 && c % 2 === 0) { // a short call that leaves room for the echo to answer
        [[0.5, 659.25], [1.5, 587.33], [2.5, 523.25]].forEach(([e, f]) => note(t0 + e * eighth, f, 'sawtooth', 0.16, 0.16, centre, 2600));
      }
    }
    return ctx.startRendering().then((buffer) => { // bring the loudest sample to 0.9 of full scale
      let peak = 0;
      for (let c = 0; c < 2; c++) { const d = buffer.getChannelData(c); for (let i = 0; i < d.length; i++) peak = Math.max(peak, Math.abs(d[i])); }
      const k = peak > 0 ? 0.9 / peak : 1;
      for (let c = 0; c < 2; c++) { const d = buffer.getChannelData(c); for (let i = 0; i < d.length; i++) d[i] *= k; }
      return buffer;
    });
  }

  root.DubDeck = {
    Engine, BufferDeck, renderIR, renderDemo, tempoFromOnsets, calibrate,
    DEFAULT_FX, EQ_FREQS, DIVISIONS, reverbDecay, echoTone, muffleHz, thinHz, orbitHz, dbToGain, clamp,
  };
})(typeof self !== 'undefined' ? self : this);
