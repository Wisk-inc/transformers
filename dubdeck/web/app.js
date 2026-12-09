// DubDeck page: the player, the queue, playlists, presets and the effect strips.
(function () {
  'use strict';
  const D = window.DubDeck;
  const $ = (sel, root) => (root || document).querySelector(sel);
  const clone = (x) => JSON.parse(JSON.stringify(x));
  const esc = (s) => String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
  const uid = () => Math.random().toString(36).slice(2, 10) + Date.now().toString(36).slice(-4);
  const clock = (s) => {
    if (!isFinite(s) || s < 0) return '0:00';
    s = Math.floor(s);
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = String(s % 60).padStart(2, '0');
    return h ? h + ':' + String(m).padStart(2, '0') + ':' + r : m + ':' + r;
  };
  const svg = (d) => '<svg viewBox="0 0 24 24" aria-hidden="true">' + d + '</svg>';
  const ICON = {
    play: svg('<path d="M8 5v14l11-7z"/>'),
    pause: svg('<path d="M6 5h4v14H6zm8 0h4v14h-4z"/>'),
    next: svg('<path d="M6 18l8.5-6L6 6v12zM16 6v12h2V6h-2z"/>'),
    prev: svg('<path d="M6 6h2v12H6zm3.5 6l8.5 6V6z"/>'),
    shuffle: svg('<path d="M10.59 9.17 5.41 4 4 5.41l5.17 5.17 1.42-1.41zM14.5 4l2.04 2.04L4 18.59 5.41 20 17.96 7.46 20 9.5V4h-5.5zm.33 9.41-1.41 1.41 3.13 3.13L14.5 20H20v-5.5l-2.04 2.04-3.13-3.13z"/>'),
    repeat: svg('<path d="M7 7h10v3l4-4-4-4v3H5v6h2V7zm10 10H7v-3l-4 4 4 4v-3h12v-6h-2v4z"/>'),
    repeatOne: svg('<path d="M7 7h10v3l4-4-4-4v3H5v6h2V7zm10 10H7v-3l-4 4 4 4v-3h12v-6h-2v4zm-4-2V9h-1l-2 1v1h1.5v4H13z"/>'),
    busy: svg('<path d="M12 4a8 8 0 1 0 8 8h-2.2A5.8 5.8 0 1 1 12 6.2V4z"/>'),
    plus: svg('<path d="M11 5h2v6h6v2h-6v6h-2v-6H5v-2h6z"/>'),
    close: svg('<path d="M6.4 5 5 6.4 10.6 12 5 17.6 6.4 19l5.6-5.6 5.6 5.6 1.4-1.4L13.4 12 19 6.4 17.6 5 12 10.6z"/>'),
    more: svg('<circle cx="12" cy="5" r="2"/><circle cx="12" cy="12" r="2"/><circle cx="12" cy="19" r="2"/>'),
    note: svg('<path d="M12 3v10.55A4 4 0 1 0 14 17V7h5V3h-7z"/>'),
  };

  // ---------------------------------------------------------------- what is kept between visits --
  const KEY = 'dubdeck:v1';
  const fresh = () => ({ fx: clone(D.DEFAULT_FX), volume: 80, autoplay: true, shuffle: false, repeat: 'off', queue: [], current: -1, position: 0,
    lists: [], presets: [], preset: 'Clean', tab: 'fx', seen: false });
  function load() {
    const state = fresh();
    try {
      const kept = JSON.parse(localStorage.getItem(KEY) || 'null');
      if (kept && typeof kept === 'object') {
        for (const k of ['volume', 'autoplay', 'shuffle', 'repeat', 'preset', 'tab', 'seen', 'position']) if (k in kept) state[k] = kept[k];
        for (const m in state.fx) if (kept.fx && kept.fx[m]) Object.assign(state.fx[m], kept.fx[m]); // new settings keep their defaults
        if (Array.isArray(kept.lists)) state.lists = kept.lists;
        if (Array.isArray(kept.presets)) state.presets = kept.presets;
        if (Array.isArray(kept.queue)) {
          const playing = kept.queue[kept.current];
          state.queue = kept.queue.filter((t) => t && t.kind !== 'file'); // a file is gone once the page closes
          state.current = playing ? state.queue.indexOf(playing) : -1;
        }
      }
    } catch (e) { /* nothing kept, or storage is off */ }
    return state;
  }
  const state = load();
  let saveTimer = 0;
  function save() {
    clearTimeout(saveTimer);
    saveTimer = setTimeout(() => {
      try {
        const queue = state.queue.map((t) => (t.kind === 'file' ? { kind: 'file' } : { key: t.key, kind: t.kind, id: t.id, title: t.title, artist: t.artist, duration: t.duration, thumb: t.thumb }));
        localStorage.setItem(KEY, JSON.stringify(Object.assign({}, state, { queue: queue })));
      } catch (e) { /* storage is off or full: the page works without it */ }
    }, 400);
  }

  // ----------------------------------------------------------------------------- the effects --
  const pct = (v) => Math.round(v) + '%';
  const dB = (v) => (v > 0 ? '+' : '') + (+v).toFixed(1) + ' dB';
  const hz = (v) => (v >= 1000 ? (v / 1000).toFixed(v >= 10000 ? 0 : 1) + ' kHz' : Math.round(v) + ' Hz');
  const ms = (v) => Math.round(v) + ' ms';
  const P = (label, k, extra) => Object.assign({ k: k, label: label, min: 0, max: 100, step: 1, show: pct }, extra || {});
  const MODULES = [
    { id: 'bass', name: 'Bass', sum: (f) => dB(f.gain), max: { gain: 24, sub: 18 }, controls: [
      P('Boost', 'gain', { max: 24, step: 0.5, show: dB }), P('Sub', 'sub', { max: 18, step: 0.5, show: dB }),
      P('Reach', 'freq', { min: 50, max: 250, step: 5, show: hz })] },
    { id: 'beat', name: 'Beat Boost', sum: (f) => pct(f.amount), max: { amount: 100 }, controls: [
      P('Punch', 'amount'), P('Up to', 'focus', { min: 80, max: 300, step: 5, show: hz })],
      note: () => (engine && !engine.beatNode ? 'This browser cannot run the hit detector here, so the low band is lifted evenly instead.' : '') },
    { id: 'echo', name: 'Echo', sum: () => ms((engine ? engine.echoSeconds() : state.fx.echo.time / 1000) * 1000), max: { mix: 100, fb: 100 }, controls: [
      P('Level', 'mix'), P('Repeats', 'fb'), P('Tone', 'tone', { show: (v) => hz(D.echoTone(v)) }),
      { k: 'sync', type: 'check', label: 'Lock to the beat' },
      { k: 'div', type: 'choice', label: 'Note', when: (f) => f.sync, options: [['1/16', '1/16'], ['1/8', '1/8'], ['1/8.', '1/8 dotted'], ['1/4', '1/4'], ['1/2', '1/2']] },
      { type: 'tempo', when: (f) => f.sync },
      P('Time', 'time', { min: 40, max: 1500, step: 5, show: ms, label2: (f) => (f.sync ? 'Time until the beat is found' : 'Time') }),
      { k: 'ping', type: 'check', label: 'Bounce left and right' }] },
    { id: 'reverb', name: 'Reverb', sum: (f) => D.reverbDecay(f.size).toFixed(1) + ' s', max: { mix: 100, size: 100 }, controls: [
      P('Level', 'mix'), P('Size', 'size', { show: (v) => D.reverbDecay(v).toFixed(1) + ' s' }), P('Damping', 'damp'),
      P('Pre-delay', 'pre', { max: 200, show: ms })] },
    { id: 'space', name: '3D Space', sum: (f) => ({ wide: 'Wide', surround: 'Surround', orbit: '8D' })[f.mode], max: { width: 100 }, controls: [
      { k: 'mode', type: 'choice', label: 'Mode', options: [['wide', 'Wide'], ['surround', 'Surround'], ['orbit', '8D']] },
      P('Width', 'width', { when: (f) => f.mode !== 'orbit' }),
      P('Speed', 'speed', { when: (f) => f.mode === 'orbit', show: (v) => (1 / D.orbitHz(v)).toFixed(1) + ' s a turn' })],
      note: (f) => (f.mode === 'wide' ? '' : 'Made for headphones.') },
    { id: 'loud', name: 'Loudness', sum: (f) => dB(f.boost), max: { boost: 18 }, controls: [
      P('Boost', 'boost', { max: 18, step: 0.5, show: dB }), { k: 'limiter', type: 'check', label: 'Limiter (keeps it clean)' }] },
    { id: 'speed', name: 'Speed', sum: (f) => pct(f.rate), controls: [
      P('Speed', 'rate', { min: 50, max: 150 }), { k: 'keepPitch', type: 'check', label: 'Keep the pitch' }],
      note: () => (player.mode === 'buffer' ? 'This track always changes pitch with speed.' : '') },
    { id: 'drive', name: 'Drive', sum: (f) => pct(f.amount), max: { amount: 100 }, controls: [P('Amount', 'amount')] },
    { id: 'filter', name: 'Filter', sum: (f) => (f.muffle ? 'under ' + hz(D.muffleHz(f.muffle, 20000)) : f.thin ? 'over ' + hz(D.thinHz(f.thin)) : 'open'), controls: [
      P('Muffle', 'muffle', { show: (v) => (v ? 'under ' + hz(D.muffleHz(v, 20000)) : 'off') }), P('Thin', 'thin', { show: (v) => (v ? 'over ' + hz(D.thinHz(v)) : 'off') })] },
    { id: 'eq', name: 'Equalizer', sum: (f) => (f.b.some((v) => v) ? 'shaped' : 'flat'), controls:
      D.EQ_FREQS.map((freq, i) => P(hz(freq), 'b.' + i, { min: -12, max: 12, step: 0.5, show: dB })) },
  ];
  const moduleOf = (id) => MODULES.find((m) => m.id === id);
  const getValue = (f, k) => (k.indexOf('.') > 0 ? f[k.split('.')[0]][+k.split('.')[1]] : f[k]);
  const setValue = (f, k, v) => { if (k.indexOf('.') > 0) f[k.split('.')[0]][+k.split('.')[1]] = v; else f[k] = v; };

  const baseFx = () => { const fx = clone(D.DEFAULT_FX); for (const m in fx) fx[m].on = m === 'bass' || m === 'loud'; return fx; };
  const PRESETS = [
    { name: 'Clean', fx: {} },
    { name: 'Bass Boost', fx: { bass: { gain: 9, sub: 4 }, beat: { on: true, amount: 45 }, loud: { boost: 2 } } },
    { name: 'Mega Bass', fx: { bass: { gain: 17, sub: 9, freq: 110 }, beat: { on: true, amount: 75 }, drive: { on: true, amount: 18 }, loud: { boost: 5 } } },
    { name: 'Sound System', fx: { bass: { gain: 11, sub: 5, freq: 140 }, beat: { on: true, amount: 60 }, reverb: { on: true, mix: 30, size: 60, damp: 60, pre: 25 },
      echo: { on: true, mix: 22, fb: 42, tone: 45, sync: true, div: '1/8', ping: false }, drive: { on: true, amount: 12 }, loud: { boost: 6 } } },
    { name: 'Dub Echo', fx: { bass: { gain: 6, sub: 3 }, echo: { on: true, mix: 42, fb: 66, tone: 40, sync: true, div: '1/8.', ping: true }, reverb: { on: true, mix: 16, size: 50 } } },
    { name: 'Slowed + Reverb', fx: { speed: { on: true, rate: 85, keepPitch: false }, reverb: { on: true, mix: 44, size: 76, damp: 55, pre: 30 }, bass: { gain: 5 }, filter: { on: true, muffle: 14, thin: 0 } } },
    { name: 'Sped Up', fx: { speed: { on: true, rate: 125, keepPitch: false }, eq: { on: true, b: [0, 0, 0, 2, 3] } } },
    { name: '8D', fx: { space: { on: true, mode: 'orbit', speed: 28 }, reverb: { on: true, mix: 20, size: 48 } } },
    { name: 'Concert Hall', fx: { reverb: { on: true, mix: 46, size: 80, damp: 40, pre: 40 }, space: { on: true, mode: 'wide', width: 70 }, bass: { gain: 3 } } },
    { name: 'Next Room', fx: { filter: { on: true, muffle: 72, thin: 0 }, reverb: { on: true, mix: 34, size: 52, damp: 80 }, bass: { gain: 6, freq: 160 } } },
  ];

  // ------------------------------------------------------------------------------ the sound --
  let ctx = null, engine = null, deck = null, audio = null, demoJob = null;
  // the demo takes a second or two to make on a phone, so it is made as soon as it is in the queue, not on the tap
  const demo = () => demoJob || (demoJob = D.renderDemo(ctx.sampleRate).catch((e) => { demoJob = null; throw e; }));
  const player = { index: -1, mode: null, loading: false, playing: false, failed: 0, upcoming: -1, history: [], round: [], token: 0, fetched: '' };
  const helper = { known: false, youtube: false, hosted: false, note: '', ytdlp: '', runtime: '' };
  let FMT = 'opus';

  const ready = (function setupAudio() {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return Promise.resolve(false);
    try { ctx = new AC({ latencyHint: 'playback' }); } catch (e) { ctx = new AC(); }
    audio = new Audio();
    audio.preload = 'auto';
    FMT = audio.canPlayType('audio/webm; codecs="opus"') ? 'opus' : 'm4a';
    const worklet = ctx.audioWorklet ? ctx.audioWorklet.addModule('worklet.js').then(() => true, () => false) : Promise.resolve(false);
    return worklet.then((ok) => {
      engine = new D.Engine(ctx, { worklet: ok });
      ctx.createMediaElementSource(audio).connect(engine.input);
      deck = new D.BufferDeck(ctx, engine.input);
      deck.onended = onEnded;
      engine.output.connect(ctx.destination);
      engine.apply(state.fx);
      engine.setVolume(state.volume);
      engine.onTempo = showTempo;
      bindAudio();
      renderStrip('beat');
      if (state.queue.some((t) => t.kind === 'demo')) demo().catch(() => {});
      return true;
    });
  })();

  const current = () => state.queue[player.index] || null;
  const position = () => (player.mode === 'buffer' ? deck.currentTime : audio ? audio.currentTime || 0 : 0);
  const length = () => {
    if (player.mode === 'buffer') return deck.duration || 0;
    if (audio && isFinite(audio.duration) && audio.duration > 0) return audio.duration;
    const t = current() || state.queue[state.current];
    return (t && t.duration) || 0;
  };
  function applyRate() {
    if (!engine) return;
    const s = state.fx.speed, rate = s.on ? D.clamp(s.rate, 50, 150) / 100 : 1;
    audio.playbackRate = rate;
    audio.defaultPlaybackRate = rate; // a new track keeps the speed
    const keep = !!(s.on && s.keepPitch);
    audio.preservesPitch = keep; audio.mozPreservesPitch = keep; audio.webkitPreservesPitch = keep;
    deck.setRate(rate);
  }

  function stopSound() {
    if (!engine) return;
    try { audio.pause(); } catch (e) { /* not started */ }
    deck.halt();
    player.playing = false;
  }

  async function playAt(i, startAt) {
    if (i < 0 || i >= state.queue.length) return;
    if (!(await ready)) { toast('This browser has no Web Audio, so nothing can play here.'); return; }
    const token = ++player.token, track = state.queue[i];
    stopSound();
    player.index = i; state.current = i; player.loading = true; player.upcoming = -1; player.fetched = '';
    if (player.round.indexOf(track.key) < 0) player.round.push(track.key);
    engine.lockTempo(null); engine.forgetTempo();
    ctx.resume();
    showNow(); renderQueue(); renderStrip('speed'); save();
    try {
      if (track.kind === 'demo' || track.buffer) {
        const buffer = track.kind === 'demo' ? await demo() : track.buffer;
        if (token !== player.token) return;
        startBuffer(buffer, startAt);
      } else {
        player.mode = 'media';
        audio.src = track.kind === 'yt' ? 'api/stream?id=' + encodeURIComponent(track.id) + '&fmt=' + FMT : track.url;
        applyRate();
        if (startAt > 1) audio.addEventListener('loadedmetadata', () => { if (token === player.token) audio.currentTime = startAt; }, { once: true });
        watchLoading(token);
        await audio.play();
      }
    } catch (e) {
      if (token !== player.token || (e && e.name === 'AbortError')) return;
      if (e && e.name === 'NotAllowedError') { player.loading = false; showKeys(); toast('Tap play to start the sound.'); return; }
      mediaFailed(token);
    }
  }
  function startBuffer(buffer, startAt) {
    player.mode = 'buffer';
    deck.load(buffer); applyRate();
    if (startAt > 1) deck.offset = Math.min(startAt, buffer.duration - 1);
    deck.play();
    player.loading = false; player.playing = true; player.failed = 0;
    showNow(); renderStrip('speed'); planNext();
  }
  function toggle() {
    if (!engine) return;
    if (player.index < 0) {
      if (state.queue.length) playAt(state.current >= 0 ? state.current : 0, state.current >= 0 ? state.position : 0);
      return;
    }
    ctx.resume();
    if (player.mode === 'buffer') { if (deck.paused) deck.play(); else deck.pause(); player.playing = !deck.paused; showKeys(); }
    else if (audio.paused) audio.play().catch(() => {});
    else audio.pause();
  }
  function seekTo(seconds) {
    const t = D.clamp(seconds, 0, Math.max(0, length() - 0.25));
    if (player.mode === 'buffer') deck.currentTime = t;
    else if (audio && audio.src) { try { audio.currentTime = t; } catch (e) { /* not loaded yet */ } }
    showTime();
  }

  // which track comes after this one; -1 when the queue is over
  function pickNext(manual) {
    const n = state.queue.length;
    if (!n) return -1;
    if (state.shuffle && n > 1) {
      let left = state.queue.map((t, i) => i).filter((i) => player.round.indexOf(state.queue[i].key) < 0);
      if (!left.length) {
        if (state.repeat !== 'all' && !manual) return -1;
        player.round = current() ? [current().key] : [];
        left = state.queue.map((t, i) => i).filter((i) => i !== player.index);
      }
      return left[Math.floor(Math.random() * left.length)];
    }
    const i = player.index + 1;
    return i < n ? i : state.repeat === 'all' || manual ? 0 : -1;
  }
  function planNext() { // decide early, so the next YouTube track can be fetched before this one ends
    player.upcoming = pickNext(false);
    const up = state.queue[player.upcoming];
    if (up && up.kind === 'yt' && helper.youtube && player.fetched !== up.id) {
      const token = player.token;
      setTimeout(() => {
        if (token !== player.token || player.fetched === up.id) return;
        player.fetched = up.id;
        fetch('api/prefetch?id=' + encodeURIComponent(up.id) + '&fmt=' + FMT).catch(() => {});
      }, 6000);
    }
  }
  function next(manual) {
    let i = !manual && player.upcoming >= 0 && player.upcoming < state.queue.length ? player.upcoming : pickNext(manual);
    if (i < 0) { stopSound(); player.loading = false; showKeys(); return; }
    if (player.index >= 0) { player.history.push(state.queue[player.index].key); if (player.history.length > 200) player.history.shift(); }
    playAt(i);
  }
  function previous() {
    if (position() > 3 || !state.queue.length) { seekTo(0); return; }
    while (player.history.length) {
      const key = player.history.pop(), i = state.queue.findIndex((t) => t.key === key);
      if (i >= 0) { playAt(i); return; }
    }
    playAt(player.index > 0 ? player.index - 1 : 0);
  }
  function onEnded() {
    if (state.repeat === 'one') { playAt(player.index); return; }
    if (!state.autoplay) { player.playing = false; showKeys(); return; }
    next(false);
  }

  function mediaFailed(token, known) {
    const track = current();
    if (!track || token !== player.token || player.failedToken === token) return; // the error can arrive twice for one track
    player.failedToken = token;
    const fail = (message) => {
      if (token !== player.token) return;
      player.loading = false; player.playing = false; player.failed++;
      track.bad = true;
      toast(message);
      showKeys(); renderQueue();
      if (state.autoplay && player.failed < 3 && state.queue.length > 1) setTimeout(() => { if (token === player.token) next(false); }, 1500);
    };
    if (track.kind === 'file' && track.file && !track.triedDecode) { // <audio> could not open it: decode it whole instead
      track.triedDecode = true;
      player.failedToken = 0;
      track.file.arrayBuffer().then((bytes) => ctx.decodeAudioData(bytes)).then((buffer) => {
        track.buffer = buffer;
        if (token === player.token) startBuffer(buffer);
      }, () => fail('“' + track.title + '” is not audio this browser can play.'));
      return;
    }
    if (track.kind === 'yt' && known) { fail(known); return; }
    if (track.kind === 'yt') {
      fetch('api/status?id=' + encodeURIComponent(track.id) + '&fmt=' + FMT).then((r) => r.json()).then(
        (s) => fail(s && s.error ? s.error : 'Could not play “' + track.title + '”.'),
        () => fail('DubDeck on this device stopped answering. Start it again.'));
      return;
    }
    fail('Could not play “' + track.title + '”.');
  }

  // While a YouTube track is on its way, or has stalled: how much of it has arrived, and whether the helper
  // gave up on it. A broken download is reported here at once instead of leaving the player waiting.
  function watchLoading(token) {
    const track = current(), lamp = $('#lamp-load');
    if (!track || track.kind !== 'yt' || player.watching === token) return;
    player.watching = token;
    const stop = () => { if (player.watching === token) player.watching = 0; lamp.hidden = true; };
    const tick = () => {
      if (token !== player.token || !player.loading) { stop(); return; }
      fetch('api/status?id=' + encodeURIComponent(track.id) + '&fmt=' + FMT).then((r) => r.json()).then((s) => {
        if (token !== player.token || !player.loading) { stop(); return; }
        if (s.state === 'error') { stop(); try { audio.pause(); } catch (e) { /* nothing to pause */ } mediaFailed(token, s.error); return; }
        lamp.hidden = false;
        lamp.textContent = s.total ? 'Fetching ' + Math.round((100 * (s.got || 0)) / s.total) + '%' : 'Finding the audio';
        setTimeout(tick, 600);
      }, stop);
    };
    lamp.hidden = false; lamp.textContent = 'Finding the audio';
    setTimeout(tick, 500);
  }

  function bindAudio() {
    audio.addEventListener('playing', () => { player.loading = false; player.playing = true; player.failed = 0; $('#lamp-load').hidden = true; showKeys(); planNext(); });
    audio.addEventListener('pause', () => { if (player.mode === 'media') { player.playing = false; showKeys(); } });
    audio.addEventListener('waiting', () => { if (player.mode === 'media' && !audio.paused) { player.loading = true; showKeys(); watchLoading(player.token); } });
    audio.addEventListener('ended', () => { if (player.mode === 'media') onEnded(); });
    audio.addEventListener('error', () => { if (player.mode === 'media' && audio.src) mediaFailed(player.token); });
    audio.addEventListener('durationchange', () => {
      const t = current();
      if (t && player.mode === 'media' && isFinite(audio.duration) && !t.duration) { t.duration = audio.duration; save(); }
      showTime();
    });
    audio.addEventListener('timeupdate', showTime);
    setInterval(() => { if (player.mode === 'buffer' && player.playing) showTime(); }, 250);
    setInterval(() => { if (player.playing) { state.position = position(); save(); } }, 5000);
    if ('mediaSession' in navigator) {
      const on = (name, fn) => { try { navigator.mediaSession.setActionHandler(name, fn); } catch (e) { /* not offered here */ } };
      on('play', toggle); on('pause', toggle); on('nexttrack', () => next(true)); on('previoustrack', previous);
      on('seekto', (d) => { if (d && isFinite(d.seekTime)) seekTo(d.seekTime); });
    }
  }

  // -------------------------------------------------------------------------------- the queue --
  function addTracks(tracks, opts) {
    opts = opts || {};
    const at = opts.next && player.index >= 0 ? player.index + 1 : state.queue.length;
    const made = tracks.map((t) => Object.assign({}, t, { key: uid(), bad: false }));
    state.queue.splice(at, 0, ...made);
    player.upcoming = -1;
    renderQueue(); save();
    if (made.some((t) => t.kind === 'demo') && engine) demo().catch(() => {});
    if (opts.play || (opts.playIfIdle && !player.playing && !player.loading)) playAt(at);
    else if (player.playing) planNext();
    return made;
  }
  function removeAt(i) {
    const was = i === player.index, playing = player.playing || player.loading;
    state.queue.splice(i, 1);
    player.upcoming = -1;
    if (i < player.index) player.index--;
    if (was) {
      stopSound(); player.token++; player.loading = false; player.index = -1;
      if (playing && state.queue.length) playAt(Math.min(i, state.queue.length - 1));
    }
    state.current = player.index;
    renderQueue(); showNow(); save();
    if (player.playing) planNext();
  }
  function replaceQueue(tracks, startAt, shuffled) {
    stopSound(); player.token++;
    state.queue = tracks.map((t) => Object.assign({}, t, { key: uid(), bad: false }));
    player.index = -1; player.history = []; player.round = []; player.upcoming = -1;
    if (shuffled !== undefined) { state.shuffle = shuffled; showKeys(); }
    renderQueue(); save();
    if (state.queue.length) playAt(state.shuffle && startAt === undefined ? Math.floor(Math.random() * state.queue.length) : startAt || 0);
  }
  const demoTrack = () => ({ kind: 'demo', title: 'Demo riddim', artist: 'Made in the browser, 100 BPM', duration: 30 });
  const keepable = (t) => ({ kind: t.kind, id: t.id, title: t.title, artist: t.artist, duration: t.duration, thumb: t.thumb });

  // ------------------------------------------------------------------------- talking to the helper --
  async function api(path) {
    let reply;
    try { reply = await fetch(path); } catch (e) { throw new Error('DubDeck on this device is not answering. Is it still running?'); }
    let data = null;
    try { data = await reply.json(); } catch (e) { /* not JSON */ }
    if (!reply.ok) throw new Error((data && data.error) || 'That did not work (' + reply.status + ').');
    return data;
  }
  function findHelper() {
    return fetch('api/ping').then((r) => (r.ok ? r.json() : Promise.reject())).then((p) => {
      if (!p || p.app !== 'dubdeck') throw new Error('not ours');
      Object.assign(helper, { known: true, youtube: !!p.youtube, hosted: false, note: p.note || '', ytdlp: p.ytdlp || '', runtime: p.runtime || '' });
    }).catch(() => { Object.assign(helper, { known: true, youtube: false, hosted: true }); }).then(() => { showStatus(); renderLists(); });
  }
  function showStatus() {
    const pill = $('#status');
    pill.className = 'status ' + (helper.youtube && !helper.note ? 'ok' : 'warn');
    $('span', pill).textContent = helper.youtube ? 'YouTube ready' : helper.hosted ? 'Files only' : 'YouTube off';
    $('#hosted-hint').hidden = !helper.hosted;
  }
  function explainStatus() {
    if (helper.hosted) { explainHelper(); return; }
    const lines = helper.youtube
      ? '<p>YouTube links play through yt-dlp ' + esc(helper.ytdlp) + (helper.runtime ? ' with ' + esc(helper.runtime) : '') + ' on this device.</p>'
      : '';
    sheet('<h3>' + (helper.youtube ? 'YouTube is ready' : 'YouTube is off') + '</h3>' + lines + (helper.note ? '<p>' + esc(helper.note) + '</p>' : '') +
      '<p>If a video stops working one day, update yt-dlp and start DubDeck again:</p>' + command('pip install -U yt-dlp') +
      '<div class="acts"><button class="btn" data-close type="button">Close</button></div>');
  }
  const command = (text) => '<div class="cmd"><code>' + esc(text) + '</code><button class="btn quiet small" type="button" data-copy="' + esc(text) + '">Copy</button></div>';
  function explainHelper() {
    sheet('<h3>YouTube links need DubDeck running on your own device</h3>' +
      '<p>A page hosted on the web is not allowed to reach YouTube’s audio. The same player runs on your phone or computer from one file, dubdeck.py, and there it plays any YouTube link through these effects.</p>' +
      '<ol><li>On Android, open Termux and install what it needs (on a computer, install Python and Node.js instead):' + command('pkg install python nodejs') + command('pip install -U yt-dlp') + '</li>' +
      '<li>Start it from the folder dubdeck.py is in:' + command('python dubdeck.py') + '</li>' +
      '<li>It opens the player at this address. Paste links there:' + command('http://127.0.0.1:8777') + '</li></ol>' +
      '<p>Here, audio files from your device and the demo riddim play through every effect.</p>' +
      '<div class="acts"><button class="btn quiet" data-close type="button">Close</button><button class="btn" data-close data-run="files" type="button">Add audio files</button></div>');
  }

  async function submitAdd(text) {
    const q = (text || '').trim();
    if (!q) return;
    if (!helper.youtube) { if (helper.hosted) explainHelper(); else explainStatus(); return; }
    const go = $('#add-go');
    go.disabled = true; go.textContent = 'Finding';
    try {
      const found = await api('api/resolve?q=' + encodeURIComponent(q));
      const items = (found.items || []).map((t) => Object.assign({ kind: 'yt' }, t));
      if (found.kind === 'video') {
        $('#add-input').value = '';
        addTracks(items, { playIfIdle: true });
        toast('Added “' + items[0].title + '”', found.playlist ? { label: 'Load its playlist', run: () => submitAdd(found.playlist) } : null);
      } else showFound(found.kind, found.title, items);
    } catch (e) { toast(e.message); }
    go.disabled = false; go.textContent = 'Add';
  }

  let foundItems = [];
  function showFound(kind, title, items) {
    foundItems = items;
    const box = $('#found');
    if (!items.length) { box.hidden = true; toast(kind === 'search' ? 'Nothing found for “' + title + '”.' : 'Nothing to play there.'); return; }
    const total = items.reduce((s, t) => s + (t.duration || 0), 0);
    const head = kind === 'search' ? 'Results for “' + esc(title) + '”' : esc(title);
    const sub = kind === 'search' ? 'Tap one to play it' : items.length + ' tracks' + (total ? ' · ' + clock(total) : '');
    box.innerHTML = '<header><div style="min-width:0"><h3>' + head + '</h3><p class="hint">' + sub + '</p></div>' +
      '<button class="icon" type="button" data-act="shut" aria-label="Close">' + ICON.close + '</button></header>' +
      (kind === 'search' ? '' : '<div class="acts"><button class="btn small" type="button" data-act="all-play">Play all</button>' +
        '<button class="btn quiet small" type="button" data-act="all-queue">Add to queue</button>' +
        '<button class="btn quiet small" type="button" data-act="all-save" data-name="' + esc(title) + '">Save as playlist</button></div>') +
      '<div class="rows">' + items.slice(0, 200).map((t, i) => rowHtml(t, i, false, ICON.plus, 'Add to queue')).join('') + '</div>';
    box.hidden = false;
    $('#add-input').value = '';
  }

  // -------------------------------------------------------------------------------- drawing --
  function picture(t, cls) {
    if (t && t.thumb) return '<img class="' + cls + '" src="' + esc(t.thumb) + '" alt="" loading="lazy" decoding="async" referrerpolicy="no-referrer">';
    return '<span class="' + cls + '">' + ICON.note + '</span>';
  }
  function rowHtml(t, i, playing, icon, iconLabel) {
    const sub = [t.artist, t.duration ? clock(t.duration) : '', t.bad ? 'could not play' : ''].filter(Boolean).join(' · ');
    return '<div class="row' + (playing ? ' playing' : '') + '" data-i="' + i + '">' + picture(t, 'pic') +
      '<button class="what" type="button" data-act="play"><b>' + esc(t.title) + '</b><small>' + esc(sub) + '</small></button>' +
      '<button class="icon" type="button" data-act="side" aria-label="' + esc(iconLabel) + '" title="' + esc(iconLabel) + '">' + icon + '</button></div>';
  }
  function renderQueue() {
    const n = state.queue.length;
    $('#queue-count').textContent = n ? '(' + n + ')' : '';
    $('#pane-queue').innerHTML = '<div class="bar"><h3>Queue</h3><label class="check"><span>Autoplay</span><span class="sw"><input id="autoplay" type="checkbox"' + (state.autoplay ? ' checked' : '') + '><i></i></span></label></div>' +
      (n ? '<div class="rows long">' + state.queue.map((t, i) => rowHtml(t, i, i === player.index || (player.index < 0 && i === state.current), ICON.more, 'More')).join('') + '</div>' +
        '<div class="bar"><span class="hint">Effects apply to every track.</span><span style="display:flex;gap:8px"><button class="btn quiet small" type="button" data-act="save-queue">Save as playlist</button><button class="btn quiet small" type="button" data-act="clear">Clear</button></span></div>'
        : '<p class="empty">The queue is empty. Paste a link above, add audio files, or load the demo riddim.</p>');
  }
  let openList = '';
  function renderLists() {
    const lists = state.lists;
    $('#pane-lists').innerHTML = '<div class="bar"><h3>Playlists</h3><button class="btn quiet small" type="button" data-act="new">New playlist</button></div>' +
      (lists.length ? lists.map((l) => {
        const total = l.tracks.reduce((s, t) => s + (t.duration || 0), 0);
        return '<article class="list" data-id="' + esc(l.id) + '"><header><button class="name" type="button" data-act="open"><b>' + esc(l.name) + '</b><small>' +
          l.tracks.length + (l.tracks.length === 1 ? ' track' : ' tracks') + (total ? ' · ' + clock(total) : '') + '</small></button>' +
          '<button class="btn small" type="button" data-act="play-list"' + (l.tracks.length ? '' : ' disabled') + '>Play</button>' +
          '<button class="icon" type="button" data-act="list-more" aria-label="More">' + ICON.more + '</button></header>' +
          (openList === l.id ? (l.tracks.length ? '<div class="rows">' + l.tracks.map((t, i) => rowHtml(t, i, false, ICON.close, 'Remove from playlist')).join('') + '</div>'
            : '<p class="empty">Empty. Use the three dots on a track in the queue to put it here.</p>') : '') + '</article>';
      }).join('') : '<p class="empty">' + (helper.hosted ? 'Playlists keep YouTube tracks, and those need DubDeck running on your own device. Tap “Files only” at the top to see how.'
        : 'No playlists yet. Paste a YouTube playlist link above and save it, or save the queue as one.') + '</p>');
  }

  function controlHtml(m, c, f) {
    if (c.when && !c.when(f)) return '';
    if (c.type === 'check') {
      return '<label class="check"><span>' + esc(c.label) + '</span><span class="sw"><input type="checkbox" data-c="' + m.id + '.' + c.k + '"' + (f[c.k] ? ' checked' : '') + '><i></i></span></label>';
    }
    if (c.type === 'choice') {
      return '<div class="ctl"><div class="lbl"><span>' + esc(c.label) + '</span></div><div class="choices">' + c.options.map((o) =>
        '<button type="button" data-c="' + m.id + '.' + c.k + '" data-v="' + esc(o[0]) + '" aria-pressed="' + (f[c.k] === o[0]) + '">' + esc(o[1]) + '</button>').join('') + '</div></div>';
    }
    if (c.type === 'tempo') return '<div class="tempo" id="tempo-row">' + tempoHtml() + '</div>';
    const v = getValue(f, c.k), p = ((v - c.min) / (c.max - c.min)) * 100;
    const id = 'c-' + m.id + '-' + c.k.replace('.', '-');
    return '<div class="ctl"><div class="lbl"><label for="' + id + '">' + esc(c.label2 ? c.label2(f) : c.label) + '</label><output for="' + id + '" class="num">' + esc(c.show(v, f)) + '</output></div>' +
      '<input id="' + id + '" type="range" min="' + c.min + '" max="' + c.max + '" step="' + c.step + '" value="' + v + '" data-c="' + m.id + '.' + c.k + '" style="--p:' + p.toFixed(1) + '%"></div>';
  }
  function tempoHtml() {
    const bpm = engine && engine.tempo;
    if (engine && !engine.beatNode && !bpm) return '<span>This browser cannot listen for the beat here. Tap the tempo, or use the time below.</span><button type="button" data-tempo="tap">Tap</button>';
    if (!bpm) return '<span>Listening for the beat. Until it is found, the time below is used.</span><button type="button" data-tempo="tap">Tap</button>';
    return '<span>Tempo <b class="num">' + bpm.toFixed(0) + ' BPM</b> ' + (engine.tempoLock ? 'set by you' : 'heard') + '</span>' +
      '<button type="button" data-tempo="half" aria-label="Half the tempo">÷2</button><button type="button" data-tempo="double" aria-label="Double the tempo">×2</button>' +
      '<button type="button" data-tempo="tap">Tap</button>' + (engine.tempoLock ? '<button type="button" data-tempo="auto">Auto</button>' : '');
  }
  function stripHtml(m) {
    const f = state.fx[m.id], note = m.note ? m.note(f) : '';
    return '<header><h3>' + esc(m.name) + '</h3><span class="sum num">' + esc(f.on ? m.sum(f) : 'off') + '</span>' +
      '<span class="sw"><input type="checkbox" data-on="' + m.id + '" aria-label="' + esc(m.name) + '"' + (f.on ? ' checked' : '') + '><i></i></span></header>' +
      '<div class="body">' + m.controls.map((c) => controlHtml(m, c, f)).join('') + (note ? '<p class="note">' + esc(note) + '</p>' : '') +
      '<div class="foot">' + (m.max ? '<button class="link" type="button" data-max="' + m.id + '">Max</button>' : '<span></span>') +
      '<button class="link" type="button" data-reset="' + m.id + '">Reset</button></div></div>';
  }
  function renderRack() {
    $('#rack').innerHTML = MODULES.map((m) => '<article class="strip' + (state.fx[m.id].on ? ' on' : '') + '" id="strip-' + m.id + '">' + stripHtml(m) + '</article>').join('');
  }
  function renderStrip(id) {
    const node = $('#strip-' + id), m = moduleOf(id);
    if (!node || !m) return;
    node.className = 'strip' + (state.fx[id].on ? ' on' : '');
    node.innerHTML = stripHtml(m);
  }
  function renderPresets() {
    const mine = state.presets.find((p) => p.name === state.preset);
    $('#presets').innerHTML = PRESETS.map((p) => '<button class="chip" type="button" data-preset="' + esc(p.name) + '" aria-pressed="' + (state.preset === p.name) + '">' + esc(p.name) + '</button>').join('') +
      state.presets.map((p) => '<button class="chip mine" type="button" data-preset="' + esc(p.name) + '" aria-pressed="' + (state.preset === p.name) + '">' + esc(p.name) + '</button>').join('') +
      '<button class="chip mine" type="button" data-preset-save>Save these settings</button>' +
      (mine ? '<button class="chip mine" type="button" data-preset-drop="' + esc(mine.name) + '">Delete “' + esc(mine.name) + '”</button>' : '');
  }
  function usePreset(name) {
    const own = state.presets.find((p) => p.name === name), built = PRESETS.find((p) => p.name === name);
    if (!own && !built) return;
    if (own) state.fx = clone(own.fx);
    else { const fx = baseFx(); for (const m in built.fx) Object.assign(fx[m], clone(built.fx[m])); state.fx = fx; }
    for (const m in D.DEFAULT_FX) state.fx[m] = Object.assign(clone(D.DEFAULT_FX[m]), state.fx[m] || {});
    state.preset = name;
    fxChanged(true);
    renderRack(); renderPresets();
  }
  function fxChanged(keepPreset) {
    if (!keepPreset && state.preset) { state.preset = ''; renderPresets(); }
    if (engine) { engine.apply(state.fx); applyRate(); }
    save();
  }

  function showNow() {
    const t = current() || state.queue[state.current] || null;
    $('#title').textContent = t ? t.title : 'Nothing playing';
    $('#by').textContent = t ? t.artist || '' : 'Add a track to start';
    $('#art').innerHTML = t && t.thumb ? '<img src="' + esc(t.thumb) + '" alt="" referrerpolicy="no-referrer">' : ICON.note;
    if ('mediaSession' in navigator && window.MediaMetadata && t) {
      try {
        navigator.mediaSession.metadata = new MediaMetadata({ title: t.title, artist: t.artist || 'DubDeck',
          artwork: t.thumb ? [{ src: t.thumb, sizes: '320x180', type: 'image/jpeg' }] : [] });
      } catch (e) { /* metadata is a nicety */ }
    }
    showKeys(); showTime();
  }
  function showKeys() {
    const play = $('#b-play'), busy = player.loading;
    play.innerHTML = busy ? ICON.busy : player.playing ? ICON.pause : ICON.play;
    play.classList.toggle('busy', busy);
    const label = busy ? 'Loading' : player.playing ? 'Pause' : 'Play';
    play.setAttribute('aria-label', label); play.title = label;
    $('#b-shuffle').setAttribute('aria-pressed', String(state.shuffle));
    const rep = $('#b-repeat');
    rep.innerHTML = state.repeat === 'one' ? ICON.repeatOne : ICON.repeat;
    rep.setAttribute('aria-pressed', String(state.repeat !== 'off'));
    rep.title = state.repeat === 'one' ? 'Repeating this track' : state.repeat === 'all' ? 'Repeating the queue' : 'Repeat';
    rep.setAttribute('aria-label', rep.title);
    if ('mediaSession' in navigator) { try { navigator.mediaSession.playbackState = player.playing ? 'playing' : 'paused'; } catch (e) { /* fine */ } }
  }
  let seeking = false;
  function showTime() {
    const now = player.index >= 0 ? position() : state.current >= 0 ? state.position : 0, all = length();
    $('#t-now').textContent = clock(now); $('#t-all').textContent = clock(all);
    if (!seeking) {
      const seek = $('#seek'), v = all ? Math.round((now / all) * 1000) : 0;
      seek.value = v; seek.style.setProperty('--p', v / 10 + '%');
    }
  }
  function showTempo(bpm) {
    const lamp = $('#lamp-tempo');
    lamp.hidden = !bpm;
    if (bpm) lamp.textContent = bpm.toFixed(0) + ' BPM';
    const row = $('#tempo-row');
    if (row) row.innerHTML = tempoHtml();
    const sum = $('#strip-echo .sum');
    if (sum && state.fx.echo.on) sum.textContent = moduleOf('echo').sum(state.fx.echo);
  }

  // the spectrum on the meter bridge
  const viz = { canvas: null, g: null, bins: null, bars: 44, level: null, cap: null, w: 0, h: 0, colors: {}, limit: false, edges: null };
  function sizeViz() {
    const c = viz.canvas, ratio = Math.min(window.devicePixelRatio || 1, 2);
    viz.w = c.clientWidth; viz.h = c.clientHeight;
    c.width = Math.max(1, Math.round(viz.w * ratio)); c.height = Math.max(1, Math.round(viz.h * ratio));
    viz.g.setTransform(ratio, 0, 0, ratio, 0, 0);
    const css = getComputedStyle(document.documentElement);
    viz.colors = { bar: css.getPropertyValue('--accent').trim(), cap: css.getPropertyValue('--stage-ink').trim(), rest: css.getPropertyValue('--stage-line').trim() };
  }
  function drawViz() {
    requestAnimationFrame(drawViz);
    if (document.hidden) return;
    const g = viz.g, n = viz.bars, live = engine && player.playing;
    if (live) {
      if (!viz.bins) {
        viz.bins = new Uint8Array(engine.analyser.frequencyBinCount);
        const per = ctx.sampleRate / engine.analyser.fftSize;
        viz.edges = Array.from({ length: n + 1 }, (x, i) => Math.max(1, Math.round((36 * Math.pow(16000 / 36, i / n)) / per)));
      }
      engine.analyser.getByteFrequencyData(viz.bins);
    } else if (viz.idle) return;
    let moving = false;
    g.clearRect(0, 0, viz.w, viz.h);
    const gap = 3, bw = (viz.w - gap * (n - 1)) / n, floor = viz.h, tall = viz.h * 0.58;
    for (let i = 0; i < n; i++) {
      let v = 0;
      if (live) {
        const a = viz.edges[i], b = Math.max(a + 1, viz.edges[i + 1]);
        for (let k = a; k < b && k < viz.bins.length; k++) if (viz.bins[k] > v) v = viz.bins[k];
        v = Math.pow(v / 255, 1.6);
      }
      const rest = 0.05 + 0.07 * Math.sin((i / n) * Math.PI);
      viz.level[i] = Math.max(v, viz.level[i] * 0.86, rest);
      viz.cap[i] = Math.max(viz.level[i], viz.cap[i] - 0.012);
      if (viz.level[i] > rest + 0.002 || viz.cap[i] > rest + 0.002) moving = true;
      const x = i * (bw + gap), h = viz.level[i] * tall;
      g.fillStyle = live || moving ? viz.colors.bar : viz.colors.rest;
      g.fillRect(x, floor - h, bw, h);
      if (viz.cap[i] > rest + 0.01) { g.fillStyle = viz.colors.cap; g.fillRect(x, floor - viz.cap[i] * tall - 2, bw, 2); }
    }
    viz.idle = !live && !moving;
    if (engine) {
      const hot = live && engine.limiter.reduction < -2 && state.fx.loud.limiter !== false;
      if (hot !== viz.limit) { viz.limit = hot; $('#lamp-limit').classList.toggle('on', hot); }
    }
  }

  // ------------------------------------------------------------------------- sheets and toasts --
  let sheetDone = null;
  function sheet(html, done) {
    $('#sheet').innerHTML = html;
    $('#veil').hidden = false;
    sheetDone = done || null;
    const first = $('#sheet input, #sheet button');
    if (first) first.focus();
  }
  function closeSheet(value) {
    $('#veil').hidden = true;
    const done = sheetDone;
    sheetDone = null;
    if (done) done(value === undefined ? null : value);
  }
  const ask = (title, value, ok) => new Promise((resolve) => {
    sheet('<h3>' + esc(title) + '</h3><form id="ask-form" style="display:grid;gap:12px"><input class="field" id="ask-input" maxlength="60" value="' + esc(value || '') + '" aria-label="' + esc(title) + '">' +
      '<div class="acts"><button class="btn quiet" type="button" data-close>Cancel</button><button class="btn" type="submit">' + esc(ok || 'Save') + '</button></div></form>', resolve);
    const input = $('#ask-input');
    input.select();
    $('#ask-form').addEventListener('submit', (e) => { e.preventDefault(); const v = input.value.trim(); if (v) closeSheet(v); });
  });
  const choose = (title, options) => new Promise((resolve) => {
    sheet('<h3>' + esc(title) + '</h3><div class="pick">' + options.map((o, i) => '<button type="button" data-pick="' + i + '">' + esc(o.label) + '</button>').join('') +
      '</div><div class="acts"><button class="btn quiet" type="button" data-close>Cancel</button></div>', (i) => resolve(i === null ? null : options[i].value));
  });
  let toastTimer = 0, toastRun = null;
  function toast(text, action) {
    const node = $('#toast');
    toastRun = action ? action.run : null;
    node.innerHTML = '<span>' + esc(text) + '</span>' + (action ? '<button type="button">' + esc(action.label) + '</button>' : '');
    node.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { node.hidden = true; }, action ? 7000 : 3800);
  }

  // playlists
  const listById = (id) => state.lists.find((l) => l.id === id);
  async function saveAsList(tracks, suggested) {
    const usable = tracks.filter((t) => t.kind === 'yt').map(keepable);
    if (!usable.length) { toast('Only YouTube tracks can be kept in a playlist. Files are gone once the page closes.'); return; }
    const name = await ask('Name this playlist', suggested || 'My playlist');
    if (!name) return;
    state.lists.unshift({ id: uid(), name: name, tracks: usable });
    save(); renderLists();
    toast('Saved “' + name + '” with ' + usable.length + (usable.length === 1 ? ' track' : ' tracks'), { label: 'Open playlists', run: () => setTab('lists') });
  }
  async function addToList(track) {
    if (track.kind !== 'yt') { toast('Only YouTube tracks can be kept in a playlist.'); return; }
    const options = state.lists.map((l) => ({ label: l.name, value: l.id })).concat([{ label: 'New playlist…', value: '+' }]);
    let id = await choose('Add to which playlist?', options);
    if (!id) return;
    if (id === '+') {
      const name = await ask('Name this playlist', 'My playlist');
      if (!name) return;
      id = uid(); state.lists.unshift({ id: id, name: name, tracks: [] });
    }
    const list = listById(id);
    if (list.tracks.some((t) => t.id === track.id)) { toast('Already in “' + list.name + '”.'); return; }
    list.tracks.push(keepable(track));
    save(); renderLists(); toast('Added to “' + list.name + '”');
  }

  function setTab(name) {
    const wide = window.matchMedia('(min-width: 1000px)').matches;
    if (wide && name === 'fx') name = 'queue';
    state.tab = name;
    document.querySelectorAll('.tabs button').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.tab === name)));
    for (const p of ['fx', 'queue', 'lists']) $('#pane-' + p).classList.toggle('off', p !== name);
    save();
  }

  // ------------------------------------------------------------------------------ wiring up --
  function addFiles(files) {
    const tracks = Array.from(files).filter((f) => /^(audio|video)\//.test(f.type) || /\.(mp3|m4a|aac|wav|flac|ogg|opus|webm|mp4)$/i.test(f.name)).map((f) => (
      { kind: 'file', title: f.name.replace(/\.[^.]+$/, ''), artist: 'File on this device', url: URL.createObjectURL(f), file: f }));
    if (!tracks.length) { toast('Those are not audio files.'); return; }
    addTracks(tracks, { playIfIdle: true });
    toast(tracks.length === 1 ? 'Added “' + tracks[0].title + '”' : 'Added ' + tracks.length + ' files');
  }
  let taps = [];
  function tapTempo() {
    const now = performance.now();
    taps = taps.filter((t) => now - t < 2500).concat(now);
    if (taps.length >= 3 && engine) {
      const span = (taps[taps.length - 1] - taps[0]) / (taps.length - 1);
      engine.lockTempo(60000 / span);
    } else toast('Keep tapping in time with the beat.');
  }

  function wire() {
    $('#b-play').innerHTML = ICON.play; $('#b-next').innerHTML = ICON.next; $('#b-prev').innerHTML = ICON.prev;
    $('#b-shuffle').innerHTML = ICON.shuffle; $('#b-repeat').innerHTML = ICON.repeat;
    $('#b-play').addEventListener('click', toggle);
    $('#b-next').addEventListener('click', () => next(true));
    $('#b-prev').addEventListener('click', previous);
    $('#b-shuffle').addEventListener('click', () => { state.shuffle = !state.shuffle; player.upcoming = -1; player.round = current() ? [current().key] : []; showKeys(); save(); if (player.playing) planNext(); });
    $('#b-repeat').addEventListener('click', () => { state.repeat = { off: 'all', all: 'one', one: 'off' }[state.repeat] || 'off'; player.upcoming = -1; showKeys(); save(); if (player.playing) planNext(); });
    const seek = $('#seek');
    seek.addEventListener('input', () => { seeking = true; seek.style.setProperty('--p', seek.value / 10 + '%'); $('#t-now').textContent = clock((seek.value / 1000) * length()); });
    seek.addEventListener('change', () => { seeking = false; if (player.index >= 0) seekTo((seek.value / 1000) * length()); else state.position = (seek.value / 1000) * length(); });
    const vol = $('#volume');
    vol.value = state.volume; vol.style.setProperty('--p', state.volume + '%');
    vol.addEventListener('input', () => { state.volume = +vol.value; vol.style.setProperty('--p', vol.value + '%'); if (engine) engine.setVolume(state.volume); save(); });

    $('#add-form').addEventListener('submit', (e) => { e.preventDefault(); submitAdd($('#add-input').value); });
    $('#add-files').addEventListener('click', () => $('#file-input').click());
    $('#file-input').addEventListener('change', (e) => { addFiles(e.target.files); e.target.value = ''; });
    $('#add-demo').addEventListener('click', () => {
      const i = state.queue.findIndex((t) => t.kind === 'demo');
      if (i >= 0) playAt(i); else addTracks([demoTrack()], { play: true });
    });
    document.addEventListener('dragover', (e) => { if (e.dataTransfer && Array.from(e.dataTransfer.types || []).indexOf('Files') >= 0) e.preventDefault(); });
    document.addEventListener('drop', (e) => { if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) { e.preventDefault(); addFiles(e.dataTransfer.files); } });
    $('#status').addEventListener('click', explainStatus);
    $('#hosted-how').addEventListener('click', explainHelper);
    document.querySelectorAll('.tabs button').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.tab)));
    window.matchMedia('(min-width: 1000px)').addEventListener('change', () => setTab(state.tab));

    $('#found').addEventListener('click', (e) => {
      const b = e.target.closest('[data-act]');
      if (!b) return;
      const act = b.dataset.act, row = b.closest('.row'), t = row ? foundItems[+row.dataset.i] : null;
      if (act === 'shut') $('#found').hidden = true;
      else if (act === 'play' && t) { addTracks([t], { play: true }); $('#found').hidden = true; }
      else if (act === 'side' && t) { addTracks([t], { playIfIdle: true }); toast('Added “' + t.title + '”'); }
      else if (act === 'all-play') { replaceQueue(foundItems, 0); $('#found').hidden = true; setTab('queue'); }
      else if (act === 'all-queue') { addTracks(foundItems, { playIfIdle: true }); toast('Added ' + foundItems.length + ' tracks'); $('#found').hidden = true; }
      else if (act === 'all-save') saveAsList(foundItems, b.dataset.name);
    });

    $('#pane-queue').addEventListener('change', (e) => { if (e.target.id === 'autoplay') { state.autoplay = e.target.checked; save(); } });
    $('#pane-queue').addEventListener('click', async (e) => {
      const b = e.target.closest('[data-act]');
      if (!b) return;
      const row = b.closest('.row'), i = row ? +row.dataset.i : -1, act = b.dataset.act;
      if (act === 'play') playAt(i);
      else if (act === 'clear') { stopSound(); player.token++; state.queue = []; player.index = -1; state.current = -1; player.history = []; player.round = []; player.loading = false; renderQueue(); showNow(); save(); }
      else if (act === 'save-queue') saveAsList(state.queue, 'My playlist');
      else if (act === 'side') {
        const t = state.queue[i], key = t.key;
        const what = await choose(t.title, [{ label: 'Play next', value: 'next' }, { label: 'Add to a playlist', value: 'list' }, { label: 'Remove from the queue', value: 'drop' }]);
        const at = state.queue.findIndex((x) => x.key === key);
        if (at < 0 || !what) return;
        if (what === 'drop') removeAt(at);
        else if (what === 'list') addToList(t);
        else if (at !== player.index) {
          const moved = state.queue.splice(at, 1)[0];
          if (at < player.index) player.index--;
          state.queue.splice(player.index + 1, 0, moved);
          state.current = player.index; player.upcoming = -1;
          renderQueue(); save(); if (player.playing) planNext();
        }
      }
    });

    $('#pane-lists').addEventListener('click', async (e) => {
      const b = e.target.closest('[data-act]');
      if (!b) return;
      const act = b.dataset.act, box = b.closest('.list'), list = box ? listById(box.dataset.id) : null, row = b.closest('.row');
      if (act === 'new') { const name = await ask('Name this playlist', 'My playlist'); if (name) { const id = uid(); state.lists.unshift({ id: id, name: name, tracks: [] }); openList = id; save(); renderLists(); } }
      else if (!list) return;
      else if (act === 'open') { openList = openList === list.id ? '' : list.id; renderLists(); }
      else if (act === 'play-list') { replaceQueue(list.tracks, 0, false); setTab('queue'); }
      else if (act === 'play' && row) { replaceQueue(list.tracks, +row.dataset.i); setTab('queue'); }
      else if (act === 'side' && row) { list.tracks.splice(+row.dataset.i, 1); save(); renderLists(); }
      else if (act === 'list-more') {
        const what = await choose(list.name, [{ label: 'Shuffle play', value: 'shuffle' }, { label: 'Add to the queue', value: 'queue' }, { label: 'Rename', value: 'name' }, { label: 'Delete this playlist', value: 'drop' }]);
        if (what === 'shuffle' && list.tracks.length) { replaceQueue(list.tracks, undefined, true); setTab('queue'); }
        else if (what === 'queue' && list.tracks.length) { addTracks(list.tracks, { playIfIdle: true }); toast('Added ' + list.tracks.length + ' tracks'); }
        else if (what === 'name') { const name = await ask('Rename playlist', list.name); if (name) { list.name = name; save(); renderLists(); } }
        else if (what === 'drop') {
          const sure = await choose('Delete “' + list.name + '”?', [{ label: 'Yes, delete it', value: 'yes' }]);
          if (sure === 'yes') { state.lists = state.lists.filter((l) => l !== list); save(); renderLists(); }
        }
      }
    });

    const rack = $('#rack');
    rack.addEventListener('input', (e) => {
      const t = e.target;
      if (t.type !== 'range' || !t.dataset.c) return;
      const id = t.dataset.c.split('.')[0], k = t.dataset.c.slice(id.length + 1), m = moduleOf(id), c = m.controls.find((x) => x.k === k), v = +t.value;
      setValue(state.fx[id], k, v);
      t.style.setProperty('--p', ((v - c.min) / (c.max - c.min)) * 100 + '%');
      $('output', t.closest('.ctl')).textContent = c.show(v, state.fx[id]);
      fxChanged();
      $('.sum', t.closest('.strip')).textContent = m.sum(state.fx[id]);
    });
    rack.addEventListener('change', (e) => {
      const t = e.target;
      if (t.type !== 'checkbox') return;
      if (t.dataset.on) { state.fx[t.dataset.on].on = t.checked; fxChanged(); renderStrip(t.dataset.on); if (t.checked && t.dataset.on === 'echo' && engine) showTempo(engine.tempo); }
      else if (t.dataset.c) { const p = t.dataset.c.split('.'); state.fx[p[0]][p[1]] = t.checked; fxChanged(); renderStrip(p[0]); }
    });
    rack.addEventListener('click', (e) => {
      const b = e.target.closest('button');
      if (!b) return;
      if (b.dataset.v !== undefined && b.dataset.c) { const p = b.dataset.c.split('.'); state.fx[p[0]][p[1]] = b.dataset.v; fxChanged(); renderStrip(p[0]); }
      else if (b.dataset.max) { Object.assign(state.fx[b.dataset.max], moduleOf(b.dataset.max).max); fxChanged(); renderStrip(b.dataset.max); }
      else if (b.dataset.reset) { state.fx[b.dataset.reset] = Object.assign(clone(D.DEFAULT_FX[b.dataset.reset]), { on: true }); fxChanged(); renderStrip(b.dataset.reset); }
      else if (b.dataset.tempo && engine) {
        const how = b.dataset.tempo;
        if (how === 'tap') tapTempo();
        else if (how === 'auto') { engine.lockTempo(null); showTempo(engine.tempo); }
        else if (engine.tempo) engine.lockTempo(how === 'half' ? engine.tempo / 2 : engine.tempo * 2);
      }
    });

    $('#presets').addEventListener('click', async (e) => {
      const b = e.target.closest('button');
      if (!b) return;
      if (b.dataset.preset) usePreset(b.dataset.preset);
      else if (b.dataset.presetSave !== undefined) {
        const name = await ask('Name these settings', 'My sound');
        if (!name) return;
        if (PRESETS.some((p) => p.name === name)) { toast('That name belongs to a built-in preset. Pick another.'); return; }
        state.presets = state.presets.filter((p) => p.name !== name).concat([{ name: name, fx: clone(state.fx) }]);
        state.preset = name; save(); renderPresets(); toast('Saved “' + name + '”');
      } else if (b.dataset.presetDrop) { state.presets = state.presets.filter((p) => p.name !== b.dataset.presetDrop); state.preset = ''; save(); renderPresets(); }
    });

    $('#veil').addEventListener('click', (e) => {
      if (e.target.id === 'veil') { closeSheet(); return; }
      const b = e.target.closest('button');
      if (!b) return;
      if (b.dataset.copy) {
        const done = () => { b.textContent = 'Copied'; setTimeout(() => { b.textContent = 'Copy'; }, 1500); };
        const select = () => { const r = document.createRange(); r.selectNodeContents(b.previousElementSibling); const s = getSelection(); s.removeAllRanges(); s.addRange(r); };
        try { navigator.clipboard.writeText(b.dataset.copy).then(done, select); } catch (err) { select(); }
      } else if (b.dataset.pick !== undefined) closeSheet(+b.dataset.pick);
      else if (b.hasAttribute('data-close')) { const run = b.dataset.run; closeSheet(); if (run === 'files') $('#file-input').click(); }
    });
    $('#toast').addEventListener('click', (e) => { if (e.target.closest('button') && toastRun) { const run = toastRun; toastRun = null; $('#toast').hidden = true; run(); } });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && !$('#veil').hidden) { closeSheet(); return; }
      if (/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName) && e.target.type !== 'range' && e.target.type !== 'checkbox') return;
      if (e.metaKey || e.ctrlKey || e.altKey || !$('#veil').hidden) return;
      if (e.key === ' ' && e.target.tagName !== 'BUTTON') { e.preventDefault(); toggle(); }
      else if (e.key === 'ArrowRight' && e.target.type !== 'range') seekTo(position() + 5);
      else if (e.key === 'ArrowLeft' && e.target.type !== 'range') seekTo(position() - 5);
      else if (e.key === 'n' || e.key === 'N') next(true);
      else if (e.key === 'p' || e.key === 'P') previous();
    });
    // a picture that will not load (no connection, a video without one) gives way to the note sign
    document.addEventListener('error', (e) => {
      const img = e.target;
      if (!img || img.tagName !== 'IMG') return;
      const span = document.createElement('span');
      span.className = img.className; span.innerHTML = ICON.note;
      img.replaceWith(span);
    }, true);
    window.addEventListener('resize', () => { sizeViz(); viz.idle = false; });
    for (const q of ['(prefers-color-scheme: dark)']) window.matchMedia(q).addEventListener('change', () => { sizeViz(); viz.idle = false; });
    new MutationObserver(() => { sizeViz(); viz.idle = false; }).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  }

  // -------------------------------------------------------------------------------- start --
  if (!state.seen && !state.queue.length) { state.queue.push(Object.assign(demoTrack(), { key: uid(), bad: false })); state.current = 0; state.seen = true; }
  viz.canvas = $('#viz'); viz.g = viz.canvas.getContext('2d');
  viz.level = new Float32Array(viz.bars); viz.cap = new Float32Array(viz.bars);
  wire();
  renderPresets(); renderRack(); renderQueue(); renderLists(); showNow();
  setTab(state.tab);
  sizeViz(); requestAnimationFrame(drawViz);
  findHelper();
  ready.then((ok) => { if (!ok) toast('This browser has no Web Audio, so the effects cannot run here.'); });

  window.DubDeckApp = { state: state, player: player, helper: helper, playAt: playAt, next: next, addTracks: addTracks, usePreset: usePreset, get engine() { return engine; }, get audio() { return audio; }, position: position, length: length };
})();
