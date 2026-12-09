// The whole page in headless Chromium against the real server with a stand-in for yt-dlp (tests/fake_server.py).
// Run: node tests/e2e.test.mjs [folder for screenshots]     (exit code 1 when a check fails)
import { spawn, execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium, devices } = require('playwright');
const here = path.dirname(fileURLToPath(import.meta.url));
const python = process.env.PYTHON || 'python3';
const shots = process.argv[2] || '';
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'dubdeck-e2e-'));
const media = path.join(tmp, 'song.webm');
execFileSync(python, [path.join(here, 'make_media.py'), media, '60']); // long enough that no track ends by itself mid-test
execFileSync(python, [path.join(here, 'make_media.py'), path.join(tmp, 'my file.mp3'), '6']);

const proc = spawn(python, [path.join(here, 'fake_server.py'), media, '0', path.join(tmp, 'cache')], { stdio: ['ignore', 'pipe', 'inherit'] });
process.on('exit', () => proc.kill());
process.on('uncaughtException', (e) => { console.log('FAIL the test itself stopped:', e.message.split('\n')[0]); process.exit(1); });
process.on('unhandledRejection', (e) => { console.log('FAIL the test itself stopped:', String(e && e.message || e).split('\n').slice(0, 3).join(' ')); process.exit(1); });
const port = await new Promise((resolve, reject) => {
  proc.stdout.on('data', (d) => { const m = /ready (\d+)/.exec(String(d)); if (m) resolve(+m[1]); });
  proc.on('exit', (c) => reject(new Error('server stopped: ' + c)));
});
const base = `http://127.0.0.1:${port}/`;

const results = [];
const check = (name, ok, detail) => { results.push(ok); console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${detail !== undefined ? ': ' + detail : ''}`); };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const browser = await chromium.launch({ args: ['--autoplay-policy=user-gesture-required'] });
const errors = [];
async function open(context, url) {
  const page = await context.newPage();
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text() + ' @ ' + ((m.location() || {}).url || '')); });
  page.on('pageerror', (e) => errors.push('exception: ' + e.message));
  await page.goto(url || base);
  await page.waitForFunction(() => window.DubDeckApp && window.DubDeckApp.helper.known && window.DubDeckApp.engine);
  return page;
}
const app = (page, fn, arg) => page.evaluate(fn, arg);
const until = async (page, fn, arg, ms) => { try { await page.waitForFunction(fn, arg, { timeout: ms || 15000 }); return true; } catch (e) { return false; } };

// ------------------------------------------------------------------ a phone, first visit --
const phone = await browser.newContext({ ...devices['Pixel 7'] });
let page = await open(phone);
check('page loads on a phone', true, await page.title());
check('helper found: YouTube ready', (await page.textContent('#status span')) === 'YouTube ready' && !(await page.isVisible('#hosted-hint')));
check('at rest the meter is low', await app(page, () => { const c = document.querySelector('#viz'), d = c.getContext('2d').getImageData(0, c.height * 0.55, c.width, c.height * 0.45).data; let lit = 0; for (let i = 3; i < d.length; i += 4) if (d[i] > 0) lit++; return lit > 0 && lit < c.width * 40; }));
check('first visit has the demo in the queue', await app(page, () => DubDeckApp.state.queue.length === 1 && DubDeckApp.state.queue[0].kind === 'demo'));
check('nothing plays before a tap', await app(page, () => !DubDeckApp.player.playing));
check('no sideways scroll at phone width', await app(page, () => document.documentElement.scrollWidth <= window.innerWidth));
check('the worklet loaded (Beat Boost can find hits)', await app(page, () => !!DubDeckApp.engine.beatNode));

await page.click('#b-play');
check('play starts the demo', await until(page, () => DubDeckApp.player.playing && DubDeckApp.position() > 0.5));
check('the play button now says Pause', (await page.getAttribute('#b-play', 'aria-label')) === 'Pause');
check('the title shows on the meter bridge', (await page.textContent('#title')) === 'Demo riddim');
check('the spectrum is moving', await until(page, () => { const c = document.querySelector('#viz'), d = c.getContext('2d').getImageData(0, c.height * 0.55, c.width, c.height * 0.45).data; let lit = 0; for (let i = 3; i < d.length; i += 4) if (d[i] > 0) lit++; return lit > c.width * 40; }));

// presets and controls
await page.click('[data-preset="Sound System"]');
let fx = await app(page, () => DubDeckApp.state.fx);
check('Sound System preset switches on bass, beat, echo, reverb, drive', fx.bass.gain === 11 && fx.beat.on && fx.echo.on && fx.reverb.on && fx.drive.on && fx.loud.boost === 6 && !fx.space.on);
check('the preset chip is marked', (await page.getAttribute('[data-preset="Sound System"]', 'aria-pressed')) === 'true');
check('strips that are on show their controls', await page.isVisible('#strip-echo .body') && !(await page.isVisible('#strip-space .body')));
check('the tempo of the demo is heard (100 BPM)', await until(page, () => DubDeckApp.engine.tempo && Math.abs(DubDeckApp.engine.tempo - 100) < 2, null, 20000), await app(page, () => DubDeckApp.engine.tempo));
check('the echo follows the beat: 1/8 at 100 BPM is 300 ms', Math.abs(await app(page, () => DubDeckApp.engine.echoSeconds()) - 0.3) < 0.006, await page.textContent('#strip-echo .sum'));
check('the tempo lamp shows it', /^(99|100|101) BPM$/.test(await page.textContent('#lamp-tempo')));

await page.click('[data-max="bass"]');
fx = await app(page, () => DubDeckApp.state.fx);
check('Max on bass sets +24 dB and +18 dB sub', fx.bass.gain === 24 && fx.bass.sub === 18, await page.textContent('#strip-bass .sum'));
check('changing a control unmarks the preset', (await page.getAttribute('[data-preset="Sound System"]', 'aria-pressed')) === 'false');
check('the engine got it', await until(page, () => Math.abs(DubDeckApp.engine.shelf.gain.value - 24) < 0.3));
await page.locator('#c-bass-gain').fill('7.5');
check('a slider moves the value and its label', (await app(page, () => DubDeckApp.state.fx.bass.gain)) === 7.5 && (await page.textContent('#strip-bass output')) === '+7.5 dB');
await page.click('[data-reset="bass"]');
check('Reset puts bass back', await app(page, () => DubDeckApp.state.fx.bass.gain === 0 && DubDeckApp.state.fx.bass.on));
await page.locator('[data-on="space"]').check({ force: true });
await page.click('#strip-space [data-v="orbit"]');
check('3D: 8D can be picked and shows its speed', (await app(page, () => DubDeckApp.state.fx.space)).mode === 'orbit' && await page.isVisible('#c-space-speed') && !(await page.isVisible('#c-space-width')));
await page.locator('[data-on="speed"]').check({ force: true });
await page.locator('#c-speed-rate').fill('85');
check('speed 85% reaches the player', await app(page, () => DubDeckApp.audio.playbackRate === 0.85 && DubDeckApp.audio.defaultPlaybackRate === 0.85));
await page.locator('[data-on="echo"]').uncheck({ force: true });
await page.locator('[data-on="echo"]').check({ force: true });
await page.click('#strip-echo [data-tempo="double"]');
check('tempo can be doubled by hand', await app(page, () => Math.abs(DubDeckApp.engine.tempo - 200) < 4 && DubDeckApp.engine.tempoLock));
await page.click('#strip-echo [data-tempo="auto"]');
check('and handed back to the listener', await app(page, () => !DubDeckApp.engine.tempoLock));
await page.locator('[data-on="speed"]').uncheck({ force: true });

// a YouTube link
await page.click('.tabs [data-tab="queue"]');
await page.fill('#add-input', 'https://youtu.be/aaaaaaaa001');
await page.click('#add-go');
check('a link adds its track to the queue', await until(page, () => DubDeckApp.state.queue.length === 2));
check('the title is shown as text, not as markup', (await page.textContent('#pane-queue .row[data-i="1"] .what b')).includes('<b>&</b>') && (await page.locator('#pane-queue .row[data-i="1"] .what b b').count()) === 0);
check('the demo keeps playing (a new track only starts by itself when nothing plays)', await app(page, () => DubDeckApp.player.index === 0 && DubDeckApp.player.playing));
await page.click('#pane-queue .row[data-i="1"] [data-act="play"]');
check('tapping it plays it through the helper', await until(page, () => DubDeckApp.player.index === 1 && DubDeckApp.player.mode === 'media' && DubDeckApp.player.playing && DubDeckApp.audio.currentTime > 0.4));
check('its length is known', Math.abs(await app(page, () => DubDeckApp.length()) - 60) < 0.5, await page.textContent('#t-all'));
check('the tempo of the new track is heard (120 BPM)', await until(page, () => DubDeckApp.engine.tempo && Math.abs(DubDeckApp.engine.tempo - 120) < 3, null, 20000), await app(page, () => DubDeckApp.engine.tempo));
await page.locator('#seek').fill('500');
await page.dispatchEvent('#seek', 'change');
check('seeking to the middle', await until(page, () => Math.abs(DubDeckApp.audio.currentTime - 30) < 2.5), await app(page, () => DubDeckApp.audio.currentTime.toFixed(1)));
await page.click('#b-play');
check('pause', await until(page, () => !DubDeckApp.player.playing && DubDeckApp.audio.paused));
await page.click('#b-play');
check('and play again', await until(page, () => DubDeckApp.player.playing));

// a playlist link
await page.fill('#add-input', 'https://www.youtube.com/playlist?list=PL1234567890abc');
await page.click('#add-go');
check('a playlist link lists its tracks', await until(page, () => !document.querySelector('#found').hidden && document.querySelectorAll('#found .row').length === 3), await page.textContent('#found h3'));
await page.click('#found [data-act="all-save"]');
await page.fill('#ask-input', 'Road trip');
await page.click('#ask-form button[type="submit"]');
check('it can be saved as a playlist', await app(page, () => DubDeckApp.state.lists.length === 1 && DubDeckApp.state.lists[0].name === 'Road trip' && DubDeckApp.state.lists[0].tracks.length === 3));
await page.click('#found [data-act="all-queue"]');
check('and added to the queue', await app(page, () => DubDeckApp.state.queue.length === 5));
check('the next track is fetched ahead while this one plays', await until(page, async () => (await (await fetch('api/status?id=list0000001&fmt=opus')).json()).state !== 'none', null, 12000));

// autoplay to the next track
check('autoplay is on', await page.isChecked('#autoplay'));
await app(page, () => { DubDeckApp.audio.currentTime = 58.6; });
check('when a track ends the next one starts by itself', await until(page, () => DubDeckApp.player.index === 2 && DubDeckApp.player.playing && DubDeckApp.audio.currentTime > 0.3, null, 20000), await page.textContent('#title'));
check('the track after that is already being fetched', await until(page, async () => (await (await fetch('api/status?id=list0000002&fmt=opus')).json()).state !== 'none', null, 12000));
await page.click('#b-next');
check('next', await until(page, () => DubDeckApp.player.index === 3 && DubDeckApp.player.playing));
await page.click('#b-prev');
check('previous goes back', await until(page, () => DubDeckApp.player.index === 2 && DubDeckApp.player.playing));
await page.locator('#autoplay').uncheck({ force: true });
await app(page, () => { DubDeckApp.audio.currentTime = 59; });
check('with autoplay off it stops at the end', await until(page, () => !DubDeckApp.player.playing && DubDeckApp.audio.ended) && (await app(page, () => DubDeckApp.player.index)) === 2);
await page.locator('#autoplay').check({ force: true });
await page.click('#b-repeat'); await page.click('#b-repeat');
check('repeat cycles to "this track"', await app(page, () => DubDeckApp.state.repeat === 'one'));
await page.click('#b-play');
await until(page, () => DubDeckApp.player.playing);
await app(page, () => { DubDeckApp.audio.currentTime = 59; });
check('repeat one plays the same track again', await until(page, () => DubDeckApp.player.index === 2 && DubDeckApp.player.playing && DubDeckApp.audio.currentTime < 20 && DubDeckApp.audio.currentTime > 0.2, null, 20000));
await page.click('#b-repeat');

// a video that cannot be played, a search, a file
await app(page, () => DubDeckApp.addTracks([{ kind: 'yt', id: 'cut00000001', title: 'Breaks half way' }, { kind: 'yt', id: 'aaaaaaaa009', title: 'After the broken one', duration: 12 }], { next: true }));
await page.click('#b-next');
check('a track that fails says so and the next one plays', await until(page, () => DubDeckApp.player.playing && DubDeckApp.state.queue[DubDeckApp.player.index].id === 'aaaaaaaa009', null, 25000), (await page.textContent('#toast')).slice(0, 80));
check('the failed one is marked', (await page.textContent('#pane-queue .row[data-i="3"] small')).includes('could not play'));
await page.fill('#add-input', 'some riddim');
await page.click('#add-go');
check('words search', await until(page, () => !document.querySelector('#found').hidden && document.querySelectorAll('#found .row').length === 4), await page.textContent('#found h3'));
await page.click('#found .row[data-i="2"] [data-act="play"]');
check('tapping a result plays it and puts the results away', await until(page, () => DubDeckApp.player.playing && DubDeckApp.state.queue[DubDeckApp.player.index].id === 'find0000002') && !(await page.isVisible('#found')));
await page.fill('#add-input', 'https://vimeo.com/1');
await page.click('#add-go');
check('a link from elsewhere is refused in plain words', await until(page, () => /Only YouTube links/.test(document.querySelector('#toast').textContent)));
await page.setInputFiles('#file-input', path.join(tmp, 'my file.mp3'));
check('an audio file from the device is added', await until(page, () => DubDeckApp.state.queue.some((t) => t.kind === 'file' && t.title === 'my file')));
const fileAt = await app(page, () => DubDeckApp.state.queue.findIndex((t) => t.kind === 'file'));
await page.click(`#pane-queue .row[data-i="${fileAt}"] [data-act="play"]`);
check('and plays through the same effects', await until(page, () => DubDeckApp.player.playing && DubDeckApp.state.queue[DubDeckApp.player.index].kind === 'file' && DubDeckApp.position() > 0.4), await app(page, () => DubDeckApp.player.mode));

// queue menu
await page.click('#pane-queue .row[data-i="0"] [data-act="side"]');
await page.click('#sheet [data-pick="2"]');
check('a track can be removed from the queue', await app(page, () => !DubDeckApp.state.queue.some((t) => t.kind === 'demo')));
const before = await app(page, () => DubDeckApp.state.queue.length);
await page.click('#pane-queue .row[data-i="0"] [data-act="side"]');
await page.click('#sheet [data-pick="1"]');
await page.click('#sheet [data-pick="0"]');
check('and put into a playlist', await until(page, () => DubDeckApp.state.lists[0].tracks.length === 4) && (await app(page, () => DubDeckApp.state.queue.length)) === before);

// playlists
await page.click('.tabs [data-tab="lists"]');
check('the playlist is listed with its count', (await page.textContent('#pane-lists .list small')).startsWith('4 tracks'));
await page.click('#pane-lists [data-act="open"]');
check('opening it shows the tracks', (await page.locator('#pane-lists .list .row').count()) === 4);
await page.click('#pane-lists [data-act="play-list"]');
check('Play replaces the queue with it and starts', await until(page, () => DubDeckApp.state.queue.length === 4 && DubDeckApp.player.index === 0 && DubDeckApp.player.playing && DubDeckApp.state.queue[0].id === 'list0000001'));
if (shots) { await page.click('.tabs [data-tab="fx"]'); await sleep(400); await page.screenshot({ path: path.join(shots, 'phone-fx.png') }); await page.click('.tabs [data-tab="queue"]'); await sleep(300); await page.screenshot({ path: path.join(shots, 'phone-queue.png') }); }

// what is kept after closing the page
await sleep(600);
await page.close();
page = await open(phone);
let kept = await app(page, () => ({ q: DubDeckApp.state.queue.length, cur: DubDeckApp.state.current, lists: DubDeckApp.state.lists.length, fx: DubDeckApp.state.fx, playing: DubDeckApp.player.playing, title: document.querySelector('#title').textContent }));
check('queue, playlists and effects are kept', kept.q === 4 && kept.lists === 1 && kept.fx.space.mode === 'orbit' && kept.fx.echo.on && kept.cur === 0, kept.title);
check('nothing plays by itself on return', !kept.playing);
await page.click('#b-play');
check('play picks the track up again', await until(page, () => DubDeckApp.player.playing && DubDeckApp.player.index === 0));
check('the tab that was open is remembered', (await page.getAttribute('.tabs [data-tab="queue"]', 'aria-selected')) === 'true');
await page.click('.tabs [data-tab="fx"]');
await page.click('[data-preset-save]');
await page.fill('#ask-input', 'Mine');
await page.click('#ask-form button[type="submit"]');
check('settings can be saved as a preset', await app(page, () => DubDeckApp.state.presets.length === 1 && DubDeckApp.state.preset === 'Mine'));
await page.click('[data-preset="Clean"]');
check('Clean turns the effects off', await app(page, () => !DubDeckApp.state.fx.echo.on && !DubDeckApp.state.fx.space.on && DubDeckApp.state.fx.bass.gain === 0));
await page.click('[data-preset="Mine"]');
check('and the saved preset brings them back', await app(page, () => DubDeckApp.state.fx.echo.on && DubDeckApp.state.fx.space.mode === 'orbit'));
await phone.close();

// ------------------------------------------------------------- hosted: no helper behind the page --
const pageBytes = await (await fetch(base)).text();
const workletBytes = await (await fetch(base + 'worklet.js')).text();
const plain = http.createServer((req, res) => {
  if (req.url === '/') { res.writeHead(200, { 'content-type': 'text/html' }); res.end(pageBytes); }
  else if (req.url === '/worklet.js') { res.writeHead(200, { 'content-type': 'text/javascript' }); res.end(workletBytes); }
  else { res.writeHead(404); res.end(); }
});
await new Promise((r) => plain.listen(0, '127.0.0.1', r));
const hostedBase = `http://127.0.0.1:${plain.address().port}/`;
const hosted = await browser.newContext({ ...devices['Pixel 7'], colorScheme: 'dark' });
const expected = errors.length;
page = await open(hosted, hostedBase);
check('hosted: the page says Files only, and what works here', (await page.textContent('#status span')) === 'Files only' && await page.isVisible('#hosted-hint'));
await page.click('#hosted-how');
check('hosted: "How to set it up" opens the steps', await page.isVisible('#sheet') && (await page.textContent('#sheet')).includes('pip install -U yt-dlp'));
await page.click('#sheet [data-close]');
await page.fill('#add-input', 'https://youtu.be/aaaaaaaa001');
await page.click('#add-go');
check('hosted: a YouTube link explains what is needed', await page.isVisible('#sheet') && (await page.textContent('#sheet h3')).includes('running on your own device') && (await page.textContent('#sheet')).includes('python dubdeck.py'));
await page.click('#sheet [data-close]');
await page.click('#add-demo');
check('hosted: the demo plays', await until(page, () => DubDeckApp.player.playing && DubDeckApp.position() > 0.5));
await page.click('[data-preset="Dub Echo"]');
if (shots) { await sleep(900); await page.screenshot({ path: path.join(shots, 'phone-hosted-dark.png') }); }
await hosted.close(); plain.close();
const hostedErrors = errors.splice(expected).filter((e) => !/api\/ping/.test(e));
check('hosted: nothing but the missing helper is reported', hostedErrors.length === 0, hostedErrors.join(' | ').slice(0, 200));

// ----------------------------------------------------------------------------- a desktop --
for (const scheme of ['light', 'dark']) {
  const desk = await browser.newContext({ viewport: { width: 1360, height: 860 }, colorScheme: scheme });
  page = await open(desk);
  await page.click('#b-play');
  await until(page, () => DubDeckApp.player.playing);
  await page.click('[data-preset="Sound System"]');
  if (scheme === 'light') {
    check('desktop: effects and queue side by side', await page.isVisible('#pane-fx') && await page.isVisible('#pane-queue') && !(await page.isVisible('.tabs [data-tab="fx"]')));
    check('desktop: volume slider works', await (async () => { await page.locator('#volume').fill('50'); return app(page, () => DubDeckApp.state.volume === 50); })());
    await page.keyboard.press('Space');
    check('desktop: space pauses', await until(page, () => !DubDeckApp.player.playing));
    await page.keyboard.press('Space');
    await until(page, () => DubDeckApp.player.playing);
    check('desktop: no sideways scroll', await app(page, () => document.documentElement.scrollWidth <= window.innerWidth));
  }
  if (shots) { await sleep(1200); await page.screenshot({ path: path.join(shots, `desktop-${scheme}.png`) }); }
  await desk.close();
}

await browser.close();
proc.kill();
// expected here: the made-up videos have no pictures on YouTube, and two requests are refused on purpose
const real = errors.filter((e) => !/i\.ytimg\.com/.test(e) && !/api\/stream\?id=cut00000001/.test(e) && !/Failed to load resource.*(502|400)/.test(e));
check('no errors in the browser console', real.length === 0, real.slice(0, 4).join(' | ').slice(0, 400));
const failed = results.filter((x) => !x).length;
console.log(`\n${results.length - failed} of ${results.length} checks passed`);
fs.rmSync(tmp, { recursive: true, force: true });
process.exit(failed ? 1 : 0);
