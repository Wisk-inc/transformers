# DubDeck

A music player with an effects rack, for your own device. Paste a YouTube link (or a playlist, or search
words), or add audio files, and every track plays through the effects you set: bass, beat boost, echo,
reverb, 3D and 8D, loudness, speed, drive, a filter and a five-band equalizer.

All the sound work runs in the browser. A small Python program serves the page and, for YouTube links,
fetches the audio with [yt-dlp](https://github.com/yt-dlp/yt-dlp) so the page can play it.

## Run it

One file, `release/dubdeck.py` (made by `python build.py`), is all you copy to the device.

**Android (Termux)**

```
pkg install python nodejs
pip install -U yt-dlp
python dubdeck.py
```

**A computer** needs Python 3.9 or newer and Node.js (or Deno), then the last two lines above.

It prints an address, `http://127.0.0.1:8777`, and opens it. Leave the program running while you listen.
On Android it holds a wake lock so the phone does not stop it when the browser is in front.

Options: `--port`, `--cache-mb` (disk the kept audio may take, 600 by default), `--no-open`,
`--host 0.0.0.0` to reach it from other devices on your network (Beat Boost then needs `localhost` or
https, a browser rule for audio worklets).

It listens on your device only, takes YouTube links only, and keeps the audio it fetched in
`~/.cache/dubdeck` up to the size limit, oldest first out. It is meant for your own listening; putting it
on a public server would make it a service that hands out other people's recordings.

## Why a helper at all

A web page cannot reach the sound of an embedded YouTube player: the browser keeps another site's audio
out of the page's hands, so there is nothing to put a bass boost on. The helper gets the audio as a file
from the same address as the page, and then the page may process it. For the same reason the hosted copy
of the page (`release/page.html`, no helper behind it) plays audio files and its demo riddim only.

## The effects

| Strip | What it does | Range |
|---|---|---|
| Bass | low shelf at 50 to 250 Hz, and a sub band at 48 Hz | to +24 dB, sub to +18 dB |
| Beat Boost | lifts each hit of the low band and leaves held notes alone | hits to about +9 dB |
| Echo | repeats locked to the beat it hears (1/16 to 1/2 notes) or set in ms, straight or bouncing left and right | 40 to 1500 ms |
| Reverb | a room made to order: size, damping, pre-delay | 0.35 to 10.5 s |
| 3D Space | Wide (works on speakers), Surround and 8D (for headphones) | one turn in 1 to 33 s |
| Loudness | clean gain to +6 dB, then it leans on a limiter and a soft ceiling | to +18 dB |
| Speed | 50 to 150 %, pitch following (slowed, sped up) or kept | |
| Drive | saturation, loudness held level | |
| Filter | Muffle (the next room) and Thin (a small radio) | |
| Equalizer | 60 Hz, 230 Hz, 910 Hz, 3.6 kHz, 14 kHz | ±12 dB |

Presets set several strips at once (Bass Boost, Mega Bass, Sound System, Dub Echo, Slowed + Reverb, Sped
Up, 8D, Concert Hall, Next Room), and your own settings can be saved beside them. The settings stay on
for every track, so a playlist plays through them from start to end.

Nothing leaves above full scale however far the sliders go: a limiter rides the level down and a soft
ceiling catches the rest.

## How it is put together

```
web/app.html    markup and styles
web/app.js      player, queue, playlists, presets, the strips
web/engine.js   the audio graph, the room builder, the tempo estimate, the demo riddim
web/worklet.js  the only code on the audio thread: Beat Boost's hit detector and the tempo listener
server.py       serves the page; /api/resolve, /api/stream, /api/prefetch, /api/status
build.py        packs it all into release/
```

Every effect is built from the browser's own audio nodes, which run natively. The helper downloads a
track once, lets the page read the file while it is still arriving, and fetches the next track of the
queue ahead of time.

## Tests

```
node tests/engine.test.mjs                      # 77 measurements of the effects, rendered offline
python -m pytest tests -q --confcutdir=.        # the helper: links, ranges, growing files, failures, cache
node tests/e2e.test.mjs                         # the page in a phone and a desktop browser
python tests/live_check.py                      # one real YouTube run (a Creative Commons video); needs the network
```

The browser tests need Node.js with Playwright and Chromium; the helper's need pytest and ffmpeg.
