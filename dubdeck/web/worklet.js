// DubDeck beat processor.
// Input 0: the low band, which it gives back with each hit pushed up (Beat Boost).
// Input 1: the full signal, which it only listens to, to find the tempo.
class DubDeckBeat extends AudioWorkletProcessor {
  static get parameterDescriptors() {
    return [{ name: 'amount', defaultValue: 0, minValue: 0, maxValue: 2, automationRate: 'k-rate' }];
  }

  constructor() {
    super();
    const sr = sampleRate;
    const k = (seconds) => 1 - Math.exp(-1 / (seconds * sr));
    this.fastUp = k(0.0008); this.fastDown = k(0.045);
    this.slowUp = k(0.03); this.slowDown = k(0.15);
    this.gainUp = k(0.0015); this.gainDown = k(0.06);
    this.fast = 0; this.slow = 0; this.gain = 1;
    // tempo: one onset value per 256 frames, 12 seconds kept, a copy sent to the page once a second
    this.hop = 256; this.rate = sr / this.hop;
    this.ring = new Float32Array(Math.round(this.rate * 12)); this.at = 0; this.filled = 0;
    this.count = 0; this.lowSum = 0; this.highSum = 0; this.lowLast = 0; this.highLast = 0;
    this.lp = 0; this.lpK = 1 - Math.exp(-2 * Math.PI * 1800 / sr);
    this.sinceSend = 0; this.sendEvery = Math.round(this.rate);
  }

  process(inputs, outputs, parameters) {
    const low = inputs[0], full = inputs[1], out = outputs[0];
    const amount = parameters.amount[0];
    const frames = out[0].length;
    const l = low[0], r = low[1] || low[0];
    const fl = full[0], fr = full[1] || full[0];
    for (let i = 0; i < frames; i++) {
      const a = l ? l[i] : 0, b = r ? r[i] : 0;
      const level = Math.max(Math.abs(a), Math.abs(b));
      this.fast += (level > this.fast ? this.fastUp : this.fastDown) * (level - this.fast);
      // the slow level follows the fast one, so on a held note the two sit together
      this.slow += (this.fast > this.slow ? this.slowUp : this.slowDown) * (this.fast - this.slow);
      // how far the fast level stands above the slow one: 0 on a held note, 1 and more on a hit
      let hit = (this.fast - this.slow) / (this.slow + 1e-3) - 0.15;
      if (hit < 0) hit = 0; else if (hit > 1.5) hit = 1.5;
      const target = 1 + amount * hit * 0.75;
      this.gain += (target > this.gain ? this.gainUp : this.gainDown) * (target - this.gain);
      out[0][i] = a * this.gain;
      if (out[1]) out[1][i] = b * this.gain;

      const mono = fl ? (fl[i] + (fr ? fr[i] : fl[i])) * 0.5 : 0;
      this.lp += this.lpK * (mono - this.lp);
      const high = mono - this.lp, lowMono = (a + b) * 0.5;
      this.lowSum += lowMono * lowMono; this.highSum += high * high;
      if (++this.count === this.hop) this.onset();
    }
    return true;
  }

  onset() {
    const low = Math.log(this.lowSum / this.hop + 1e-7), high = Math.log(this.highSum / this.hop + 1e-8);
    // a hit is a jump in level of more than about 1 dB between hops; smaller ripples are not counted
    const value = Math.max(0, low - this.lowLast - 0.2) + 0.7 * Math.max(0, high - this.highLast - 0.2);
    this.lowLast = low; this.highLast = high;
    this.count = 0; this.lowSum = 0; this.highSum = 0;
    this.ring[this.at] = value; this.at = (this.at + 1) % this.ring.length;
    if (this.filled < this.ring.length) this.filled++;
    if (++this.sinceSend >= this.sendEvery) {
      this.sinceSend = 0;
      const n = this.filled, copy = new Float32Array(n), start = (this.at - n + this.ring.length) % this.ring.length;
      for (let j = 0; j < n; j++) copy[j] = this.ring[(start + j) % this.ring.length];
      this.port.postMessage({ onsets: copy, rate: this.rate }, [copy.buffer]);
    }
  }
}

registerProcessor('dubdeck-beat', DubDeckBeat);
