"""A 12 second test track made with ffmpeg: a kick every half second (120 BPM), a beep on each bar, in stereo."""

import subprocess
import sys


def make(path: str, seconds: int = 12) -> str:
    left = "0.6*sin(2*PI*(52*t+6*(1-exp(-30*mod(t,0.5)))))*exp(-9*mod(t,0.5))+0.12*sin(2*PI*660*t)*lt(mod(t,2),0.08)"
    right = "0.6*sin(2*PI*(52*t+6*(1-exp(-30*mod(t,0.5)))))*exp(-9*mod(t,0.5))+0.12*sin(2*PI*990*t)*lt(mod(t+1,2),0.08)"
    codec = ["-c:a", "libopus", "-b:a", "96k"] if path.endswith(".webm") else ["-c:a", "libmp3lame", "-b:a", "128k"] if path.endswith(".mp3") else []
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"aevalsrc='{left}|{right}':d={seconds}:s=48000", *codec, path], check=True)
    return path


if __name__ == "__main__":
    print(make(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12))
