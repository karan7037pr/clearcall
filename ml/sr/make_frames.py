"""Simulate ClearCall's weak-network video on standard video-conference clips.

For each clip:
  gt/        640x480 reference frames (what the camera saw), 15 fps
  {codec}_240/  sent at 320x240 @ BITRATE, decoded (input to the upscalers)
  {codec}_480/  sent at 640x480 @ the same bitrate, decoded (no-AI baseline)

Codecs: vp8 (browsers / libwebrtc software) and h264 (phone hardware encoders).
Settings follow a real-time call: CBR, no lookahead, one keyframe at start.

Run: .venv/bin/python -m sr.make_frames
"""
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parent.parent
CLIPS = ROOT / 'third_party' / 'clips'
OUT = ROOT / 'results' / 'sr' / 'data'
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FPS = 15
BITRATE = '150k'  # QUALITY_PRESETS.weak in the app

CODECS = {
    'vp8': ['-c:v', 'libvpx', '-deadline', 'realtime', '-cpu-used', '8', '-lag-in-frames', '0',
            '-error-resilient', '1', '-auto-alt-ref', '0', '-g', '9999',
            '-b:v', BITRATE, '-minrate', BITRATE, '-maxrate', BITRATE, '-bufsize', BITRATE],
    'h264': ['-c:v', 'libx264', '-preset', 'veryfast', '-tune', 'zerolatency', '-profile:v', 'baseline',
             '-g', '9999', '-b:v', BITRATE, '-maxrate', BITRATE, '-bufsize', BITRATE,
             '-x264-params', 'nal-hrd=cbr'],
}
EXT = {'vp8': 'webm', 'h264': 'mp4'}


def ff(*args):
    subprocess.run([FFMPEG, '-hide_banner', '-loglevel', 'error', '-y', *args], check=True)


def main():
    summary = {}
    for src in sorted(CLIPS.glob('*.y4m.part')):
        name = src.name.split('.')[0]
        d = OUT / name
        (d / 'gt').mkdir(parents=True, exist_ok=True)
        # 16:9 720p -> centre 4:3 crop -> 640x480, 60 fps -> 15 fps
        ff('-f', 'yuv4mpegpipe', '-i', str(src),
           '-vf', f'fps={FPS},crop=960:720,scale=640:480:flags=area', '-pix_fmt', 'rgb24',
           str(d / 'gt' / '%03d.png'))
        n = len(list((d / 'gt').glob('*.png')))
        summary[name] = {'frames': n}
        for codec, opts in CODECS.items():
            for w, h in ((320, 240), (640, 480)):
                tag = f'{codec}_{h}'
                (d / tag).mkdir(exist_ok=True)
                video = d / f'{tag}.{EXT[codec]}'
                ff('-framerate', str(FPS), '-i', str(d / 'gt' / '%03d.png'),
                   '-vf', f'scale={w}:{h}:flags=area', '-pix_fmt', 'yuv420p', *opts, str(video))
                ff('-i', str(video), '-pix_fmt', 'rgb24', str(d / tag / '%03d.png'))
                kbps = video.stat().st_size * 8 / 1000 / (n / FPS)
                summary[name][tag] = round(kbps)
                print(f'{name:15s} {tag:9s} {kbps:6.0f} kbps')
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
