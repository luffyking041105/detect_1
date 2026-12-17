# Downloads the source video and cuts the 60 s, 1280x720, 10 FPS clip.
# source: https://www.youtube.com/watch?v=HDu_TwoOM5I (madkeen2, 2014, 25 FPS)
# 175-235 s is the part where the drone holds still.
import argparse
import os
import subprocess
import sys

import imageio_ffmpeg

URL = "https://www.youtube.com/watch?v=HDu_TwoOM5I"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw/saigon_src.mp4")
    ap.add_argument("--out", default="data/saigon_10fps.mp4")
    ap.add_argument("--start", type=float, default=175)
    ap.add_argument("--duration", type=float, default=60)
    args = ap.parse_args()

    if not os.path.exists(args.src):
        os.makedirs(os.path.dirname(args.src), exist_ok=True)
        print("downloading", URL)
        subprocess.run([sys.executable, "-m", "yt_dlp", "-f", "bv*[height=720][ext=mp4]", "-o", args.src, URL], check=True)

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    # 25 -> 10 FPS: gaps alternate 80/120 ms, tracker assumes 100 ms (small error)
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-ss", str(args.start), "-t", str(args.duration),
           "-i", args.src, "-vf", "fps=10,scale=1280:720", "-an",
           "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", args.out]
    subprocess.run(cmd, check=True)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
