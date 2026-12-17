# Small two-wheeler detection & tracking (720p, 10 FPS)

YOLO11m (VisDrone weights) for detection, my own tracker in numpy/scipy (`tracker/`).
Annotated output: `outputs/tracked.mp4`. Full numbers and ablations: `RESULTS.md`.

How to set up and rerun everything is at the end of this file.

**Data.** "Saigon traffic from above an intersection", YouTube, madkeen2 (2014),
https://www.youtube.com/watch?v=HDu_TwoOM5I. 1280×720 at 25 FPS; I used 175–235 s,
the steadiest minute of drone footage, and resampled it to 10 FPS (600 frames). It
has crossing flows, bikes entering and leaving, tree shadows and power lines, and a
red-light queue of 50+ bikes. The 10 FPS clip I used is in the repo at
`data/saigon_10fps.mp4`; `prepare_clip.py` rebuilds it from the source if needed.

**Assumptions.** *Small* means the longer box side is < 40 px. That covers every
two-wheeler here (median 16 px, 95% under 20 px). *Moving* means ≥ 12 px net
displacement in 1 s (≈1.3 m/s) after camera-motion compensation, with both halves
of the second moving the same way. A track gets a public ID only after that, and
keeps it if the bike later stops. Bicycle and motor are merged into one class,
because at 16 px the model can't tell them apart. The frame gap is taken as 100 ms.

**Detection.** COCO models found **0** bikes here; from straight above a motorbike
doesn't look like COCO. I used `dronefreak/visdrone-yolo11m`, trained on
VisDrone (aerial, lots of tiny `motor` boxes; 48.0 mAP50 on its test split). For
small objects: running the 1280 px frame at **1920** (1.5× upscale) gave the
biggest gain (54 vs 25 confident boxes per frame), and I keep boxes down to
conf 0.10 and let the tracker decide. 2×2 tiling found ~15% more but doubled the
detector time, so I left it out.

**Tracker.** Bikes here move only ~3.5 px/frame, which is ~0.2 of their length. So the real
problems are 1–3 px box noise on 16 px objects, dense similar-looking bikes, and
boxes that drop out under shadow.
- *Motion model:* constant-velocity Kalman filter on the box centre; w/h are smoothed
  separately because at this size they are mostly noise. Each frame, the track states are
  warped by the camera motion (LK flow + RANSAC similarity).
- *Association cost:* Gaussian NLL `d²_Mahalanobis + log|S|`, gated at χ² 99%,
  plus a box-size term and a capped colour term (mean Lab of the box). I don't use
  IoU, because a 3 px error on a 16×10 box already costs 0.3–0.45 IoU. log|S| stops
  coasting tracks from stealing detections. Solved with the Hungarian algorithm (scipy).
- *Passes:* confirmed tracks vs confident boxes (≥ 0.35), then leftover confirmed
  tracks vs weak boxes (0.10–0.35), then tentative tracks. The two-threshold idea is
  from the ByteTrack paper; I wrote the code.
- *Birth/death:* born from an unmatched confident box; confirmed after 3 hits;
  a tentative track dies on its first miss; a confirmed track coasts up to 1 s and
  dies at once if it leaves the frame.

Against an IoU-cost version, median track life is 12.3 s vs 7.7 s and there are 5
vs 18 re-births. The weak-box pass matters about as much. In a manual check of 30
random tracks: **16 clean, 7 with a visible ID switch, 7 too small to judge**.

**Throughput.** Laptop, i5-13450HX, 16 GB, **RTX 3050 6 GB Laptop GPU**, FP16, YOLO11m @1920.
Per frame: detector 68 ms, camera motion 12, tracker 7, colour 3. Run one after
another, that's **10.0 FPS** end to end over the full 60 s clip (decode → detect →
track → draw → H.264 encode). To make it faster without changing any output,
`track.py` runs as a 3-stage pipeline: decoding is on its own thread, camera-motion
estimation (CPU) runs at the same time as GPU detection of the same frame (it only
needs the previous frame's boxes), and colour + tracking + drawing of frame *t*
overlap detection of frame *t+1*. Result: **13.2 FPS end to end** (+32%), and the
tracks are byte-identical to the sequential run (`--sequential` reproduces the old
order). Now the detector is the only thing that limits speed. YOLO11s @1920 runs at 18.8 FPS even
without the pipeline, with ~30% fewer boxes.

**Where it fails.**
1. *Red-light queue:* once bikes pack together the detector finds only a few of
   them, so tracks die and get new IDs when the queue moves off. That's a detector
   problem that the tracker can't fix.
2. *ID swaps in dense streams:* if a bike is missed for 1–2 frames, its track
   can take the neighbour that crosses into its spot (e.g. audit track #9).
3. *Shadows:* bikes under trees get low or no confidence; the change in brightness
   also breaks the colour cue (a hard colour gate made it 6× worse, so it's only a cost).
4. *Speed margin is modest:* ~30% headroom over 10 FPS with the pipeline. Tiling
   still wouldn't fit, and when another program used the GPU it dropped to 2–4 FPS.

**With another week:** first label ~60 s of IDs by hand, to get real IDF1/HOTA
instead of proxies. Then fine-tune the detector on this camera, especially the packed queue
and the shadows. For swaps, delay ID decisions by 2–3 frames and resolve
ambiguous matches over that window. Then TensorRT for speed.

## How to rerun the project

Tested on Windows 11, Python 3.12, CUDA 12.4. On Linux/macOS use `source .venv/bin/activate`.

```bash
git clone https://github.com/luffyking041105/detect_1.git && cd detect_1
python -m venv .venv && .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # CPU: drop --index-url
pip install -r requirements.txt
# weights/visdrone_yolo11{m,s}.pt are included (AGPL-3.0, from Hugging Face dronefreak/*);
# python download_weights.py fetches them again if needed
# yolo11s.pt (COCO, AGPL-3.0, Ultralytics) is included for compare_detectors.py
# data/saigon_10fps.mp4 is included; python prepare_clip.py rebuilds it from YouTube
python track.py              # -> outputs/tracked.mp4, tracks.txt (MOT), timing.json, dets.npz
```

Optional:

```bash
python track.py --sequential            # same output, no pipelining (old timing)
python track.py --device cpu --fp32     # CPU only: 0.9 FPS measured on the i5-13450HX
python track.py --show-static           # also draw stationary bikes in grey (no ID)
python track.py --video other.mp4       # any 720p 10 FPS clip
python evaluate.py    # proxy metrics, ablations, frame-rate test (uses the included outputs/dets.npz, no GPU needed)
python audit.py       # filmstrips of 30 random tracks -> outputs/audit/
python benchmark.py   # per-stage timing for 4 detector settings
python compare_detectors.py   # COCO vs VisDrone, 1280 vs 1920 vs tiles
```

`tracks.txt` is MOT format: `frame, id, x, y, w, h, score, -1, -1, -1` (frame 1-based).
Only moving two-wheelers get an ID.
