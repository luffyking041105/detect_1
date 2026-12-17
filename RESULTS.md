# Results / evidence

Everything here is produced by the scripts in the repo and backs up the README.
No ground-truth IDs exist for this clip, so tracking quality is measured with
proxies plus a manual audit.

## Detector comparison (`compare_detectors.py`)

`compare_detectors.py`, 20 frames, two-wheeler detections per frame:

| setup | conf ≥ 0.10 | conf ≥ 0.35 |
|---|---|---|
| COCO YOLO11s @1280 / @1920 | 0 / 0 | 0 / 0 |
| VisDrone YOLO11s @1280 | 60.0 | 9.2 |
| VisDrone YOLO11m @1280 | 80.8 | 25.3 |
| VisDrone YOLO11s @1920 | 77.5 | 34.5 |
| **VisDrone YOLO11m @1920 (used)** | **108.4** | **54.2** |
| VisDrone YOLO11m, 2×2 tiles | 125.0 | 72.6 |

## Tracker ablation (`evaluate.py`, log in `outputs/eval_log.txt`)

| variant | moving IDs | median life (s) | re-births | swaps / 1k steps | held ≥ 3 s |
|---|---|---|---|---|---|
| **full** | 474 | 12.3 | 5 | 7.09 | 16 |
| no camera-motion comp. | 478 | 12.5 | 3 | 7.48 | 15 |
| plain Mahalanobis (no log\|S\|) | 475 | 12.3 | 5 | 7.18 | 15 |
| no low-conf pass | 481 | 7.8 | 12 | 2.43 | 12 |
| no colour term | 469 | 12.2 | 2 | 7.85 | 16 |
| hard colour gate instead of cap | 486 | 11.7 | 12 | 6.60 | 10 |
| no sustained-motion check | 474 | 12.3 | 5 | 7.09 | 9 |
| IoU cost (SORT-style) | 569 | 7.7 | 18 | 3.43 | 7 |

*Re-births*: a track dies inside the image and a new one starts within 1 s where it
should have been (fragmentation). *Swaps*: the velocity changes by > 2.5 px/frame within
0.3 s (> 8 m/s², which a motorbike can't do), so the track probably jumped to
another bike. *Held ≥ 3 s*: confirmed but stationary for at least 3 s before getting
a public ID, i.e. bikes waiting at the light that we correctly didn't count as
moving yet. I checked 12 flagged events by eye: about 5 were real swaps, 4 were
not (box jitter in shade, a bike pulling away), and 3 were unclear. So the swap metric
is noisy, and its differences of under ~1 per 1k steps between rows mean nothing. The
IoU and no-low-pass variants score fewer "swaps" only because their tracks break
up first (median life 7.7 s vs 12.3 s).

What the table honestly says: the low-confidence pass and the likelihood cost
matter most (IoU and no-low-pass both cut median track life by ~37% and have 2.4–3.6×
the re-births). The sustained-motion check matters for the stationary rule. Without it,
7 of the 16 bikes waiting at the light get a "moving" ID early, just from box jitter.
Camera-motion compensation, the log|S| term and the colour term make no
difference I can measure *on this steady minute*; the colour term's swap
improvement (7.85 → 7.09) is within the noise. I kept them because they are cheap
and guard against things this clip barely has (drone drift, long coasting).
A hard colour gate was clearly worse: it broke tracks every time a bike rode into
shade (6× the re-births), which is why the colour term is only a capped cost.

**Lower frame rates** (same detections, every 2nd or 3rd frame, KF noise rescaled):
the median track life of my tracker goes 12.3 → 9.7 → 7.9 s at 10 → 5 → 3.3 FPS,
with 5 / 4 / 2 re-births. The IoU baseline stays at 7.0–7.7 s with 17–18 re-births
at every rate.

**Manual audit** (`outputs/audit/`, 30 random tracks ≥ 2 s): 16 clean, **7 with at
least one visible ID switch**, 7 I couldn't judge at this resolution. That's
roughly 1 in 4 tracks over a median 12 s life. Stationary handling: 16 tracks
were held for ≥ 3 s without a public ID (up to ~10 s) while waiting at the light,
and got their ID when they pulled away. 9 confirmed tracks never moved and never
got one. This clip has no long-parked bike the detector picks up (parked bikes
sit in deep shade), so the stationary rule is mostly tested on waiting traffic.

## Throughput (`benchmark.py`, `track.py`)

Hardware: laptop, Intel Core i5-13450HX, 16 GB RAM, **NVIDIA RTX 3050 6 GB Laptop GPU**,
Windows 11, PyTorch 2.6 + CUDA 12.4, FP16. Per frame, `benchmark.py`, 200 frames:

| detector | detect | colour | CMC | track | total | FPS |
|---|---|---|---|---|---|---|
| **YOLO11m @1920 (default)** | 68.1 ms | 3.2 | 11.5 | 7.1 | 89.9 ms | **11.1** |
| YOLO11s @1920 | 34.6 ms | 2.2 | 11.6 | 4.7 | 53.1 ms | 18.8 |
| YOLO11m @1280 | 31.6 ms | 2.0 | 11.7 | 3.4 | 48.7 ms | 20.5 |
| YOLO11s @1280 | 16.4 ms | 1.4 | 11.3 | 2.0 | 31.1 ms | 32.2 |

I ran it twice back to back and the totals differed by under 1%. The table times each stage
in turn, one after another.

**Full clip, end to end** (`track.py`, 600 frames, decode → detect → track → draw →
H.264 encode, wall clock, `outputs/timing.json`):

| mode | end-to-end FPS |
|---|---|
| `--sequential` (every stage one after another) | 10.0 |
| **pipelined (default)** | **13.2** |

The pipeline has three threads: decode, detect (with camera-motion estimation on a CPU
thread at the same time; it only needs the previous frame's boxes), and colour + tracker +
drawing for the previous frame. The tracker still gets frames strictly in order, so
`tracks.txt` is byte-identical between the two modes (checked with `cmp`). Each stage
gets a bit slower when they share the CPU (detect+CMC 75 ms vs 68 + 12), but they overlap,
so throughput is set by the detector alone. The tracker itself (association + Kalman)
takes 2–7 ms for 56–125 boxes.
