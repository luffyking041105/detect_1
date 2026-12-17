# Manual ID audit

`python audit.py --n 30 --seed 0` -> 30 random moving tracks that last at least
2 s (432 candidates). For each one 8 crops spread over its life. I went through
the rows by eye and marked a track as a switch if the bike/rider in the box
clearly changes (colour of helmet/shirt/bike, or a different shape) at some point.
At ~16 px a lot of riders look alike, so "unclear" is a real category, not me
being lazy.

| sheet | track | verdict | note |
|---|---|---|---|
| 00 | #2    | unclear | power-line shadow over it at the start, colour changes but could be lighting |
| 00 | #9    | switch  | white bike -> dark rider between f29 and f42. Checked frame by frame: detector misses the white bike for 2 frames, track coasts and picks up a rider crossing from the left |
| 00 | #32   | ok | |
| 00 | #35   | ok | starts in tree shadow, then in the sun - looks different but same path |
| 00 | #81   | ok | |
| 00 | #307  | ok | |
| 00 | #470  | switch  | red/white bike -> dark rider around f122-f135 |
| 00 | #490  | ok | shadow -> sun again |
| 00 | #513  | ok | |
| 00 | #697  | unclear | two middle crops look lighter than the rest |
| 01 | #830  | switch  | last crop (f325) is on a different, dark object |
| 01 | #833  | ok | |
| 01 | #927  | unclear | first two crops lighter |
| 01 | #952  | switch  | dark -> white -> dark, at least two switches |
| 01 | #962  | ok | |
| 01 | #1004 | switch  | dark rider -> white rider between f286 and f310 |
| 01 | #1022 | unclear | |
| 01 | #1046 | unclear | sits inside the dense waiting queue for most of its life, can't tell bikes apart |
| 01 | #1059 | switch  | white -> red -> white |
| 01 | #1127 | ok | |
| 02 | #1193 | ok | |
| 02 | #1250 | ok | |
| 02 | #1309 | unclear | |
| 02 | #1356 | ok | |
| 02 | #1385 | ok | |
| 02 | #1391 | ok | |
| 02 | #1451 | ok | |
| 02 | #1493 | switch  | white bike in a dense stream, last crop is a dark rider |
| 02 | #1538 | ok | |
| 02 | #1556 | unclear | ends in the dense queue |

**Total: 16 ok, 7 with at least one visible switch, 7 unclear.**

So roughly 1 in 4 tracks has an ID switch somewhere in its (median 12 s) life,
and it could be as bad as 1 in 2 if all the unclear ones are switches.
Almost all the switches I could see happen in dense streams or right after the
detector drops the bike for a frame or two.
