# Tracing quality details

Structural scores from the autoresearch stress gate: clean renders of the
reference font are traced and compared against the reference UFO outlines
(point count and placement, line/curve structure, H/V handles, matched
reference points). Updated 2026-06-10.

Regenerate any row with:

```bash
./render-specimen.sh --no-build --no-open --text "o" -w /tmp/sweep-o
grep stress_ /tmp/sweep-o/structural_summary.txt
```

## Per-glyph structure comparison

| Glyph | Score | Structure (trace vs reference) | Matched ref points |
|-------|-------|-------------------------------|--------------------|
| o | 1.000 | 8c+0l vs 8c+0l | 8/8 |
| O | 1.000 | 8c+0l vs 8c+0l | 8/8 |
| w | 0.993 | 1c+27l vs 0c+28l | 28/28 |
| v | 0.984 | 0c+15l vs 0c+16l | 16/16 |
| q | 0.975 | 8c+11l vs 8c+11l | 19/19 |
| a | 0.968 | 13c+14l vs 12c+15l | 26/27 |
| c | 0.963 | 8c+8l vs 8c+8l | 16/16 |
| e | 0.954 | 8c+9l vs 8c+10l | 17/18 |
| g | 0.950 | 12c+11l vs 12c+12l | 23/24 |
| G | 0.950 | 11c+15l vs 8c+18l | 26/26 |
| 3 | 0.946 | 14c+12l vs 12c+14l | 25/26 |
| s | 0.943 | 13c+10l vs 12c+10l | 19/22 |
| d | 0.939 | 10c+9l vs 8c+11l | 19/19 |
| p | 0.939 | 10c+9l vs 8c+11l | 19/19 |
| u | 0.936 | 5c+14l vs 4c+15l | 18/19 |
| R | 0.933 | 8c+19l vs 6c+20l | 24/26 |
| b | 0.925 | 11c+9l vs 8c+11l | 19/19 |
| B | 0.915 | 10c+15l vs 8c+16l | 21/24 |
| 0 | 0.915 | 8c+1l vs 8c+0l | 7/8 |
| Q | 0.913 | 13c+11l vs 10c+14l | 24/24 |
| C | 0.908 | 10c+8l vs 8c+8l | 16/16 |
| n | 0.906 | 5c+15l vs 4c+15l | 15/19 |
| 8 | 0.905 | 20c+0l vs 16c+2l | 18/18 |
| m | 0.891 | 12c+18l vs 8c+21l | 26/29 |
