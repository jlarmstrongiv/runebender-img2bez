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

Full basic Latin set, raster-loss refinement enabled (the default).

| Glyph | Score | Structure (trace vs reference) | Matched ref points |
|-------|-------|-------------------------------|--------------------|
| 1 | 1.000 | 1c+13l vs 1c+13l | 14/14 |
| E | 1.000 | 0c+24l vs 0c+24l | 24/24 |
| F | 1.000 | 0c+20l vs 0c+20l | 20/20 |
| H | 1.000 | 0c+24l vs 0c+24l | 24/24 |
| I | 1.000 | 0c+8l vs 0c+8l | 8/8 |
| L | 1.000 | 0c+12l vs 0c+12l | 12/12 |
| O | 1.000 | 8c+0l vs 8c+0l | 8/8 |
| T | 1.000 | 0c+16l vs 0c+16l | 16/16 |
| i | 1.000 | 0c+16l vs 0c+16l | 16/16 |
| o | 1.000 | 8c+0l vs 8c+0l | 8/8 |
| A | 0.990 | 0c+23l vs 0c+24l | 24/24 |
| j | 0.987 | 2c+18l vs 2c+18l | 19/20 |
| P | 0.986 | 4c+14l vs 4c+14l | 17/18 |
| V | 0.984 | 0c+15l vs 0c+16l | 16/16 |
| f | 0.984 | 3c+25l vs 2c+26l | 27/28 |
| v | 0.984 | 0c+15l vs 0c+16l | 16/16 |
| J | 0.982 | 4c+10l vs 4c+10l | 13/14 |
| t | 0.982 | 2c+26l vs 2c+26l | 26/28 |
| w | 0.982 | 0c+27l vs 0c+28l | 27/28 |
| 4 | 0.981 | 0c+24l vs 0c+26l | 26/26 |
| x | 0.981 | 0c+25l vs 0c+26l | 25/26 |
| s | 0.977 | 12c+10l vs 12c+10l | 20/22 |
| q | 0.975 | 8c+11l vs 8c+11l | 19/19 |
| z | 0.972 | 0c+16l vs 0c+18l | 18/18 |
| M | 0.971 | 0c+23l vs 0c+26l | 26/26 |
| a | 0.968 | 13c+14l vs 12c+15l | 26/27 |
| K | 0.967 | 0c+20l vs 0c+23l | 23/23 |
| k | 0.967 | 0c+20l vs 0c+23l | 23/23 |
| U | 0.964 | 4c+10l vs 4c+10l | 12/14 |
| c | 0.963 | 8c+8l vs 8c+8l | 16/16 |
| X | 0.958 | 0c+20l vs 0c+24l | 24/24 |
| Y | 0.958 | 0c+16l vs 0c+18l | 17/18 |
| W | 0.955 | 0c+24l vs 0c+28l | 27/28 |
| e | 0.954 | 8c+9l vs 8c+10l | 17/18 |
| Z | 0.950 | 0c+18l vs 0c+20l | 18/20 |
| g | 0.950 | 12c+11l vs 12c+12l | 23/24 |
| 9 | 0.949 | 13c+3l vs 12c+5l | 17/17 |
| 3 | 0.946 | 14c+12l vs 12c+14l | 25/26 |
| D | 0.946 | 4c+10l vs 4c+10l | 11/14 |
| C | 0.945 | 9c+8l vs 8c+8l | 16/16 |
| 6 | 0.944 | 13c+5l vs 12c+5l | 16/17 |
| G | 0.942 | 10c+15l vs 8c+18l | 26/26 |
| p | 0.941 | 11c+8l vs 8c+11l | 19/19 |
| b | 0.939 | 10c+9l vs 8c+11l | 19/19 |
| d | 0.939 | 10c+9l vs 8c+11l | 19/19 |
| h | 0.936 | 5c+14l vs 4c+15l | 18/19 |
| u | 0.936 | 5c+14l vs 4c+15l | 18/19 |
| 5 | 0.934 | 9c+14l vs 8c+16l | 24/24 |
| l | 0.934 | 2c+9l vs 2c+10l | 10/12 |
| R | 0.933 | 8c+19l vs 6c+20l | 24/26 |
| n | 0.932 | 6c+13l vs 4c+15l | 18/19 |
| Q | 0.927 | 12c+11l vs 10c+14l | 24/24 |
| S | 0.927 | 12c+10l vs 12c+8l | 19/20 |
| N | 0.925 | 0c+16l vs 0c+20l | 18/20 |
| 0 | 0.915 | 8c+1l vs 8c+0l | 7/8 |
| B | 0.915 | 10c+15l vs 8c+16l | 21/24 |
| 2 | 0.912 | 9c+11l vs 8c+11l | 18/19 |
| r | 0.912 | 4c+13l vs 2c+15l | 16/17 |
| 8 | 0.905 | 20c+0l vs 16c+2l | 18/18 |
| m | 0.891 | 12c+18l vs 8c+21l | 26/29 |
| 7 | 0.852 | 3c+12l vs 2c+11l | 13/13 |
| y | 0.841 | 2c+18l vs 2c+20l | 19/22 |
