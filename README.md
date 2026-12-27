# Sliding 15-Puzzle Blitz: Fastest Solver

[![make.fun bounty](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![rank](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/Joppy26/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/rank.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/leaderboard)
[![reward](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/Joppy26/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/reward.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)

Bounty: https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012

Exact minimum number of tile slides for each 4x4 sliding 15-puzzle board in
the input file, in pure Python 3.13 (standard library only).

Method: bucketed A* exact search. The heuristic is Manhattan distance plus
the maximum, over four disjoint 5-5-5 tile partitions, of additive
pattern-database deltas (blank-included group tables, stored nibble-packed
and LZMA-compressed in `table.txt`, reused under board symmetries). A board
is answered only when the goal state is popped from the lowest-f bucket, so
every answer is proven optimal by the search itself. Deterministic.

Run as `python3 -P -s main.py`: reads the only `.in` file in
`MAKEFUN_INPUT_DIR` (default `/input`) and writes the same basename `.out`
in `MAKEFUN_OUTPUT_DIR` (default `/output`). With no input file it reads
stdin and writes stdout.
