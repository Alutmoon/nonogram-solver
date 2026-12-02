# Nonogram solver — make.fun nonogram-solver-01-run-20261202

One program, `main.ts`, that answers a set of 10 nonogram puzzles
(`i001`–`i010`, `puzzle.txt` under `/input/<id>/`) by writing a grid
that satisfies every row and column clue to `/output/<id>/solution.txt`
(`#` filled, `.` empty, one line per row).

## How it works

1. **Exact line solving.** For one line, two dynamic programs over the
   block placements decide for every cell whether it can be filled and
   whether it can be empty in some placement that agrees with the known
   cells. Cells that cannot be filled are empty, cells that cannot be
   empty are filled. Lines are re-solved whenever a crossing cell
   changes, until a fixpoint or a contradiction.
2. **Belief propagation.** Each line is also a factor over its cells. A
   weighted log-space forward/backward DP over a line, fed with the
   log-odds messages the crossing lines sent into each cell, computes
   that line's marginal log-odds per cell; the message the line sends
   back to a cell is its marginal minus the message that cell sent in
   (the cavity), damped and clamped, swept in fixed row-major order.
   BP only guides: every cell it suggests is confirmed by exact line
   solving and propagation, and a wrong suggestion is undone by
   backtracking, so BP can never corrupt a valid grid. A finished grid
   is verified against every clue before it is returned (propagation
   skips fully-known lines without re-checking them, so this check is
   what stops a branch that fills a line's last cell wrongly).
3. **Search.** When propagation stalls, the solver branches on one
   cell: the unknown cell with the most biased BP belief (decimation),
   most likely value first, with BP re-run every 8 depths and
   warm-started from the parent node's messages. A failed branch is
   undone by backtracking exactly as in v1.
4. **Probing.** At shallow depths, every unknown cell is tried both ways
   with propagation; a value that contradicts forces the other value.
   Probing is bounded by its own work cap per call.
5. **Budgets by work, not by clock.** All budgets are counted in DP
   passes over one line (a weighted BP line DP costs 4 units), so two
   executions write identical bytes. If a budget is exhausted on an
   instance, the entry falls back to a best-effort completion of the
   propagated grid instead of crashing or leaving the instance
   unanswered.

## Result

Practice set: **900,000** (9/10 — i001–i007, i009, i010 solved;
i008 unsolved). v1 scored 600,000 on the same set.

## Run it

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Node 22, no dependencies, no network, no wall clock.

## License

MIT — see `LICENSE`.
