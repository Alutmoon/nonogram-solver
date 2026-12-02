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
2. **Probing.** At shallow depths, every unknown cell is tried both ways
   with propagation; a value that contradicts forces the other value.
   Probing is bounded by its own work cap per call.
3. **Search.** When propagation stalls, the solver branches on the
   feasible placements of the most constrained undecided line (fewest
   placements, likelihood-ordered), or on a single cell when a line has
   too many placements to enumerate.
4. **Budgets by work, not by clock.** All budgets are counted in DP
   passes over one line, so two executions write identical bytes. If a
   budget is exhausted on an instance, the entry falls back to a
   best-effort completion of the propagated grid instead of crashing or
   leaving the instance unanswered.

## Run it

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Node 22, no dependencies, no network, no wall clock. See
`../BUILD-NOTES.md` for the kit digest, spec, and verification results.

## License

MIT — see `LICENSE`.
