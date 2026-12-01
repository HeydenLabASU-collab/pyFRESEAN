# HEWL coarse-grain benchmark

Wall-clock coarse-graining of the HEWL protein trajectory (5000 frames)
against worker count, plus one FRESEAN COARSE (`fresean coarse`) run.

Spectral analysis is not timed. That sweep stays in `bench/hewl/`.

## Layout

```
bench/hewl_cg/
├── benchmark.py         # one pyfresean worker count, or --mode c
├── collect_results.py   # table and plots
├── submit.sh
└── results/             # gitignored except this README
    ├── py/chunk_*/nworkers_*/
    ├── c_cg/            # fresean coarse (no gmx trjconv)
    └── plots/
```

pyfresean times `cg_universe` in memory. The all-atom files are copied to
local scratch first, and that copy is outside the timer. Each py job sets
`parallel={"frame_mapping": {"n_workers": N, "chunk": K}}`. The sweep
runs chunks 64 and 512 at worker counts 1, 2, 4, 8, 16, 32, and 48.
FRESEAN COARSE is one 1-core job. The plot's dashed line is its
`bench_t_coarse` step (not `mtop` or `trjconv`).

## Prerequisites

- HEWL data: `pyfresean/tests/data/fresean_c_ref/hewl_solution_303K/`
- `fresean` on PATH for the C job (`FRESEAN_BIN` overrides it)
- `pip install -e .` from the pyfresean root

## Run

```bash
bash bench/hewl_cg/submit.sh all
```

`py` submits the worker sweep for chunk 64 and chunk 512. `c` submits
only FRESEAN COARSE.

## Plot

```bash
python bench/hewl_cg/collect_results.py --plot
```

Plots under `results/plots/`:

- `wall_vs_workers.png` — both chunks and the FRESEAN COARSE line
- `speedup.png` — time at 1 worker divided by time at N, per chunk
- `breakdown.png` — frame processing for both chunks
