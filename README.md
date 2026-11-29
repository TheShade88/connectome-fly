# connectome-fly: a fruit-fly feeding circuit as the judge in structural sizing

I used a simulated fly brain to optimise an indeterminate structure

![The loop: CalculiX analyses a design, utilisation goes to the fly's sugar neurons and overstress to its bitter neurons, and the firing rate of MN9 decides whether the design is kept](docs/figures/loop_diagram.png)

| Number | What it counts |
|---|---|
| 642,272 | jacket designs lighter than 339.3 t, all analysed; every one fails, so 339.3 t is the global optimum of the model |
| 8 of 8 | fly searches on the jacket that ended on that optimum, with no overstressed design ever accepted |
| 9 to 69 | finite-element analyses the four main fly searches needed to come within 1 % of it; differential evolution needed 1,796 |
| 0 Hz | MN9 response for every input once the connectome's wiring is shuffled |

## Why I tried this

In 2024 the FlyWire consortium published the complete wiring diagram of an adult fruit-fly brain, and Shiu et al. showed that a simple electrical model built from it behaves like a fly. Sugar makes MN9, the motor neuron that extends the feeding tube, fire hard, and bitter makes it go quiet. Structural sizing turns on a similar choice: use the steel fully, but never overload a member. Engineering methods write that preference down as a formula. I wanted to know whether the evolved circuit could take the formula's place, and what exactly it contributes if it can.

## How it works

- The brain is used as published: the leaky integrate-and-fire model of Shiu et al. (2024) on FlyWire release 783 (139,248 neurons, 2.7 million connections), run with [flypoke](https://github.com/vshapenko/flypoke). No parameter is fitted, so any behaviour comes from the wiring.
- Utilisation becomes taste. Each member group's utilisation is a firing rate for the sugar-sensing neurons, and any overstress is a firing rate for the bitter-sensing neurons. For the jacket, the sugar band sits on the steep part of the fly's response, measured over five seeds before the search.
- The fly never sees mass. The score is the MN9 rate summed over the groups. A lighter design wins only because its steel is worked harder.
- Plain code proposes and the fly decides. A multi-start greedy search proposes a neighbouring design using the analysis results, and the fly keeps it if it scores at least as well. Most of the efficiency comes from these proposals, and the ablation measures how much.
- Every result is checked by another route: CalculiX against an independent numpy frame solver, the U1 beam element against hand calculations, and the optimum claim against an exhaustive check of every lighter design.

## Evidence

On a 16-bar indeterminate truss with 4,096 possible designs, the search found the global optimum (96.9 kg) from three of four starts. On an OC4-type offshore wind-turbine jacket in CalculiX, with seven member groups and 2,097,152 possible designs, all eight searches ended on the 339.3 t design that differential evolution and a stress-ratio resizing rule also found. A second brain, the male fly MaleCNS v1.0, reached the same designs on both structures.

![The four fly searches on the jacket reach 339 t within 1 % after 9 to 69 CalculiX analyses; the resize loop takes 3, differential evolution about 1,800, and the best of 2,000 random designs is 378 t](docs/figures/convergence.png)

![Left: of 16,064 designs analysed in CalculiX, none lighter than 339.3 t passes. Right: all 642,272 lighter designs fail, the lowest with a utilisation of 1.02](docs/figures/global_optimum.png)

The full method, the failed attempts and every number are in [`docs/technical-report.md`](docs/technical-report.md). The male fly is described in [`docs/malecns.md`](docs/malecns.md).

## Limits

This is a demonstration and not an engineering tool. One evaluation of the fly takes about 10 s, while a stress-ratio resizing rule reaches the same jacket in three analyses. A few lines of code that copy the fly's response curve do about as well as the fly on the truss. The jacket is checked for static strength and stability only, with no fatigue, joint or dynamic checks. Section 5 of the report lists the rest.

## How to run it

1. Python 3.11 or later, then `uv sync` (or `pip install -e .`). This installs flypoke at the commit in `uv.lock`.
2. flypoke downloads the FlyWire release 783 data (about 0.9 GB) on first use. Set `FLYPOKE_DATA` to choose the folder (default `./data`).
3. Point `FLYFEA_CCX` at a CalculiX 2.22 `ccx` executable, or put `ccx` on your `PATH`. PrePoMax ships one as `Solver/ccx_dynamic.exe`.

The first check reproduces the published fly result:

```
uv run python scripts/smoke_test_fly.py
```

Output on my laptop (Windows 11, Python 3.11), about 2 minutes:

```
network loaded in 1.0 s: 139,248 neurons, 129 sugar, 65 bitter, MN9 idx [138940, 34417]
sugar only     : MN9 R= 150.0 Hz  L= 111.6 Hz  (66.7 s)
sugar + bitter : MN9 R=  14.4 Hz  L=   8.8 Hz  (52.2 s)
GATE: PASS
```

150.0 Hz and 14.4 Hz are the published result of Shiu et al. (2024), reproduced exactly.

| What | Script | Time |
|---|---|---|
| The published fly result | `scripts/smoke_test_fly.py` | 2 min |
| The fly's sugar response over 5 seeds | `scripts/measure_sugar_curve.py` | 5 min |
| Truss: CalculiX against the reference forces | `scripts/truss_check_calculix.py` | 5 s |
| U1 beam element against hand calculations | `scripts/u1_cantilever_check.py`, `scripts/u1_textbook_beams.py` | seconds |
| Jacket: build, equilibrium and load-path checks | `scripts/jacket_build_and_check.py` | 1 min |
| Jacket: CalculiX against the independent numpy frame | `scripts/jacket_crosscheck.py` | 5 min |
| Jacket: reference optimisers | `scripts/jacket_baselines.py all` | 30 to 40 min |
| Taste-mapping check with real pokes | `scripts/jacket_taste_check.py` | 6 min |
| The fly sizes the structure | `scripts/fly_search.py truss\|jacket guided\|blind [iters]` | truss 30 min, jacket about 1 h per 40 iterations |
| Ablation with other judges | `scripts/ablation.py truss\|jacket 80 A2,A3,A4,A5` | truss seconds, jacket 30 to 60 min |
| Ablation with judges shaped like the male fly | `scripts/ablation.py truss\|jacket 80 M2,M3` | truss seconds, jacket 15 min |
| Shuffled-connectome control | `scripts/shuffled_connectome.py` | 10 min |
| Jacket: fast exact solver against frame3d and CalculiX | `scripts/jacket_fast_check.py` | 5 min |
| Jacket: check every design lighter than 339.3 t | `scripts/jacket_optimum_enumerate.py`, then `scripts/jacket_optimum_confirm.py` | about 40 min, then 1 to 2 h in CalculiX |
| The male fly | `scripts/get_malecns_data.py`, then add `malecns` to a search, for example `scripts/fly_search.py jacket guided 40 3 malecns` | as above |
| Figures | `scripts/plot_*.py`, `scripts/export_models.py`, `scripts/brain_visual.py simulate\|render [malecns]` | |

Seeds are fixed in each script, and every fly poke is logged with its seed, so the logged runs can be replayed exactly. [`docs/brain3d.html`](docs/brain3d.html) shows both brains in 3D during a compliant and an overstressed poke; it needs an internet connection to load three.js.

## Repo map

```
flyfea/
  brain/      fly.py (FlyJudge: one poke drives the taste neurons and reads MN9), pool.py (parallel pokes),
              taste.py (utilisation to sugar and bitter), malecns.py (the male brain, optional)
  fea/        truss.py, ccx_truss.py (2D truss, numpy and CalculiX), jacket.py (geometry, groups, catalogues, mesh),
              jacket_loads.py (Morison waves, current, wind, rotor), ccx_jacket.py (CalculiX U1 beams, utilisation),
              frame3d.py (independent numpy frame solver), jacket_fast.py (fast exact solver for the optimum check),
              jacket_modal.py (natural frequency), jacket_eval.py (cached parallel analyses),
              ccx_jacket_b32r.py (standard pipe beams: rejected for analysis, kept for the record)
  optimise/   search.py (multi-start greedy search; guided or blind proposals; fly, surrogate, linear or constant judge)
models/       CalculiX decks: truss optimum and reference, jacket optimum (339.3 t) and OC4-like (676 t)
scripts/      the checks, searches, controls and figures in the table above
results/      CSVs behind every figure and table
logs/         every fly poke with its seed (fly_calls*.jsonl), every jacket analysis (jacket_solves*.jsonl), run logs
docs/         technical report, the male fly, figures
```

Failed attempts are kept with a `_failed` suffix rather than deleted.

## Credits and licence

The code is released under the MIT licence ([`LICENSE`](LICENSE)). It includes no third-party code or data; what it depends on, and the terms, are listed in [`THIRD_PARTY.md`](THIRD_PARTY.md). The FlyWire data are CC BY-NC 4.0, so results built on them are for non-commercial use. If you use the brain model, please cite FlyWire (Dorkenwald et al. 2024; Schlegel et al. 2024), Shiu et al. (2024) and, for the male fly, Berg, Beckett et al. (2026).

I am not a programmer by profession. AI assisted coding was used in development of this tool.
