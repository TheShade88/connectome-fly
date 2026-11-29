# Figures

Short captions for using the figures outside the report. Numbers match `docs/technical-report.md`.

| File | What it shows | Caption you can use |
|---|---|---|
| `loop_diagram.png` | The loop: proposal, CalculiX analysis, taste, decision | A design is analysed, its member utilisation becomes sugar and any overload becomes bitter, and the fly's feeding neuron decides whether to keep it. |
| `taste_curve.png` | MN9 rate against sugar and against bitter input (female fly) | The fly's feeding neuron responds steeply to sugar between 30 and 80 Hz and is silenced by bitter. Designs are mapped onto the steep part. |
| `brain_firing.gif`, `brain_firing_still.png` | Every neuron that fires during one second of tasting, female brain, front view | Left: a compliant design; the taste region lights up and MN9 fires at 131 Hz. Right: the same design overstressed; bitter neurons fire and MN9 stays silent. |
| `brain_firing_malecns.gif`, `brain_firing_malecns_still.png` | The same for the male brain and nerve cord, top view | In the male fly the bitter input recruits about 5,800 neurons across brain and nerve cord; MN9 still stays silent. |
| `convergence.png` | Lightest passing jacket held against analyses used: fly, differential evolution, random search, resizing rule | All four fly searches reach the 339.3 t optimum; differential evolution needs about 1,800 analyses to come within 1 %. |
| `jacket_utilisation.png` | Member utilisation of the optimum jacket | The 339.3 t optimum, worst of four load cases. The lower legs (0.92) and the X-braces of bays 1 and 3 (0.87, 0.88) work hardest; the mud braces and the top bay sit at the smallest section. |
| `group_utilisation.png` | Utilisation of the seven member groups, optimum against an OC4-like sizing | Half the steel (339 t against 676 t), with every group working harder and none above the limit. |
| `global_optimum.png` | Left: every design analysed in CalculiX; right: all 642,272 lighter designs | No jacket lighter than 339.3 t passes. Every one of the 642,272 lighter designs fails, so 339.3 t is the global optimum of the model. |
| `ablation.png` | Success by judge (fly, formula judges, shuffled brain) and proposal type | Most of the efficiency comes from analysis-guided proposals; the veto is essential; a shuffled brain accepts everything. |
| `flywire_vs_malecns.png` | Design held per iteration, female and male fly, truss and jacket | Two brains from different animals lead the same search to the same optimum designs. |
| `truss_convergence_phase4.png` | Early truss comparison on a 50-analysis budget | The first fly runs against scipy and random search on the truss (Phase 4, before the analysis-guided proposals). |
| `b32r_model.png` | 3D model of the optimum design (B32R display copy, tube thickness), front and isometric | The 339.3 t optimum with transition piece, 68 m tower and NREL 5 MW rotor, in 50 m of water. |
| `b32r_deflection.png` | Deflected shape ×5, worst case for displacement (LC1 operating, 0°), side and isometric | Largest displacement 2.15 m, at the tower top; the tower and rotor dominate. |
| `b32r_deflection_jacket.png` | Jacket only, same load case, ×30, own colour scale | The jacket sways as a frame; 208 mm at the transition piece. |
| `b32r_stress.png` | Von Mises stress, worst case for stress (LC2 parked storm, 45°), B32R display model | Indicative only: the design checks use the U1 analysis (peak utilisation 0.92). |
| `jacket_utilisation_3d.png` | Real U1 member utilisation drawn on the 3D tubes, banded yellow-orange-red scale | Every member's utilisation in the worst load case; the lower legs and bay 1 and 3 braces work hardest. |
| `fly_and_jacket.png` | 3D fruit fly in isometric view in front of the jacket model, coloured by utilisation | Header image for posts. Fly: NeuroMechFly body (Lobato-Rios et al. 2022; Wang-Chen et al. 2024; FlyGym, Apache-2.0) in its neutral standing pose. |
| `fly_and_jacket_cartoon.png` | Cartoon-style 3D fruit fly in isometric view in front of the jacket model | Alternative header image. The fly is built in code from smooth shapes (no third-party assets). |
| `fly_and_jacket_2d_illustration.png` | Earlier version with a fly drawn in code (2D illustration) | Kept as an alternative. |
