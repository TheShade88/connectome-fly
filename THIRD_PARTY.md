# Third-party software and data

This repository contains only the code written for this project. It depends on, but does not include:

| Component | Use here | Licence / terms (verify before redistribution) |
|---|---|---|
| **flypoke** (github.com/vshapenko/flypoke) | runs the whole-brain leaky integrate-and-fire model; installed by `pyproject.toml` | MIT (per its LICENSE file) |
| **FlyWire connectome, release 783** (annotations + proofread connections, downloaded by flypoke on first use, ~0.9 GB) | the network that is simulated | **CC BY-NC 4.0 (non-commercial)**, per the FlyWire principles (flywire.ai/principles, checked 27 Nov 2026); cite Dorkenwald et al. 2024 and Schlegel et al. 2024 (*Nature*) |
| **MaleCNS connectome v1.0** (Janelia FlyEM, Cambridge / MRC LMB, Google Research; 3 files, ~565 MB, fetched by `scripts/get_malecns_data.py` from `gs://flyem-male-cns/v1.0/connectome-data/flat-connectome/`) | the male fly (optional, `connectome="malecns"`, see `docs/malecns.md`) | CC BY 4.0 per male-cns.janelia.org/download; cite Berg, Beckett et al. 2026 (*Cell*) |
| **Brain model** of Shiu et al. 2024 (*Nature*) | the LIF model and its parameters, as implemented in flypoke | cite Shiu et al. 2024 |
| **CalculiX** 2.22 (G. Dhondt) | finite-element solver, called as an external program | GPL (not distributed here) |
| **PrePoMax** (M. Borovinšek) | used only to view models | its own licence (not distributed here) |
| **NeuroMechFly body model** (FlyGym, github.com/NeLy-EPFL/flygym; meshes from micro-CT of a real fly) | only to render the fly in `docs/figures/fly_and_jacket.png`; the meshes are not included here | Apache-2.0 (FlyGym repository); cite Lobato-Rios et al. 2022 and Wang-Chen et al. 2024 (*Nature Methods*) |
| NREL 5 MW reference turbine, OC4/UpWind reference jacket | published reference data for turbine and jacket parameters | cite Jonkman et al. 2009; Vorpahl et al. 2011/2013; Häfele et al. 2018 |
