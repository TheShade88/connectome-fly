# A fruit-fly feeding circuit as the selection rule in discrete structural sizing

*Technical report, October 2026. The code, the finite-element models, the logs and every simulated neuron recording mentioned here are kept with the project's code.*

## Abstract

I took a whole-brain simulation of the adult fruit fly and used it as the only decision rule in a discrete sizing search for steel structures. The simulation is the leaky integrate-and-fire (LIF) model of Shiu et al. (2024), built from the FlyWire connectome: 139,248 neurons and 2.7 million connections, with no parameter fitted to individual neurons. For each member group of a candidate design I turned the finite-element utilisation into a firing rate for the fly's sugar-sensing neurons, and any overstress into a firing rate for its bitter-sensing neurons. The rate of the proboscis motor neuron MN9, summed over the groups, is the design's score. A greedy search keeps a proposed design whenever it scores at least as well as the current one. The fly is never shown mass.

On a 16-bar indeterminate truss with 4,096 possible designs, the search found the global optimum (96.9 kg) from three of four starting designs. On an OC4-type offshore wind-turbine jacket with seven member groups and about two million possible designs, all four searches ended on a 339.3 t design, the same one that differential evolution and a stress-ratio resizing rule had found. They came within 1 % of it after 9 to 69 finite-element analyses; differential evolution needed 1,796. Four more searches from random starting designs also ended on it, so all eight did within 80 iterations; the male-fly searches of Section 3.4 reached it from all eight of the same starting designs and held it at the end in seven. No design with an overstressed member was ever accepted. I then checked every one of the 642,272 possible designs lighter than 339.3 t and found that all of them fail, so 339.3 t is the global optimum of this jacket model.

The controls are as informative as the main result. Shuffling the connectome while keeping every neuron's number of connections silences MN9 completely, so the behaviour depends on the actual wiring. Most of the search's efficiency, however, comes from proposals that use the finite-element results, and a few lines of code that reproduce the fly's measured response curve do about as well as the fly on the truss. Repeating the whole study with a second, independently reconstructed brain, the male central nervous system MaleCNS v1.0, gave the same optimum designs on both structures. My reading is that the fly supplies a fixed, evolved preference that saturates with reward and has a hard veto. It is a curiosity with measurable properties, and it is not a faster optimiser than standard methods.

## 1. Introduction

In 2024 the FlyWire consortium published the complete synaptic wiring diagram of an adult *Drosophila melanogaster* brain (Dorkenwald et al. 2024; Schlegel et al. 2024). Alongside it, Shiu et al. (2024) showed that a simple LIF model built directly from that diagram reproduces several of the fly's sensorimotor behaviours. The clearest of these is the decision to feed. Activating the sugar-sensing gustatory receptor neurons (GRNs) excites MN9, the motor neuron that extends the proboscis, and activating the bitter-sensing GRNs at the same time suppresses it. The circuit makes an eat-or-reject decision from two inputs, and nobody tuned it to do so.

Structural sizing turns on a similar decision. Of two candidate designs, an engineer prefers the one whose members are used more fully, as long as no member exceeds its design resistance. Engineering methods write this preference down explicitly, for example as a penalised mass objective or a fully-stressed-design update. I wanted to know whether the evolved feeding circuit, used unchanged, could serve as that preference, and if so, what exactly it contributes.

This is a demonstration and not a proposal for a practical optimiser. One evaluation of the fly costs about 10 s of CPU time, where a conventional method evaluates the same preference in microseconds. What interested me is that a biological decision circuit can be treated like any other component: measured, characterised and taken apart.

## 2. Methods

### 2.1 The brain model

I used the `flypoke` implementation of the Shiu et al. model on FlyWire release 783, which contains the 139,248 proofread neurons. Connections with fewer than five synapses are dropped, which leaves 2,700,429 directed connections. The weight of a connection is its synapse count, with a sign set by the presynaptic neuron's predicted neurotransmitter: GABA and glutamate are inhibitory and everything else is excitatory. Every neuron is the same current-based LIF unit with the published parameters (Table 1). The model has no plasticity and no fitted parameters.

*Table 1. Neuron model parameters (Shiu et al. 2024).*

| Parameter | Value |
|---|---|
| resting and reset potential | −52 mV |
| threshold | −45 mV |
| membrane time constant | 20 ms |
| synaptic time constant | 5 ms |
| refractory period | 2.2 ms |
| synaptic delay | 1.8 ms |
| weight per synapse | 0.275 mV |
| time step | 0.1 ms |

I call one evaluation a "poke". A poke drives a chosen set of GRNs with independent Poisson spike trains at a chosen rate for one second of simulated time and records the firing rate of MN9 in the right hemisphere (FlyWire root 720575940660219265). The input populations are the 129 neurons annotated as sugar/water GRNs and the 65 annotated as bitter GRNs. The random seed fixes the Poisson input, so a poke is deterministic for a given input and seed. Repeated requests are answered from a cache, and every poke is logged with its seed. A poke takes 10 to 14 s on a six-core laptop; running three worker processes gave only 1.7 times the throughput, because the simulation is limited by memory bandwidth.

Before using the model I checked that it reproduces the published result. It does, exactly: sugar at 150 Hz gives MN9 150.0 Hz, and adding bitter at 150 Hz brings it down to 14.4 Hz.

### 2.2 Measuring the response before relying on it

A first sweep with a single seed suggested a convenient picture. MN9 is silent below about 25 Hz of sugar input, rises steeply to about 100 Hz at 50 Hz of input, and saturates near 150 to 160 Hz. With sugar held at 150 Hz, bitter input suppresses MN9 gradually, from 146 Hz with no bitter to 14 Hz at 150 Hz of bitter and 0 to 1 Hz at 175 to 200 Hz. The trial-to-trial noise was about ±4 to 7 Hz.

That picture turned out to be too optimistic at the top of the sugar range, and the difference mattered later. I measured the sugar response again with five seeds, from 30 to 130 Hz in 10 Hz steps, and looked at the gain per 10 Hz step divided by its standard deviation over paired seeds. Between 30 and 50 Hz this ratio is 2.5 to 2.8. Above 80 Hz it falls to between 0.2 and 0.8, so a small change in input there is mostly lost in the noise (Figure 1).

![MN9 response curves: rises with sugar to a ceiling near 150 Hz, falls with bitter until it stops](figures/taste_curve.png)

*Figure 1. Left: MN9 rate against sugar-GRN drive, five seeds (mean and range). The teal band is the input range used by the final encoding; the grey band is the range used by an earlier encoding that failed. Right: MN9 against bitter-GRN drive with sugar at 150 Hz.*

### 2.3 Turning utilisation into taste

The finite-element model gives the utilisation of every member. For a member group I take u_g, the largest member utilisation in the group over all load cases.

Each group is presented to the fly in its own poke, and the design's score is the sum of the MN9 rates over the groups. I tried presenting the whole design in a single poke first, and it failed. MN9 saturates, so a design with three well-used groups and one with four taste the same. The summation over groups is therefore done in Python, outside the fly.

For the truss, sugar is 40 + 85·min(u_g, 1) Hz. Bitter is zero if u_g ≤ 1, and otherwise min(60 + 1500(u_g − 1), 200) Hz. The 60 Hz floor was added after an earlier version accepted a design that was 1.5 % overstressed. In that case 23 Hz of bitter cost less MN9 than the extra sugar gained by working the member harder.

For the final jacket encoding, sugar is 30 + 50·min(u_g, 1) Hz, which keeps the whole utilisation range on the steep part of the measured response. If any group has u_g > 1, every group's poke also gets 200 Hz of bitter. A design with any overstressed member then scores close to 0 Hz in total, against 700 to 1,000 Hz for a passing design, whatever the noise does. The price is that the fly cannot rank two failing designs against each other. In practice this never mattered, because every search starts from a passing design and keeps one.

The jacket encoding took two attempts. The first mapped utilisation onto 40 to 125 Hz along a concave curve, meant to favour designs with balanced utilisation. Before running it I checked it with real pokes on five seeds. A design one catalogue step lighter in a highly used group scored 1.4 Hz worse instead of the predicted 6 Hz better, because that input range sits on the flat part of the response. I then placed the band using the five-seed curve, which gave the final encoding. In the same check, the final encoding scored a one-step-lighter design 9.2 Hz higher at high utilisation and 10.6 Hz higher at low utilisation, better on all five seeds in both cases. A design with one group 2 % overstressed scored 0 Hz on every seed. A preference for balanced utilisation at equal mean utilisation was too small to see when all seven groups change at once.

Inputs are rounded to 0.5 Hz so that groups whose utilisation has not changed reuse cached pokes.

### 2.4 The search

The search is a multi-start greedy (1+1) procedure. At each iteration, for each start, it proposes a neighbouring design, analyses it, and lets the fly compare it with the current design.

Guided proposals use only the per-group utilisations of the current design. With probability 0.55 one group is reduced by one catalogue step, chosen in proportion to its spare capacity (1 − u_g). With probability 0.20 every group moves one step toward the section whose area is A·u_g/0.9, which is a stress-ratio resizing step. Otherwise the move is random. If any group is overstressed, the worst one is increased with probability 0.8. Blind proposals change one group by one step, or with probability 0.35 increase one group and reduce another.

The fly scores the current design and the proposal on the same random seed, so that most of the noise is shared. The seed changes every five iterations. When the two scores differ by less than a set margin (8 Hz with four groups, 11 Hz with seven), both are scored again on a fresh seed and the decision is made on the sum. The proposal is accepted if its score is at least that of the current design. Mass is recorded for evaluation and never used by the search.

### 2.5 The structures and their finite-element models

**Truss.** A planar three-bay truss, 9 m by 3 m, with crossed diagonals in every bay: 16 bars, statically indeterminate to the third degree, on a pin and a roller, carrying two 50 kN loads. The four groups are bottom chord, top chord, verticals and diagonals. Each takes one of eight areas from 100 to 1,650 mm² in steps of about ×1.5, with an allowable stress of 200 MPa. Enumerating all 4,096 designs gives the optimum, 96.9 kg. I solved the truss with a numpy direct-stiffness code and with CalculiX 2.22 (T3D2 elements). Member forces agree to 5 × 10⁻⁸, and the complete 40-iteration fly search gave identical decisions with either solver.

**Jacket.** A four-legged jacket of the OC4/UpWind type, generated from the parameters of Häfele et al. (2018). The foot radius is 8.485 m and the head-to-foot ratio 0.67, so the plan tapers from 12 m to 8 m square. There are four X-braced bays with a height ratio of 0.8 and mud braces 4.5 m above the mudline, in 50 m of water. A stiff transition piece at +20 m carries a tapered 68 m tower and the 350 t rotor-nacelle mass of the NREL 5 MW turbine. The structure is fixed at the mudline. The rotor blades appear in the model as massless, unloaded beams so that the model looks like a turbine; they carry no load.

The steel is S355 with E = 210 GPa and ρ = 8,500 kg/m³, which includes secondary steel as in OC4. Every member is checked for strength as (|N|/A + |M|/W) divided by 355/1.1 MPa. Members in compression also get a column check in the style of ISO 19902. With λ̄ = KL/(πr)·√(f_y/E), the column strength is F_c = f_y(1 − 0.278λ̄²) for λ̄ ≤ 1.34 and 0.9f_y/λ̄² above that, and the interaction check is σ_c/(F_c/1.18) + 0.85/(1 − σ_c/F_e)·σ_b/(f_y/1.05). K is 1.0 for legs and 0.8 for braces.

There are two factored ultimate load cases, each applied with wind and waves in the same direction at 0° (face-on) and 45° (diagonal), so four static steps in all. The operating case follows IEC DLC 1.6 in outline: rated thrust with a gust factor, rotor torque and a severe sea state. The parked case follows DLC 6.1: a 50-year wave 18 m high with a 13 s period, drag on the parked rotor and a 50 m/s reference wind on the tower. Wave and current loads come from Morison's equation with C_d = 1.0 and C_m = 2.0 as in OC4, using Airy kinematics with Wheeler stretching. The wave is stepped through 36 phases and the phase with the largest base shear is kept. The current is 1.0 m/s at the surface with a one-seventh power profile. Marine growth is 100 mm, sealed members are buoyant, and self-weight is included. Environmental loads are factored by 1.35 and permanent loads by 1.0. All loads are assembled as nodal forces in Python and applied in CalculiX.

The seven design groups are the lower legs, the upper legs, the mud braces and the X-braces of each of the four bays. The legs choose from eight tubes with D from 0.60 to 1.78 m at D/t = 25, and the braces from eight tubes with D from 0.24 to 0.74 m at D/t = 40. Area steps are about ×1.37, which gives 8⁷ = 2,097,152 designs.

**Choice of beam element.** CalculiX's B31 and B32R beams with a PIPE section are expanded internally into 20-node solid elements. On a 1 m by 30 mm pipe cantilever, the axial stiffness of that expansion depended on the element length: it was 1.6, 3.5, 9.3 and 29 % too low with 2, 4, 8 and 16 elements. On the jacket the same elements gave bracing forces of the wrong sign under a single horizontal load, so I used them only to display the model.

The analysis uses CalculiX's built-in U1 user element instead: a two-node Timoshenko beam with six degrees of freedom per node, with the section given as A, I and J and a shear factor of 0.5. I had to establish several of its properties by testing. Averaging its two printed values per element gives the exact axial force and moments at the element midpoint, the printed torque is half the true value, and the printed shear forces and reactions cannot be used. The orientation vector must be exactly perpendicular to the member, or the element stiffness is silently wrong. I only found this through the independent cross-check described below, after the equilibrium checks had already passed. U1 does not support body forces, buckling or frequency analysis. Against hand calculations, its section forces are exact for simply supported, fixed-fixed and inclined three-dimensional cantilevers, and its deflections are within 0.4 to 3 % at an element length of 0.66 D, converging with the square of the element length.

The mesh uses elements no longer than 0.6 D, which gives 2,874 elements, and the same mesh is used for every design. One analysis of the four steps takes 1.25 s.

To check the CalculiX results I wrote a separate three-dimensional Timoshenko frame solver in numpy and ran it on the same mesh and loads. Group utilisations agree within 0.36 %, and element by element the axial forces agree within 0.035 % and the moments within 0.53 %. Equilibrium of the CalculiX solution closes to 0.001 %.

I also computed the first natural frequency of tower, jacket and rotor-nacelle mass with the numpy model, including lumped steel, marine growth and hydrodynamic added mass. Because the tower dominates, it varies only from 0.21 to 0.38 Hz across the whole catalogue. The best design has f₁ = 0.305 Hz, inside the soft-stiff window of 0.222 to 0.314 Hz (1P and 3P of the NREL 5 MW rotor with 10 % margins). The frequency is reported and not used by the search.

### 2.6 Reference methods

For the truss the reference is exhaustive enumeration. For the jacket I used three methods, all of which see mass directly: a stress-ratio resizing loop followed by a discrete local descent; scipy's differential evolution with a population of 15 × 7 for 30 generations, with any failing design penalised above the heaviest passing one; and 2,000 random designs. The lightest passing jacket, 339.3 t, was found independently by the resizing loop and by differential evolution. Agreement between two optimisers does not prove optimality, so I checked it separately (Section 2.8).

### 2.7 Ablation

To see what the fly contributes, I kept the search fixed and replaced the judge, one at a time, with:

- **A1:** the fly itself;
- **A2:** a noise-free surrogate, S = Σ_g m(s_g)·b(b_g)/b(0), where m is the measured mean sugar response and b the measured bitter response, both interpolated;
- **A3:** A2 with noise added. The noise has the measured standard deviation at each input and is fixed for a given input and seed, as it is for the real fly, so unchanged groups cancel between the two designs;
- **A4:** a linear score, S = Σ_g u_g, with the same veto (any u_g > 1 rejects);
- **A5:** the fly with a shuffled connectome.

For A5 the postsynaptic end of every connection was randomly reassigned. Each connection keeps its presynaptic neuron, synapse count and sign, and every neuron keeps its number of incoming and outgoing connections, apart from 0.29 % of connections that landed on the same pair and were merged. I tested three independent shuffles with three seeds each.

Each judge was run with guided and with blind proposals. The surrogate judges were run from 20 starts each, the four used for the real fly and 16 random passing designs, for 80 iterations. A run counts as a success if its final design passes every check and is within 1 % of the optimum.

### 2.8 Checking that 339.3 t is the global optimum

The jacket has 8⁷ = 2,097,152 possible designs, far too many to analyse one by one in CalculiX. Two properties of the problem made a complete check possible anyway.

First, the mass of a design is a sum of one term per member group, so the mass of every design is known exactly without any analysis. 642,272 designs are lighter than 339.3 t, and to prove optimality each of them has to be shown to fail.

My first attempt used a shortcut that would have made the check almost free: assume that if a design fails, every design that is equal or smaller in every group also fails. Under that assumption the 12,061 designs already analysed during the project rule out all 642,272 lighter designs. When I tested the assumption against those same analyses, it turned out to be false for this structure. In 204,408 pairs of analysed designs the smaller design passes while the larger one fails. For example, [7, 0, 7, 2, 6, 0, 2] passes and [7, 7, 7, 2, 6, 0, 2], with only the upper legs made larger, fails. Larger members attract more wave load, carry more weight and draw more force through the stiffer frame, so a group can be overloaded because its neighbours grew. I dropped the shortcut.

Second, the model can be solved much faster than CalculiX solves it without changing its answer. Of the 2,819 mesh nodes, 2,752 lie inside a single member. For each member and each catalogue section I condensed the interior nodes onto the member's end joints once, which leaves a dense system of 378 unknowns over the 67 joints for each design. The wave load on an element is D_h·P + D_h²·Q, where P and Q depend only on the wave kinematics and can be computed once, and the phase of maximum base shear is then chosen exactly as before. This solver reproduces the numpy frame model of Section 2.5 to within 3 × 10⁻¹¹ and CalculiX to within 0.072 % in peak utilisation on 300 designs with utilisation between 0.9 and 1.1, with no disagreement about pass or fail. Stopping each analysis as soon as one member exceeds 1.02 brings the cost to about 25 ms per design.

I analysed all 642,272 lighter designs this way in 37 minutes on five processes. Every one has a member above 1.02; none came close enough to need a full calculation. As a final check, the 3,014 designs whose first failing member was found between 1.02 and 1.05 were analysed again in CalculiX. None of them passes; the lowest peak utilisation among them is 1.021. Within this model, 339.3 t is therefore the lightest jacket that passes every check: the global optimum, and the design every fly search ended on.

![Every one of the 642,272 jacket designs lighter than 339 t fails a check](figures/global_optimum.png)

*Figure 2. Left: every jacket design analysed in CalculiX during the project, mass against peak utilisation; none lighter than 339.3 t passes. Right: the complete check of all 642,272 lighter designs; utilisation of the first member found above 1.02 in each (a lower bound on that design's peak).*

## 3. Results

### 3.1 Truss

The first two encodings failed, and the measurements showed why. Using the mean utilisation as a single taste changed the input by about 1.5 Hz per catalogue step, which is below the noise. Using the maximum utilisation made the fly blind to every group except the governing one.

With one poke per group and guided proposals, the search reached the global optimum of 96.9 kg from three of four starts, at the 11th analysis from the heaviest start. The fourth start reached the optimum too but ended at 118.9 kg after the fly accepted a neutral move on a noisy tie at iteration 38. With blind proposals, two runs of 50 analyses ended at 111.3 kg and 192.1 kg. The first matched scipy's differential evolution on the same budget, and random search had a median of 150.5 kg. A later four-start blind run reached 147.9 kg at best. Repeating the complete 40-iteration guided run with CalculiX in place of the numpy solver reproduced every proposal, score and acceptance.

### 3.2 Jacket

The resizing loop reached 339.3 t in three analyses. Differential evolution found the same design and first came within 1 % of it at evaluation 1,796 of 3,255. Only 6.8 % of the random designs passed all checks, and the lightest of the 2,000 weighed 378.3 t. For comparison, a sizing close to OC4 (legs 1.30 m × 52 mm, braces 0.74 m × 18.5 mm) weighs 676.1 t at a maximum utilisation of 0.83.

The fly started from 1,074 t, 676 t, 679 t and 867 t. All four searches ended on the optimum design, with indices [4, 2, 0, 4, 3, 2, 0] (339.3 t), and came within 1 % of it after 9, 40, 47 and 69 analyses (Figure 3). Two of the four had not arrived after 40 iterations and were continued for another 40 on fresh seeds. The four searches used 1,293 pokes and 97 minutes in total, and no design with an overstressed member was ever accepted. The final design has group utilisations of 0.92, 0.73, 0.48, 0.87, 0.78, 0.88 and 0.39. The mud braces and the top-bay braces are at the smallest catalogue section and are lightly loaded (Figure 4).

To see whether the four starting designs were favourable, I ran four more searches from passing designs drawn at random (the first four random starts of the ablation, on fresh seeds). They first reached the optimum at iterations 8, 38, 20 and 74, and all four ended on it after the same 80-iteration budget. Two of them did something the original four never did: they reached the optimum and later drifted off it, through neutral moves accepted on noisy near-ties, before coming back. Tasting the two heavier designs they stopped on against the optimum, on ten seeds, shows why: both flies prefer the optimum on average, but only by 1 to 7 Hz with a paired standard deviation of 12 to 17 Hz, so the heavier neighbour tastes at least as good on four to six seeds in ten. Right at the optimum the fly's preference is nearly flat, and the search wanders between it and its neighbours until the noise lets it settle. A search that simply returned the lightest passing design it had held would avoid this, at the cost of using mass after the search; I report the design held at the end.

![Lightest passing jacket against analyses used: all four fly runs end on 339 t](figures/convergence.png)

*Figure 3. Lightest passing jacket held, against finite-element analyses used (log scale), for the fly (four starts), differential evolution, random search (median and 10 to 90 % band over 300 bootstrap orderings) and the resizing loop.*

![Offshore jacket with each member coloured by utilisation under the worst load case](figures/jacket_utilisation.png)

*Figure 4. The optimum jacket (339.3 t): member utilisation, worst of the four load cases. CalculiX U1 results.*

### 3.3 Ablation

The intact brain answered sugar at 40, 80 and 150 Hz with MN9 rates of 67, 125 and 151 Hz, and sugar plus bitter with 18 Hz. All three shuffled brains gave 0 Hz for every input, even though MN9 kept its 91 input connections and every neuron kept its number of connections. As a judge, a silent brain scores every design zero, so the search accepts every proposal and becomes a random walk with no veto.

Table 2 and Figure 5 compare the judges. The truss is compared at 40 iterations, the length of the real-fly truss runs, with the 80-iteration figure in brackets; the jacket is compared at 80 iterations.

*Table 2. Runs reaching the optimum and passing every check, by judge and proposal type. The real fly has 4 starts; the other judges have 20.*

| Judge | Truss, guided | Truss, blind | Jacket, guided | Jacket, blind | Runs ending on an overstressed design |
|---|---|---|---|---|---|
| A1 fly | 3/4 | 0/4 | 4/4 | 0/4 (final 392 to 607 t) | 0 |
| A2 surrogate | 17/20 (17/20) | 3/20 (15/20) | 8/20 | 1/20 | 0 |
| A3 surrogate with noise | 18/20 (19/20) | 1/20 (5/20) | 9/20 | 0/20 | 0 |
| A4 linear | 17/20 (17/20) | 1/20 (8/20) | 5/20 | 1/20 | 0 |
| A5 shuffled connectome | 8/20 (6/20) | 0/20 (0/20) | 4/20 | 0/20 | 18 of 40 truss, 27 of 40 jacket |

On the four jacket starts that the fly also used, A2 and A3 each reached the optimum from two, which with only four starts cannot be told apart from the fly's four of four. The four extra random starts of Section 3.2 give a second small comparison on identical designs: the female fly ended on the optimum from all four, A2 and A4 from two, A3 from one, and the male-shaped M3 judge (Section 3.4) from all four. Taken together, eight of eight for the fly against four of eight for the best female-shaped formula is suggestive, but still too few starts to call the difference established.

![The fly against simpler judges, with guided and random proposals, on truss and jacket](figures/ablation.png)

*Figure 5. Share of runs that reached the optimum and pass every check, by judge and proposal type.*

### 3.4 A second animal: the male fly

FlyWire is one female brain. In 2026 Janelia and its partners released MaleCNS v1.0 (Berg, Beckett et al. 2026), an independent reconstruction of a male fly that includes the brain, the optic lobes and the ventral nerve cord. I repeated the study on it with the same model and the same rules, changing only what had to change.

The two reconstructions use unrelated neuron identifiers, so I matched the input and output neurons by their FlyWire cell types, which MaleCNS lists for each neuron. That gave 92 sugar and 57 bitter GRNs, against 129 and 65 in FlyWire. The right-hand MN9 in MaleCNS is only partly reconstructed, with 386 input synapses against about 5,500 for the others, so I read the left one. The two projects also count synapses differently. Over 6,355 cell types present in both, MaleCNS records a median of 1.98 times as many synapses per neuron. With the raw counts and the published weight per synapse, the simulated male brain runs away, with 18,000 neurons active and MN9 saturated. I therefore divided the MaleCNS counts by 1.98 and kept every other rule. The converted network has 2.75 million connections and 33.9 million synapses, close to FlyWire's 2.70 million and 34.2 million. The factor 1.98 is a ratio between the two reconstructions; it was not adjusted to make MN9 behave.

The male fly makes the same decision. Sugar at 150 Hz drives MN9 to 92.8 Hz, adding bitter silences it, and three shuffled versions of the male connectome are silent for every input. Its sugar response is shifted to higher inputs, though: it is nearly silent below 60 Hz and steepest between 100 and 120 Hz. It is also less noisy than the female fly, with a standard deviation of 1 to 5 Hz against 4 to 12 Hz. I placed its sugar band by the same rule as the female fly's jacket band, which gives sugar = 70 + 50·min(u_g, 1) Hz, and kept the bitter rules. In the same pre-run check, the male fly scored a one-step-lighter jacket 12.4 Hz higher at high utilisation and 10.8 Hz higher at low utilisation, better on all five seeds in both cases, and scored the failing design 0 Hz on every seed.

With this encoding and the unchanged search, the male fly reached the truss optimum from all four starts and stayed there. On the jacket it reached the same optimum as the female fly from all four starts, after the same 40-iteration continuation for the starts that had not arrived (Figure 6). It never held an overstressed design. From the four extra random starts of Section 3.2 the male fly also reached the optimum every time, first at iterations 16, 26, 20 and 47; three searches ended on it, and the fourth left it at iteration 78 for a design with the lower legs one step larger (413.4 t). Over all sixteen jacket searches with either fly, every one reached the global optimum and fifteen held it at iteration 80. Two brains from different animals, reconstructed by different teams, lead the search to the same answers.

I also added two judges to the ablation that are shaped like the male fly: M2 uses its measured response curve, and M3 adds its measured noise, both with its taste band. On the truss at 40 iterations M2 succeeded in 17 of 20 runs and M3 in 10 of 20 (15 by 80 iterations). On the jacket the order reversed. M2 succeeded in only 5 of 20 runs, no better than the linear score, while M3 succeeded in 15 of 20, the best result of any formula judge and 3 of the 4 starts the male fly used. The male band sits on the lower, upward-curving part of its response, so without noise the search tends to stall on plateaus, and the noise lets it accept the neutral moves that get it off them. The male fly is therefore also well described by its own measured curve and its own noise.

![Female FlyWire and male fly brains compared on the same searches](figures/flywire_vs_malecns.png)

*Figure 6. Design held at each iteration by the female (FlyWire) and the male (MaleCNS) fly, truss and jacket, four starts each. Jacket iterations 41 to 80 are the continuation runs.*

### 3.5 Reading more than one neuron

MN9 is a single neuron, and in the male fly's nerve cord and brain there are other output and premotor neurons that respond to taste. I drove each of 45 taste-neuron types in the male fly and recorded 1,360 descending and premotor neurons. By a rule fixed in advance (silent at rest, at least 15 Hz with sugar, at most a quarter of that once bitter is added), I selected 20 sugar-selective neurons, 8 of which feed MN9 directly. Scoring each poke as MN9 plus these 8 improved the fly's ability to tell a one-step-lighter jacket apart: the ratio of the gain to its noise rose from 1.64 to 1.96 at high utilisation and from 3.23 to 4.73 at low utilisation. The veto became less absolute, because a failing design now scored up to 79 Hz instead of 0, though that is still under 5 % of a passing design's score.

I then ran the male jacket search with this read-out, using the same starts and seeds as before and a racing margin scaled by the measured noise (54 Hz instead of 11 Hz). After 40 iterations it was ahead of MN9 alone on every start, with two of four on the optimum against one. Over 80 iterations it stalled. It ended with two starts on the optimum, one within 1 % and one 13 % above it, while MN9 alone had all four on the optimum. The extra neurons added resolution and noise in roughly equal measure, so I kept MN9 alone.

## 4. Discussion

In this setting the fly is a fixed function from two inputs, sugar and bitter drive, to one number, the MN9 rate. Three of its properties matter. It is concave and saturates in the reward input, it applies a graded veto from the penalty input, and it is noisy, by 4 to 12 Hz per evaluation depending on the input. Summed over member groups, that function gives an objective that grows with utilisation and is largest near the fully stressed limit, which is why the search heads toward light designs without ever being told mass. The particular curvature, saturation and strength of the veto come from the connectome. The shuffling control shows that they are not generic properties of a network of this size and connectivity.

The ablation also shows what the fly does not contribute. With guided proposals, every judge that keeps the veto reaches the truss optimum in 85 to 90 % of runs, and with blind proposals none does better than 15 % within 40 iterations, so the proposals carry most of the efficiency. On the larger jacket every judge does worse, and the saturating surrogates (40 to 45 %) beat the linear score (25 %), which fits the argument that saturation favours raising the least-used group. The veto matters most of all: without it, runs end on overstressed designs in 45 % of truss runs and 68 % of jacket runs. Once its response curve has been measured, the fly's role in the search can largely be reproduced in a few lines of code. What cannot be had without the measurement is the shape of that curve, and that shape belongs to the wiring. The male fly makes the same point from the other side: a curve of a different shape, from a different animal, leads the same search to the same designs.

Noise worked in both directions. In blind search it causes wrong decisions near ties; on the truss, adding the measured noise to the surrogate lowered blind success at 80 iterations from 15 of 20 to 5 of 20. In guided search it allows neutral moves that sometimes get the search off a plateau, but it can also move the search away from an optimum it has already found. One A3 run reached 339.3 t at iteration 74 and then left it. Whether noise helps or hurts therefore depends on the proposals, and my data do not show a net benefit.

Most of the engineering effort went into the encoding: deciding what to present to the fly and on what scale. Because the response saturates, presenting many groups in one evaluation fails. Because the top of the sugar response is flat, a mapping onto that range fails, even though it looks reasonable on a single-seed curve. Each time, I found the failure by measuring the circuit before relying on it, and the fix followed from the measurement. The male fly needed its own band for the same reason.

The optimum check taught a lesson of its own. The shortcut I nearly used, that a design with smaller members cannot pass where a larger one fails, sounds like common sense, and it is how many engineers would prune a search by hand. For a structure in waves it is wrong: larger members attract more load, and in a redundant frame a stiffer group draws force onto its neighbours. Checking the assumption against data I already had took minutes and saved me from claiming an optimum I had not shown. The exhaustive check that replaced it turned out to be affordable once the model was reorganised around its 67 joints, and it now backs the central claim: with analysis-guided proposals and every accept-or-reject decision made by the feeding reflex alone, both flies reach the lightest jacket that passes.

## 5. Limitations

The checks are static only. Fatigue usually governs offshore wind jackets, and I did not check fatigue, tubular joints (punching shear) or dynamics; the natural frequency is reported but not constrained. The catalogues are deliberately coarse, with area steps of 1.37 to 1.5, so that the fly can tell one step from the next. The jacket optimum is proven only for this model: its catalogue, loads, checks and the static solver. A different design code, a finer catalogue or a fatigue check would move it. Neurotransmitter signs in both connectomes are predicted, and the LIF model has no plasticity or neuromodulation. The male brain needed a synapse-count conversion and its own taste band, and its right MN9 is incomplete. A poke takes about 10 s, so a four-start, 40-iteration jacket search takes one to one and a half hours. Finally, every search must start from a passing design, because with the global bitter rule the fly cannot rank two failing designs.

## 6. Reproducibility

Every poke is logged with its inputs, seed and result, and every jacket analysis with its design and member utilisations, so each search and check in this report can be repeated exactly. Seeds are fixed in the scripts: truss fly search 6000 and up, jacket 7000 and up, continuation runs 7500 and up, the four extra jacket starts 7600 and 7650 and up, blind fly runs 7700 and 7800 and up, checks 7100 and 7200 and up, shuffles 1 to 3 with pokes from 8000. The optimum check is `scripts/jacket_optimum_enumerate.py` followed by `scripts/jacket_optimum_confirm.py`; their outputs are in `results/jacket_optimum_enum/` and `results/jacket_optimum_confirm.csv`, and the extra CalculiX analyses in `logs/jacket_solves_optimum.jsonl`. The code is in `flyfea/` (packages `brain`, `fea` and `optimise`) and `scripts/`. Pokes are logged in `logs/fly_calls*.jsonl` and jacket analyses in `logs/jacket_solves.jsonl`. The CalculiX input decks are in `models/`. The FlyWire data are downloaded by flypoke on first use; the MaleCNS files are fetched with `scripts/get_malecns_data.py`. External software and data, with their terms, are listed in `THIRD_PARTY.md`. The FlyWire connectome data are used under CC BY-NC 4.0 and the MaleCNS data under CC BY 4.0.

## References

- Berg S, Beckett IR, et al. (2026). Sexual dimorphism in the complete connectome of the *Drosophila* male central nervous system. *Cell* 189(18), 5504-5526.
- Dorkenwald S, et al. (2024). Neuronal wiring diagram of an adult brain. *Nature* 634, 124-138.
- Schlegel P, et al. (2024). Whole-brain annotation and multi-connectome cell typing of *Drosophila*. *Nature* 634, 139-152.
- Shiu PK, et al. (2024). A *Drosophila* computational brain model reveals sensorimotor processing. *Nature* 634, 210-219.
- Jonkman J, Butterfield S, Musial W, Scott G (2009). Definition of a 5-MW reference wind turbine for offshore system development. NREL/TP-500-38060.
- Vorpahl F, Popko W, Kaufer D (2011). Description of a basic model of the "UpWind reference jacket" for code comparison in the OC4 project under IEA Wind Annex 30. Fraunhofer IWES.
- Vorpahl F, Popko W (2013). Description of the load cases and output sensors to be simulated in the OC4 project under IEA Wind Annex 30. Fraunhofer IWES.
- Häfele J, Damiani RR, King RN, Gebhardt CG, Rolfes R (2018). A systematic approach to offshore wind turbine jacket predesign and optimization: geometry, cost, and surrogate structural code check models. *Wind Energy Science* 3, 553-572.
- ISO 19902 (2020). Petroleum and natural gas industries: Fixed steel offshore structures.
- Morison JR, O'Brien MP, Johnson JW, Schaaf SA (1950). The force exerted by surface waves on piles. *Petroleum Transactions, AIME* 189, 149-154.
- Wheeler JD (1970). Method for calculating forces produced by irregular waves. *Journal of Petroleum Technology* 22, 359-367.
- Storn R, Price K (1997). Differential evolution: a simple and efficient heuristic for global optimization over continuous spaces. *Journal of Global Optimization* 11, 341-359.
- Dhondt G. CalculiX CrunchiX user's manual, version 2.22.

