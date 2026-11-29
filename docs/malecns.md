# The male fly

The default brain in this repository is the female FlyWire connectome (FAFB v783), which covers the brain only and has 139,248 neurons. Every script that pokes the fly can use a second brain instead: MaleCNS v1.0, released in 2026 by Janelia FlyEM with Cambridge, the MRC Laboratory of Molecular Biology and Google Research (Berg, Beckett et al., *Cell* 2026). It comes from a different animal, was reconstructed independently, and covers the brain, the optic lobes and the ventral nerve cord, with 164,587 neurons in the traced graph. Its data are released under CC BY 4.0 (see `THIRD_PARTY.md`).

```bash
python scripts/get_malecns_data.py          # about 565 MB into <FLYPOKE_DATA>/malecns
python scripts/malecns_gate.py              # feeding-behaviour check, about 6 min
python scripts/fly_search.py truss guided 40 3 malecns
python scripts/fly_search.py jacket guided 40 3 malecns
```

In code, pass `connectome="malecns"` to `FlyJudge` or `FlyPool`, and read the score from `PokeResult.rate`.

## Building the male brain

The model and its rules are the same as for the female fly. Three things had to be decided, and they are all in `flyfea/brain/malecns.py`.

**Which neurons are the inputs and the output.** The two reconstructions number their neurons independently, so the sugar neurons, the bitter neurons and MN9 were matched by cell type. MaleCNS lists the FlyWire cell type of each neuron where a match exists. The sugar input is every neuron of FlyWire type LB3 or LB2d, 92 neurons against 129 in FlyWire, and the bitter input is types LB1a to LB1e, 57 neurons against 65. MN9 appears in MaleCNS as type MN9, which corresponds to FlyWire's CB0701. Its right-hand copy is labelled "hard to trace" and has only 386 input synapses, while the left one has 5,699 and the two FlyWire MN9s have about 5,500 each. The male fly is therefore read on the left MN9.

**How to count synapses.** For the 6,355 cell types that appear in both reconstructions, MaleCNS records a median of 1.98 times as many synapses per neuron as FlyWire. The difference comes from how the two projects detect synapses. With the raw counts and the published weight per synapse, the simulated male brain runs away: 18,000 neurons become active and MN9 saturates. I divide the MaleCNS counts by 1.98 and then apply the usual rules unchanged, dropping connections below five synapses and using 0.275 mV per synapse. The converted network has 2.75 million connections and 33.9 million synapses, close to FlyWire's 2.70 million and 34.2 million. The factor is a ratio between the two reconstructions and was not tuned to make MN9 behave.

**Signs.** As in Shiu et al. (2024), acetylcholine, dopamine, serotonin and octopamine are excitatory, and GABA and glutamate inhibitory. MaleCNS also predicts histamine, which FlyWire does not; I treat it as inhibitory. Where the consensus prediction is "unclear", the code falls back to the neuron's own prediction and then to its cell type's.

## Feeding behaviour

`scripts/malecns_gate.py` repeats the checks used on the female fly. The criteria were fixed before the first run.

| Test | Male fly (left MN9) | Female fly (right MN9) |
|---|---|---|
| no input | 0 Hz | 0 Hz |
| sugar 150 Hz, 5 trials | 92.8 Hz | 150.0 Hz |
| sugar 150 Hz with bitter 150 Hz | 0.0 Hz | 14.4 Hz |
| sugar 0, 40, 80 and 150 Hz | 0, 0, 16 and 93 Hz | 0, 67, 125 and 151 Hz |
| shuffled wiring, 3 shuffles | 0 Hz for every input | 0 Hz for every input |

The male fly makes the same decision as the female: sugar drives MN9 and bitter silences it. Its sugar response sits at higher inputs, though. It is nearly silent below 60 Hz, steepest between 100 and 120 Hz and flattens above about 170 Hz. It is also less noisy, with a standard deviation of 1 to 5 Hz against 4 to 12 Hz for the female fly. Having fewer sugar neurons (92 against 129) is a likely reason for the shift.

## Taste mapping for the male fly

Because of the shift, the female fly's sugar band of 30 to 80 Hz would fall in the male fly's silent range. I placed the male band with the same rule that set the female one: the 50 Hz window of the measured curve where one 10 Hz step gives the largest change in MN9 relative to the noise. That gives sugar = 70 + 50·u per member group (`flyfea/brain/taste.py`). The bitter rules are unchanged. On the jacket every group's poke gets 200 Hz of bitter when any group is overstressed, and on the truss each overstressed group gets 60 + 1500 × overstress, up to 200 Hz.

`scripts/malecns_taste_check.py` runs the same check as for the female fly. The male fly scored a failing design 0 Hz on every seed. It scored a design one catalogue step lighter 12.4 Hz higher at high utilisation and 10.8 Hz higher at low utilisation, better on all five seeds in both cases. Unlike the female fly, it clearly prefers a design whose groups are unevenly used to one whose groups are evenly used at the same mean. Its band sits on the lower, upward-curving part of its response, where raising a group that is already well used pays more than raising a lightly used one.

## Results

The search, the starting designs and the structures are the same as for the female fly; only the brain and its taste band change.

| | Female fly (FlyWire) | Male fly (MaleCNS) |
|---|---|---|
| Truss, 4 starts × 40 iterations, ending on the 96.9 kg optimum | 3 of 4 (all four reached it; one drifted off) | 4 of 4 |
| Jacket, 4 starts × 40 iterations, plus 40 more on fresh seeds for starts not yet there, ending on the 339.3 t optimum | 4 of 4 | 4 of 4 |
| Earliest start to reach the jacket's optimum | iteration 26 | iteration 18 |
| Overstressed design held at the end | never | never |
| Shuffled wiring | silent | silent |

![female vs male](figures/flywire_vs_malecns.png)

Both flies end on the same designs. The formula judges from the ablation (`scripts/ablation.py`) put this in context. A straight sum of utilisations with the same veto does as well as either fly on the truss (17 of 20 runs) but worse on the jacket (5 of 20). A formula with the female fly's saturating shape reaches 8 or 9 of 20 on the jacket, and 2 of 4 on the starts the flies used, which four starts cannot tell apart from the flies' 4 of 4. The method does not depend on one animal's wiring, the proposals still do most of the work, and the veto remains essential.

Two more formula judges copy the male fly instead of the female one (`scripts/ablation.py ... M2,M3`). M2 uses the male fly's measured response curve and M3 adds its measured noise. On the jacket M2 reached the optimum from 5 of 20 starts and M3 from 15 of 20, including 3 of the 4 starts the flies used. Without noise the male curve stalls on plateaus; with the fly's own noise it does almost as well as the fly.

## Reading more than MN9

The male fly's brain and nerve cord contain other neurons that respond to taste. Of the 1,360 descending and premotor neurons I recorded, 20 fire with sugar and stop with bitter, and 8 of those feed MN9 directly. Scoring each poke as MN9 plus these 8 (`fly_search.py ... malecns pre8`) made one-step-lighter jackets easier to tell apart (gain-to-noise 1.96 instead of 1.64 at high utilisation, 4.73 instead of 3.23 at low), but a failing design then scored up to 79 Hz instead of 0. In the jacket search it was ahead of MN9 alone after 40 iterations (two starts on the optimum against one) and behind after 80 (two on the optimum, one within 1 %, one 13 % above, against four on the optimum). I kept MN9 alone.

## Watching the male brain

`python scripts/brain_visual.py simulate malecns` followed by `render malecns` writes `results/brain_firing_malecns.gif` (the copy in this repo is `docs/figures/brain_firing_malecns.gif`), a top view with the brain above and the nerve cord below. Neurons are drawn at their cell bodies. Sensory neurons have no cell body inside the imaged volume, so each is drawn next to the cell body of its strongest partner. On a compliant design (sugar 120 Hz), 393 neurons fire and MN9 fires at 65 Hz. On the same design overstressed (bitter 200 Hz added), 5,845 neurons fire across the brain and the nerve cord and MN9 stays silent. The female fly's figures are 532 and 900 neurons.

![male fly](figures/brain_firing_malecns_still.png)
