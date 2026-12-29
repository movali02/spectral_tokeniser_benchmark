[← Overview](../README.md) · [← Part 1: Tokenisation](../1_tokenisation/README.md) · **Part 2: Teaching the model**

# Can a language model learn to read spectra without computed labels?

**Labelling each peak with its vibration raises structure prediction from 0.448 to 0.570 ([Part 1](../1_tokenisation/README.md)), but the labels come from calculations on the known molecule. Here we test whether a model can manage without them, by supervised fine-tuning (SFT), in-context learning (ICL) and reinforcement learning (RL). A fine-tuned model follows the labels it is given, yet writes poor ones, and its own labels lower its score. An untrained model shown 32 solved examples mostly copies one of them, and does so less well than a rule that returns the nearest example. Adding the same examples to a fully fine-tuned model removes most of its exact matches. RL gives small gains. In most settings the correct molecule appears among 16 answers far more often than it comes first, which makes choosing between answers the clearest opportunity for improvement.**

| Study | Question | Main result | Status |
|---|---|---|---|
| [1 · SFT](1_sft/README.md) | Can a model write its own labels, then use them? | 0.160 with its own labels, 0.247 with none (n = 1,000) | Complete |
| [2 · ICL](2_icl/README.md) | Can an untrained model learn from solved examples? | 0.282 with 32 examples, 0.329 for copying the nearest (n = 100) | Complete on computed spectra; measured SERS in progress |
| [3 · RL](3_rl/README.md) | Can reward replace labels? | +0.014 on IR, +0.010 on Raman; not significant on IR+Raman | First run complete; second in progress |

## Names used in this part

| Name | What the model writes | Training |
|---|---|---|
| T0 | SMILES | SFT, 10,000 molecules |
| T1 | labels, then SMILES | SFT, 10,000 molecules |
| T2 | SMILES, then labels | SFT, 10,000 molecules |
| T1N | as T1, trained on labels with added errors | SFT, 10,000 molecules |
| X1 | labels only | none; 32 examples in the prompt |
| X2 | labels, then SMILES | none; 32 examples in the prompt |
| X2r | SMILES, then labels | none; 32 examples in the prompt |
| X3 | SMILES | none; 32 examples in the prompt |
| R0 | SMILES | RL (GRPO), starting from T0 |
| kNN-1 | the nearest example's SMILES, copied | no model |

## Results

<img src="figures/regimes_same_100_molecules.png" alt="Every training regime on the same 100 test molecules" width="460">

**Fig. 1 | Every training regime on the same 100 test molecules.** Mean ECFP4 Tanimoto similarity of the first answer, IR+Raman; an invalid SMILES scores 0. Colours give the regime. The dashed line is a random training molecule (0.081, n = 1,000). Error bars, 95% bootstrap intervals, shown where computed. n = 100, except SpectraLLM format (99) and String, no labels (98). In-context models used thinking; fine-tuned models did not.

### Writing its own labels lowers a model's score

<img src="1_sft/figures/label_order_paired.png" alt="Paired cost of writing labels" width="460">

**Fig. 2 | Self-written labels do not help, and hurt most after fine-tuning.** Paired difference in Tanimoto similarity between methods, for SFT on 10,000 molecules (n = 1,000) and in-context learning (n = 100). Points, means; bars, 95% bootstrap intervals. "DFT labels given" is the string with computed labels in the input.

A model trained to write labels before the SMILES (T1) scored 0.087 below one that wrote the SMILES alone (T0). The model does use the labels. Given the correct ones, T1 rose to 0.340. Given another molecule's labels, it predicted that other molecule. It fails because the labels it writes are often wrong. In context, the order of writing made no detectable difference (X2 − X2r = +0.007, 95% interval −0.006 to +0.021).

### In-context learning on this task is mostly copying

<img src="2_icl/figures/similarity_cap.png" alt="Effect of removing similar examples" width="460">

**Fig. 3 | Removing close relatives costs the model and the copying rule about the same.** Mean Tanimoto similarity with all 32 examples, and after removing every example with Tanimoto above 0.30 to the true molecule, for kNN-1, X3 and X2. Error bars, 95% bootstrap intervals; n = 100.

With no examples, the untrained model scored 0.056, below a random training molecule. With 32 similar examples it scored 0.282. Of its 1,600 answers, 1,380 were exact copies of an example. Only 12.8% copied the nearest one, whereas the copying rule always does, and that rule scored 0.329. When close relatives were removed, both fell by a similar amount (0.103 and 0.117), and the model went on copying (87.7% of valid answers before, 85.1% after).

### Examples and fine-tuning do not add up

<img src="2_icl/figures/context_controls.png" alt="What the context does to the fine-tuned model" width="460">

**Fig. 4 | The examples, not the length of the prompt, lower the fine-tuned model's score.** Mean Tanimoto similarity of the model fine-tuned on 108,369 molecules, given the spectrum only, the example preamble with no examples, unrelated prose of the same length, 32 similar examples, or 32 examples belonging to another query. The dashed line is kNN-1 (0.329). n = 100, 16 answers each.

Giving 32 examples to the fully fine-tuned model lowered its similarity from 0.457 to 0.254 and its exact matches from 21.7% to 2.2%. That is where the untrained model lands with the same examples (0.258). Unrelated text of the same length cost far less. The model had never seen examples during training, so an unfamiliar format may explain part of the loss. A model trained with examples in its prompts is needed to settle this.

### The right molecule is often present but not ranked first

<img src="2_icl/figures/pass1_best16.png" alt="First answer against best of 16" width="460">

**Fig. 5 | The best of 16 answers is well above the first.** Mean Tanimoto similarity of the first answer and of the best of 16. The best of 16 is an oracle: it needs the true molecule to choose, so it bounds what better selection could achieve. For retrieval, the two points are the nearest example and the best of the 16 nearest. n = 100.

For X2, exact matches rose from 2.8% for the first answer to 13% for the best of 16. The copying rule can never give an exact match, because the true molecule is kept out of the examples.

### Reinforcement learning gives small gains

![RL headroom, results and narrowing of samples](3_rl/figures/rl_grpo.png)

**Fig. 6 | RL from T0 sharpens the model's answers.** **a**, Best-of-*k* similarity before RL. **b**, Gain of R0 over T0 on 1,000 test molecules, with 95% intervals. **c**, Number of different molecules in 16 answers.

RL raised similarity by 0.014 on IR and 0.010 on Raman; the 0.006 gain on IR+Raman was not significant. The model gave fewer different answers, so the best of 16 fell. A second run applies RL to the in-context prompts and is [in progress](3_rl/README.md#rl-on-in-context-prompts-preliminary).

### On measured SERS, the model does not appear to read the spectrum

<img src="2_icl/figures/measured_sers_paired.png" alt="Paired contrasts on measured SERS" width="460">

**Fig. 7 | Measured examples give more similar molecules, but not through the query spectrum.** Paired differences in Tanimoto similarity and exact match of the first answer. Top: 32 measured SERS examples against 32 computed ones. Middle: query spectrum shown against removed. Bottom: the query molecule's own DFT spectrum among the examples, against the same entry with another molecule's DFT. Bars, 95% bootstrap intervals; n = 77, 77 and 43 spectra.

Replacing computed examples with measured ones raised similarity by 0.140. Removing the query spectrum from the prompt then changed nothing detectable (−0.007, −0.024 to +0.010). The spectrum still chose which examples were shown, so it helped through retrieval, but we find no evidence that the model read it.

## Discussion

The three approaches point the same way. A model can use correct labels but cannot yet produce them. It can use examples but mainly by copying. Its distribution often contains a better answer than the one it gives first. Learning to rank or verify answers is therefore a natural next step.

Several limits apply. Each trained model is one run. The in-context results use 100 molecules, too few to separate small differences in exact match. The 10,000-molecule models and the examples do not draw on the same amount of data: the examples come from a pool of 108,369 molecules. QM9S molecules are small and computed, and near relatives are easy to find. The similarity cap uses ECFP4, which can miss close relatives among molecules this small.

## In progress

- Fine-tuning with 0 to 32 examples in the prompt, to complete the comparison in Fig. 4.
- An RL reward that also scores the peak labels against DFT, used in training only.
- In-context runs on all 1,000 test molecules.
- More measured SERS spectra, with matching DFT.

## Methods

Setup, full tables and earlier analyses are in each folder: [SFT](1_sft/README.md), [ICL](2_icl/README.md) and [RL](3_rl/README.md). Data, splits and metrics are described in the [overview](../README.md#shared-methods).
