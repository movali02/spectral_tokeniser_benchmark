[← Part 2: Teaching the model](../README.md) · [1 · SFT](../1_sft/README.md) · **2 · ICL** · [3 · RL](../3_rl/README.md)

# In-context learning: what does a model take from solved examples?

**An LLM can be shown solved examples in its prompt instead of being trained. We gave Qwen3-8B 32 spectra with their answers and asked for the peak labels (X1) or the molecule (X2, X2r, X3) of a new spectrum. Similar examples raised its scores greatly, but a rule that copies the nearest example did as well or better on both tasks. The model copies its examples, ranks them poorly and rarely gives a correct label that is not among them. On measured SERS spectra we found no evidence that it reads the query spectrum.**

## From spectrum to molecule

| Method | First answer | 95% interval | Best of 16 | Exact, first | Exact, best of 16 | Valid | Copied |
|---|---|---|---|---|---|---|---|
| kNN-1 (copy the nearest, no model) | **0.329** | 0.302 to 0.356 | – | 0% | 0% | 100% | – |
| X3: SMILES | 0.282 | 0.261 to 0.302 | 0.462 | 0.9% | 5% | 98.3% | 87.7% |
| X2: labels, then SMILES | 0.258 | 0.235 to 0.282 | 0.473 | **2.8%** | **13%** | 91.4% | 42.8% |
| X2r: SMILES, then labels | 0.252 | 0.231 to 0.274 | 0.465 | 1.7% | 11% | 91.8% | 44.7% |
| kNN-16 (the 16 nearest, no model) | 0.240 | 0.228 to 0.253 | 0.475 | 0% | 0% | 100% | – |
| X3-zero: no examples | 0.056 | 0.050 to 0.062 | 0.151 | 0% | 0% | 64.1% | – |

Tanimoto similarity unless stated. "Copied" is the share of valid answers that match an example exactly. Qwen3-8B, thinking on, 100 test molecules, 16 answers each, IR+Raman. The true molecule is never among the examples.

- **Copying beats the model.** X3 is 0.047 below kNN-1 on the same molecules (95% interval −0.072 to −0.023).
- **The model ranks its examples poorly.** 1,380 of X3's 1,600 answers copy an example exactly, but only 12.8% copy the nearest. The median copied example is the fifth.
- **Writing labels first does not help.** X2 and X2r differ only in order, and tie (+0.007, −0.006 to +0.021).
- **Training on the same pool is much better.** X3 is 0.134 below the unlabelled string model trained on 108,369 molecules (−0.188 to −0.084), and level with T0, trained on 10,000 (+0.020, −0.016 to +0.054).

<img src="figures/pass1_best16.png" alt="First answer against best of 16" width="460">

**Fig. 1 | The best of 16 answers is well above the first.** Mean Tanimoto similarity, n = 100. The best of 16 is an oracle that needs the true molecule. For retrieval, the points are kNN-1 and the best of the 16 nearest.

<img src="figures/similarity_cap.png" alt="Effect of removing similar examples" width="460">

**Fig. 2 | Removing close relatives costs the model and the copying rule about the same.** Mean Tanimoto similarity of the first answer with all examples, and with examples above Tanimoto 0.30 to the true molecule removed. Error bars, 95% bootstrap intervals; n = 100. With the cap, X3 stays below kNN-1 (−0.033, −0.046 to −0.021) and exact matches fall to zero.

## Examples in the prompt of a fine-tuned model

| Prompt | Thinking | First answer | Exact, first | Exact, best of 16 |
|---|---|---|---|---|
| Spectrum only | off | **0.457** | **21.7%** | **57%** |
| Spectrum only | on | 0.219 | 0.8% | 8% |
| With 32 examples | off | 0.254 | 2.2% | 13% |
| With 32 examples | on | 0.269 | 2.0% | 12% |

Model: the unlabelled string (`B_modes_off`), fine-tuned on 108,369 molecules; the same 100 molecules. The average over 16 answers here (0.457) differs from the single answer per molecule in Part 2, Fig. 1 (0.418, 98 molecules).

<img src="figures/context_controls.png" alt="What the context does to the fine-tuned model" width="460">

**Fig. 3 | The examples, not the length of the prompt, lower the score.** Mean Tanimoto similarity, thinking off, given the spectrum only, the preamble with no examples, unrelated prose of matched length, 32 similar examples, or 32 examples from another query (shuffled). The dashed line is kNN-1.

- **Thinking hurts a model that was not trained to think.** Exact matches fall from 21.7% to 0.8%. For X2, thinking changed no accuracy measure significantly.
- **Open point.** The model never saw examples in training, so part of the loss may be an unfamiliar format.

## Measured spectra

**Measured Raman and SERS, computed examples.** On 27 measured spectra (20 SERS of amino acids, 6 Raman of acids, 1 SERS of adenine), X3 scored 0.062 with no exact match. kNN-1 scored 0.045 and the kNN-16 average 0.057. All are below the 0.081 that a random training molecule scores on computed spectra.

**Measured SERS, measured examples.** We then drew the examples from measured SERS: 77 spectra of 70 molecules, 21 on gold and 56 on silver (ref. 1). Thinking off, 16 answers each.

<img src="figures/measured_sers_paired.png" alt="Paired contrasts on measured SERS" width="460">

**Fig. 4 | Measured examples give more similar molecules, but not through the query spectrum.** Paired differences in Tanimoto similarity and exact match; bars, 95% bootstrap intervals; n = 77, 77 and 43 spectra.

- **Measured examples raise similarity** by 0.140 (0.116 to 0.165), but not exact matches (+0.003, −0.002 to +0.010).
- **No evidence that the model reads the spectrum.** Removing the query spectrum changed similarity by an amount within error. The spectrum still selected the examples.
- **No evidence that DFT helps.** Showing the molecule's own DFT spectrum was no better than showing another molecule's in its place. In both cases the true SMILES is in the prompt, so these two arms are controls and not predictions.
- **Copying still wins.** kNN-1 scored 0.339 against 0.279 for the model on the gold spectra, and 0.245 against 0.156 on the silver spectra.
- **Caveat.** 5% of answers reached the 1,024-token limit and count as invalid, unevenly across arms (2.6% to 8.2%).

## From spectrum to peak labels (X1)

The SFT study trains a model to write mode labels. Here we ask a question that comes first: is the correct labelling already in the output distribution of an untrained LLM? Qwen3-8B, and later Qwen3-32B (thinking on, no fine-tuning), gets the IR and Raman peaks of an unseen molecule. It writes the `[assign]` and `[groups]` blocks of the T1 trace, without `[counts]`. It sees either no examples (zero-shot) or 32 solved examples.

```
32 solved examples (peaks + DFT labels)     ┐
   similar: the 32 nearest spectra          │
   diverse: 32 fixed, spread-out spectra    ├──► Qwen3-8B, thinking on ──► [assign]  one label per peak
query peaks (IR + Raman, no labels)         ┘    16 samples per query       [groups]  functional groups
                                                                       ──► score: first sample (pass@1),
                                                                           best of k samples (best@k)
```

Each peak gets a graded score: 1 for the exact label component, 0.75 for the same atoms and the same mode family, 0.5 for the same family with a shared atom, 0.25 for the same atoms in another family. A missing line scores 0. We also report exact match. best@k is the expected best of k samples: an oracle upper bound, not a usable prediction.

![Baselines with no reasoning: kNN on the 32 examples and a lookup on the training pool](figures/icl_baselines.png)

- **Copying from similar spectra is a strong baseline.** A kNN that copies the label of the nearest peak in the 32 most similar examples scores 0.774 (34% exact). With the 32 diverse examples it scores 0.585 (17% exact). A lookup on peak position over the whole training pool scores 0.634 (18% exact).

![Zero-shot Qwen3-8B: pass@1 and best@k against the baselines](figures/icl_zero_shot_8b.png)

- **Zero-shot, Qwen3-8B is below every baseline.** It scores 0.556 for the first sample (12% exact). The best of 16 samples reaches 0.626 (19% exact), still below the pool lookup. 99% of samples give a well-formed answer.

![Functional-group balanced accuracy per method and per group](figures/icl_groups.png)

- **Functional groups.** Groups derived from the gold labels by rules reach a balanced accuracy of 0.888; kNN on similar examples 0.873; zero-shot Qwen3-8B 0.718.
- 100 test molecules (2,163 peaks), examples drawn from 108,369 training molecules. vLLM with prefix caching, FP8 weights and FP8 KV cache, 16,384-token answer budget. The 32-example prompts need up to 35,312 tokens, so they use YaRN ×2; the zero-shot arm is run again with YaRN so the comparison is fair. 16 samples per query for Qwen3-8B, 8 for Qwen3-32B.

### In-context results: 32 examples, Qwen3-8B and Qwen3-32B

![In-context arms for Qwen3-8B and Qwen3-32B: best@k and group accuracy against the no-LLM baselines](figures/icl_in_context.png)

| Exact match (IR+Raman) | Copy baseline | Qwen3-8B, 1 answer | Qwen3-8B, best of 16 | Qwen3-32B, 1 answer | Qwen3-32B, best of 8 |
|---|---|---|---|---|---|
| No examples (zero-shot) | 0.179 (pool lookup) | 0.111 | 0.187 | – | – |
| 32 diverse examples | 0.170 | 0.149 | 0.284 | 0.128 | 0.220 |
| 32 similar examples | 0.342 | 0.334 | 0.451 | 0.354 | 0.444 |

Copy baseline: kNN on the same 32 examples. Zero-shot is the YaRN run (the native-context run gives 0.115, so YaRN changes little).

- **The examples matter, and similar ones most.** Exact match rises from 0.11 with no examples to 0.15 with diverse examples and 0.33 with similar examples.
- **One answer ties with copying.** With similar examples, Qwen3-8B scores 0.334 (95% CI 0.307–0.364) and Qwen3-32B 0.354 (0.326–0.384), against 0.342 for kNN. On the graded score, both are still below kNN (0.720 and 0.754, against 0.774).
- **Functional groups.** With similar examples, 0.886 (8B) and 0.909 (32B), against 0.873 for kNN and 0.888 for the rule on gold labels.
- **Better answers exist, but the model does not choose them.** The majority label of 16 answers reaches 0.364, slightly above copying; the best of 16 (an oracle) reaches 0.451.
- **Model size helps little.** 32B adds about +0.02 with similar examples. With diverse examples, its exact match falls (0.128) while its graded score rises to kNN's level: it names the right kind of mode in other words.

### Is the copy baseline just copying the same peak?

![Leakage check and kNN exact match by copy distance and by analogue closeness](figures/icl_analogue_check.png)

- **A peak at the same position is often a different mode.** kNN on similar examples copies from a peak at the same position for 61% of query peaks, but only 38% of those copies are exactly right (12% with diverse examples).
- **No leakage.** No test molecule, or a stereo copy of it, is in the pool. The closest similar example has a median Morgan Tanimoto of 0.50 to its query.
- **Close relatives explain about one third of copying's advantage.** When every pool molecule with Tanimoto ≥ 0.3 to the query is removed, kNN falls from 0.342 to 0.290 exact, still well above the lookup by position (0.179).

### Does the LLM fix copying's mistakes?

![Qwen3-8B and Qwen3-32B against kNN on the same examples: rescue and damage](figures/icl_rescue_damage.png)

- **The LLM does not copy the nearest peak:** it agrees with kNN on only 33% of peaks.
- **With one answer, it breaks more than it fixes.** It fixes 17% of kNN's mistakes and breaks 37% of kNN's correct labels (similar examples); the two cancel. With the majority of 16 answers, it fixes 19.5% and breaks 31%.
- **Below 1,500 cm⁻¹ (42% of peaks), both methods are weak** (about 10% exact), and the LLM breaks more than half of kNN's few correct labels.

### Can the LLM go beyond its examples?

![Where the LLM's labels come from, and exact match by source](figures/icl_label_source.png)

![pass@k and best@k on peaks whose correct label is, or is not, in the examples](figures/icl_beyond_context.png)

| Exact match, 1 answer | Correct label in the examples | Correct label NOT in the examples |
|---|---|---|
| Qwen3-8B, similar | 0.394 (83% of peaks) | **0.005** (17%) |
| Qwen3-32B, similar | 0.419 | **0.006** |
| Qwen3-8B, diverse | 0.227 (62%) | **0.021** (38%) |
| Qwen3-32B, diverse | 0.197 | **0.018** |
| Qwen3-8B zero-shot, split by the diverse examples | 0.171 | **0.017** |

- **Almost every correct answer is a label from the examples:** 99.8% with similar examples, about 95% with diverse examples.
- **Recombining is the main failure.** 12–27% of answers combine parts of the example labels into a new label; these are almost never right (0.6–1.4%).
- **Where the correct label is not in the examples, the model is right only 0.5–2% of the time**, the same as zero-shot on the same peaks (1.7%). Even any of 16 answers covers only 2.8% of these peaks with similar examples.
- **In short:** in-context learning finds and chooses labels from the examples; it does not create new correct ones. The examples set a ceiling: 83% of peaks have their label in the similar examples, 62% in the diverse examples.
- **Next:** the LLM with the Tanimoto cap at 0.3; examples chosen to cover more labels; answers restricted to whole labels; a better way to choose among answers (verifier or RL).

## References

1. Sherman et al. A surface-enhanced Raman spectroscopy database of 63 metabolites. [*Talanta* **210**, 120645 (2020)](https://doi.org/10.1016/j.talanta.2019.120645).
