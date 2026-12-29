[← Part 2: Teaching the model](../README.md) · **1 · SFT** · [2 · ICL](../2_icl/README.md) · [3 · RL](../3_rl/README.md)

# Supervised fine-tuning: can a model write its own mode labels?

**Computed mode labels improve structure prediction but are not available for measured spectra. We trained a model to write the labels itself before giving the molecule. Its score fell from 0.247 to 0.160. Tests in which the labels were edited show that the model relies on them, so the loss comes from wrong labels and not from ignoring them. A small graph encoder assigns modes more accurately than the LLM in a provisional comparison.**

## The model follows its labels but writes poor ones

A gold trace is built from the DFT labels. The model learns to write it in its think block, with no labels in the input. At test time it must write the labels itself.

```
input:   our string, no mode labels                      (simplified)
output:  <think>
           [assign]  1026 | C–O stretching        one line per peak
                     2950 | C–H stretching
           [groups]  alcohol: present, nitrile: absent, …
           [counts]  rings 0, unsaturations 1, C–H(sp3) 5
         </think>
         SMILES
```

| Arm | What the model writes | Purpose |
|---|---|---|
| T0 | SMILES only (= `B_modes_off`) | Baseline: no labels anywhere |
| T1 | trace, then SMILES | Main arm: the SMILES can read the trace |
| T2 | SMILES, then trace | Control: same supervision, but the SMILES cannot read the trace |
| T1N | as T1, trained on traces with T1-like errors (masked from the loss) | Fix for exposure bias |

![Reasoning-trace results and the edit test](figures/trace_results.png)

**Fig. 1 | A self-written trace lowers the score, but the model follows the trace it is given.** **a**, Mean Tanimoto similarity on 1,000 test molecules (IR+Raman) for T1, T1N, T2, T0, R0 and the string with DFT labels. **b**, Similarity to the true molecule when T1 is given its own trace, the correct trace or another molecule's trace (200 validation molecules).

- **A self-written trace lowers the score.** T1 scores 0.160 against 0.247 for T0 (−0.087, 95% interval −0.097 to −0.077). T2 is close to T0 (−0.014).
- **The model does reason through its trace.** With the gold trace written into its think block, T1 scores 0.340, almost the score of our full string (0.349). With another molecule's trace, it predicts that other molecule (Tanimoto 0.336 to it, 0.078 to the true one). Deleting or adding one functional group in the trace changes 79–91% of the answers.
- **The weak point is writing the labels.** T1 gets the first label component right for 36% of peaks (IR+Raman), and lists exactly the right set of functional groups for 32% of molecules. For IR, its labels are at about the level of a lookup table on peak position ([below](#a-graph-encoder-assigns-modes-better-provisional)).
- **Noisy-trace training (T1N) does not fix it.** It makes the model trust its trace less (+0.014 over T1), not write a better one; it is still 0.073 below T0.
- T1, T2 and T1N trained for 2 epochs, T0 for 3 (epoch 3 added about +0.01 for T0). One run per arm.

<img src="figures/label_order_paired.png" alt="Paired differences" width="460">

**Fig. 2 | Paired differences between methods.** SFT on 10,000 molecules (n = 1,000) and in-context learning (n = 100). Points, means; bars, 95% bootstrap intervals over molecules.

## A graph encoder assigns modes better (provisional)

The trace experiments showed that an LLM reading peaks as text cannot assign modes well. A graph encoder can look at all peaks of a molecule together: the label of one peak depends on the other peaks (for example, an O–H stretch elsewhere makes a 1026 cm⁻¹ peak more likely to be C–O stretching).

```
peaks ──► nodes (peak position, log intensity, present flag)
          ├─ IR state     ─┐  attention between peaks, biased by the gap Δν
          └─ Raman state  ─┘  (fine 0–300 cm⁻¹ + coarse 0–2000 cm⁻¹ RBF), 4 layers, shared weights
                 │
                 ▼  masked mean over the two states (the multi-state pattern of gRNAde)
          per peak:      mode-label logits
          per molecule:  embedding matched to the molecule's fingerprint (retrieval)
          next:          one soft token per peak into Qwen3-8B, which writes labels, then SMILES
```

The design follows the multi-state encoder of [gRNAde](https://github.com/chaitjo/geometric-rna-design) (Joshi et al., ICLR 2025), with IR and Raman as two labelled states. There are no 3D vectors, so there are no GVP layers. 128 dimensions, 4 layers, 4 heads, 0.82M parameters.

![Graph encoder retrieval and mode-label accuracy](figures/graph_encoder.png)

**Fig. 3 | A graph encoder for spectra.** **a**, Retrieval of the true molecule among 500 candidates from the spectrum alone (`G_off`) and with DFT labels (`G_on`), three seeds. **b**, Share of peaks labelled correctly by a frequency lookup, T1 and the graph head.

- **Retrieval (5,000 molecules: 4,000 / 500 / 500, 3 seeds, 500 candidates).** From the spectrum only (`G_off`), the true molecule is in the top 5 for 70% of test molecules (IR+Raman). With DFT labels as input (`G_on`, an upper bound) this rises to 86%. The gap is what learned labels could recover.
- **Mode labels (provisional).** The graph head labels 45% of IR+Raman peaks correctly, against 36% for T1 (Qwen3-8B) and 33% for a lookup table on peak position. It is best in all three conditions.
- **Not yet a fair comparison.** The graph trained on 4,000 molecules, T1 on 10,000; the graph was scored on 500 of the 1,000 test molecules and counts peaks slightly differently. A matched run (same 10,000 training molecules, T1's exact peaks, T1's scorer) is in progress. If the graph head does not beat T1 there, we stop before LLM training.
- **Next:** feed the frozen encoder to Qwen3-8B as one soft token per peak, alone (G-T1) or with the string (GS-T1), trained on T1's exact target. Scored with T1's scorer, with a swap test to check that Qwen uses the graph tokens.

SFT on the four text formats, at 10,000 and 108,369 molecules, is in [Strings](../../1_tokenisation/1_strings/README.md).
