[← Part 2: Teaching the model](../README.md) · [1 · SFT](../1_sft/README.md) · [2 · ICL](../2_icl/README.md) · **3 · RL**

# Reinforcement learning: can reward replace labels?

**Supervised training shows a model correct answers but never lets it learn from its own. We used group relative policy optimisation (GRPO, ref. 1), which samples several answers to each spectrum and reinforces those closest to the true molecule. Starting from a fine-tuned model (R0), this gave small but significant gains on single spectra and none that was significant on IR and Raman together. A second run applies the same reward to an untrained model with 32 examples in its prompt. It is still in progress, and its validation set is too small to support a conclusion.**

## RL from the fine-tuned model (R0)

Supervised fine-tuning only ever shows the model correct answers. It never practises on its own outputs, and its loss penalises a valid SMILES that is written differently from the target. **RL fixes both**: the model samples its own answers, and RDKit scores each answer on the molecule, with the same metric we report.

```
one prompt (spectrum, no mode labels)
   │  sample 8 answers from the policy
   ▼
SMILES₁ … SMILES₈ ──► reward rᵢ = Tanimoto + 0.25 × exact − 0.5 × invalid      (RDKit)
   │
   ▼
advantage Aᵢ = (rᵢ − group mean) / group std      the group mean replaces a value network
   │
   ▼
raise answers with A > 0, lower answers with A < 0;  KL penalty (β = 0.04) keeps the policy near T0
```

**Is there anything for RL to use?** We sampled T0 16 times per molecule (validation, 200 molecules, IR+Raman). The best of 16 answers is much better than the first: Tanimoto 0.26 → 0.45, exact match 3.3% → 14.5%. RL tries to move the first answer towards the best one.

**Why Tanimoto, not exact match, as the main reward.** With exact match only, 88.5% of T0's groups of 8 would contain no correct answer, so every reward in the group would be 0 and nothing would be learned. With Tanimoto, the best of 8 is 0.15 above the group mean for T0, so almost every group gives a signal.

![RL headroom, R0 results on test, and the narrowing of samples](figures/rl_grpo.png)

**Fig. 1 | RL sharpens the model's answers.** **a**, Best-of-*k* Tanimoto similarity for T0 on validation. **b**, Gain of R0 over T0 on 1,000 test molecules, with 95% intervals. **c**, Number of different molecules in 16 answers.

**First run (R0: GRPO from T0, prompts from the 10,000 SFT training molecules):**

| Test condition | R0 − T0, Tanimoto | 95% interval | Significant |
|---|---|---|---|
| IR | +0.014 | +0.007 to +0.022 | yes |
| Raman | +0.010 | +0.002 to +0.018 | yes |
| IR+Raman | +0.006 | −0.005 to +0.016 | no (Holm p = 0.48) |

- **RL gives the only gain over T0 without mode labels.** Every SFT route in the [trace experiments](../1_sft/README.md) scored below T0; R0 is above T0 in all three conditions, significantly on single spectra. R0 beats T2 in every condition and beats T1N by 0.078.
- **It sharpens; it does not add new chemistry.** R0 samples fewer different molecules (5.4 against 7.9 in 16 samples). The first answer improves (+0.009), but the best of 16 falls (−0.022). Exact match on IR+Raman: 2.2% against 1.8% (not significant).
- **The gain stops after about 100 RL steps,** most likely because the RL prompts were molecules T0 had already seen in SFT. The reward rose mostly on molecules the model half-remembers: on training prompts, exact match went from 6.8% to about 11–13%; on validation, only from 1.8% to 2.0%.
- **RL from the trace model (R1) was not run.** T1N did not pass the gate we set in advance (for example, mean Tanimoto within 0.02 of T0 and best-of-8 ≥ 0.38).
- **Next:** RL on molecules that SFT did not see, so that the reward comes from new spectra, as at test time.

## RL on in-context prompts (preliminary)

The best of 16 in-context answers is much better than the first ([ICL](../2_icl/README.md)), so there is something for RL to select. Here GRPO trains a new LoRA on Qwen3-8B with X2 prompts: 32 examples, then peak labels, then the SMILES. There is no SFT in this arm.

| Setting | Value |
|---|---|
| Reward | Tanimoto + 0.25 × exact; −0.5 for an invalid answer, or one without peak labels |
| Sampling | 8 answers per prompt, 2 prompts per step, temperature 1.0 |
| Update | AdamW on the LoRA, learning rate 1e-5, KL weight 0.04 |
| Prompts | 2,000 training molecules, capped at 26,000 tokens; the cap keeps 58%, biased towards small molecules |

| Step | Tanimoto | Exact match | Valid |
|---|---|---|---|
| 0 | 0.285 | 2 / 48 | 95.8% |
| 25 | 0.270 | 1 / 48 | 93.8% |
| 125 | 0.313 | 1 / 48 | 95.8% |

**Table 1 | Validation during training.** 48 held-out molecules, which serve to monitor the run and not to report a result.

- **Similarity has risen; exact match has not.** With 48 molecules, one exact match more or less is noise.
- **Not yet tested.** No checkpoint of this run has been scored on the test molecules.
- **What a gain would have to show.** It should beat the same model before RL, and by more than it beats a control with shuffled examples. Similarity should also be read against kNN-1 (0.329), which uses no model.

**Next.** A reward term that scores the written peak labels against DFT. DFT is needed only in training, so the trained model could still be used on measured spectra. The term is written but has not been run.

## References

1. Shao et al. DeepSeekMath. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300).
