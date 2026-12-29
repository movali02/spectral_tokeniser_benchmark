# Language models that read vibrational spectra

**Infrared and Raman spectra carry the information needed to identify a molecule, but turning a spectrum into a structure still depends on expert interpretation. Large language models (LLMs) can be trained to write a molecule's SMILES string from its spectrum. Two questions decide how well this works: how the spectrum is written for the model, and how the model is taught to use it. This repository addresses each in turn, on the QM9S benchmark used by SpectraLLM (ref. 1). We find that naming the vibration behind each peak improves structure prediction more than any other change to the input. We then show that a model asked to supply those names itself does not recover the gain, whether by supervised fine-tuning or from examples in its prompt, and that reinforcement learning without them gives only small gains. When a model is given solved examples, it mostly copies them.**

| Part | Question | Main finding |
|---|---|---|
| **[1 · Tokenisation](1_tokenisation/README.md)** | How should a spectrum be written for a model? Text strings, bit fields for a diffusion model, audio spectrograms, and electrochemical SERS (EC-SERS) | Mean Tanimoto similarity of **0.570** with a mode label on each peak, against 0.448 without labels and 0.411 for SpectraLLM's format (1,000 test molecules, 108,369 training molecules) |
| **[2 · Teaching the model](2_llm_training/README.md)** | Can a model do without DFT labels? Supervised fine-tuning (SFT), in-context learning (ICL) and reinforcement learning (RL, GRPO) | No route matches the given labels. Copying the nearest example, with no model at all, scores **0.329**; an untrained 8B model shown the same 32 examples scores 0.282 (100 test molecules) |

<img src="2_llm_training/figures/regimes_same_100_molecules.png" alt="Every training regime on the same 100 test molecules" width="460">

**Fig. 1 | Every training regime on the same 100 test molecules.** Mean ECFP4 Tanimoto similarity between the first predicted molecule and the true one, from IR and Raman spectra together. An invalid SMILES scores 0. Colours give the regime: SFT on 108,369 molecules, SFT on 10,000 molecules, RL (GRPO), in-context learning with 32 examples, retrieval with no model, and an untrained model with no examples. The dashed line is a random training molecule (0.081, n = 1,000). Error bars, 95% bootstrap intervals over molecules, shown where they were computed. n = 100, except SpectraLLM format (99) and String, no labels (98).

## How the two parts connect

Part 1 establishes that mode labels are the most valuable part of the input. The labels come from density functional theory (DFT) on the known molecule, so they do not exist for a measured spectrum. Part 2 asks whether a model can manage without them.

```
Part 1   spectrum ──► string │ bits │ audio │ EC-SERS ──► model ──► SMILES
                        │
                        └─ mode labels give the largest gain, but need DFT
                                          │
Part 2                                    ▼
         SFT   the model writes its own labels, then the SMILES
         ICL   the model sees 32 solved examples and is not trained
         RL    the model is rewarded for its own good answers
```

## Shared methods

- **Data.** QM9S (ref. 2): 129,817 small organic molecules with computed IR and Raman spectra, of which 122,633 pass our checks. Training uses 10,000 molecules or all 108,369 eligible ones. There are 500 validation and 1,000 test molecules, taken from SpectraLLM's own split.
- **Target.** Stereo-free canonical SMILES.
- **Primary metric.** ECFP4 Tanimoto similarity (Morgan radius 2, 2,048 bits), from 0 (nothing in common) to 1 (identical fingerprints). Exact match is reported beside it.
- **Statistics.** Bootstrap over molecules, paired where two methods are compared. Each trained model is a single training run, so no interval covers variation between training seeds.
- **Hardware.** One NVIDIA L40S (48 GB).

## Repository layout

```
1_tokenisation/     1_strings/   2_bitstream/   3_audio/   4_ec_sers/
2_llm_training/     1_sft/       2_icl/         3_rl/
```

Each folder has a README written as a short article, with its figures. The string, bitstream and audio folders also hold their computed results. There is no code, model weights, QM9S files or experimental spectra.

## References

1. SpectraLLM. [arXiv:2508.08441](https://arxiv.org/abs/2508.08441).
2. Zou et al. QM9S. [*Nature Computational Science* (2023)](https://www.nature.com/articles/s43588-023-00550-y).
