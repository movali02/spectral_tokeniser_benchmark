[← Overview](../README.md) · **Part 1: Tokenisation** · [Part 2: Teaching the model →](../2_llm_training/README.md)

# How should a spectrum be written for a model?

**A language model never sees a spectrum. It sees tokens, and the choice of tokens decides what it can learn. We compare four ways to write a vibrational spectrum: a structured text string for a pretrained LLM, fixed-width bit fields for a diffusion model, a spectrogram for the audio encoder of a speech model, and an extension of the last to electrochemical surface-enhanced Raman spectroscopy (EC-SERS), where the spectrum changes with applied potential. A string that names the vibration behind each peak performs best. Most of its advantage comes from the names, not from the format. Bit fields are competitive only when the diffusion model writes a valid molecule, which it does 44% of the time. The audio and EC-SERS routes are built, but their main tests have not yet been run.**

| Tokenisation | Model | Best result, IR+Raman | Status |
|---|---|---|---|
| [1 · String](1_strings/README.md) | Qwen3-8B + LoRA | Tanimoto 0.570 on test, 108,369 training molecules | Complete |
| [2 · Bitstream](2_bitstream/README.md) | Bit diffusion (CoBit), 41M, from scratch | Tanimoto 0.148 on validation; 0.335 on valid outputs | First results |
| [3 · Audio](3_audio/README.md) | Step-Audio-2-mini + LoRA | Text-only baseline, 0.190 on validation | Audio arms in progress |
| [4 · EC-SERS](4_ec_sers/README.md) | Qwen2.5-7B (strings); Step-Audio-2-mini (audio) | 58 of 174 static SERS spectra named correctly | Preliminary |

These rows use different test sets and training sizes, so they cannot be ranked against each other. Fig. 2 gives the like-for-like comparison.

## Results

### Naming the vibrations gives the largest gain

![Tanimoto and exact match at 10,000 and 108,369 training molecules](1_strings/figures/scale_10k_vs_108k.png)

**Fig. 1 | The labelled string outperforms SpectraLLM's format at both training sizes.** Mean ECFP4 Tanimoto similarity and exact match on 1,000 test molecules, for SpectraLLM's format (A) and our string with mode labels (`B_modes_on`), after training on 10,000 or 108,369 molecules.

We wrote the same peaks in several text formats and fine-tuned one Qwen3-8B model on each. With 108,369 training molecules, our string with mode labels reached a similarity of 0.570 and named the exact molecule 34.0% of the time. SpectraLLM's format, trained in the same way, reached 0.411 and 16.9%. Of the 0.159 difference, 0.037 came from the format and 0.122 from the labels. With 10,000 molecules the split was 0.012 and 0.102. The labels are computed from the known molecule, so this result measures what correct assignments are worth. It is not a score that could be obtained on an unknown sample.

### A diffusion model reads bit fields but struggles to write valid molecules

![Validity and Tanimoto for the bitstream and the string arms](2_bitstream/figures/bits_vs_strings.png)

**Fig. 2 | Bit fields and strings on the same validation molecules.** Share of valid SMILES, and mean Tanimoto similarity over all outputs and over valid outputs only, for the bitstream and three string formats. IR+Raman, n = 500.

Giving every field of the string a fixed number of bits avoids splitting numbers into arbitrary text tokens. A 41M-parameter bit diffusion model trained from scratch on these fields scored 0.148, against 0.357 for the labelled string. Most of the gap is grammar: only 44% of its outputs were valid SMILES. On valid outputs it scored 0.335, close to the labelled string (0.368) and above both strings without labels (0.232 and 0.243). The bitstream also carries mode labels, so its fair comparator is the labelled string.

### A spectrum can be passed to a speech model as a spectrogram

![One molecule's spectra and their spectrogram views](3_audio/figures/audio_view_example.png)

**Fig. 3 | A static spectrum written as a spectrogram.** IR and Raman spectra of one molecule and their [128, 814] views, with logarithmic and linear scaling. A window slides along the spectrum, so each peak draws a diagonal line.

The spectrogram keeps peak shapes and weak features that a peak list discards. So far only the text baseline on the speech model has finished (0.190 after 1,000 training molecules, against 0.081 for a random molecule). Whether the model can read the spectrogram itself is not yet known.

### EC-SERS has a real time axis, which suits an audio encoder

![EC-SERS pipeline](4_ec_sers/figures/pipeline.svg)

**Fig. 4 | From an EC-SERS recording to audio tokens.** Each complete potential cycle is cut out, resampled onto a fixed potential grid, binned into two wavenumber bands and passed to a frozen audio encoder. Solid boxes are built and tested on synthetic data; dashed boxes are planned.

A static spectrum has no time axis, so one has to be invented. An EC-SERS recording has one: the spectrum changes as the potential is swept. Rows become wavenumber and columns become potential, with no sliding window. As a first step on measured data, strings of static SERS spectra let a fine-tuned LLM name 58 of 174 test spectra (33%), against 12 of 174 (7%) from raw spectra. This result is preliminary, and [its limits matter](4_ec_sers/README.md#limitations).

## Discussion

Among the text strings, what the tokens say mattered far more than how they were laid out. This moves the problem from formatting to labelling: the most useful tokens are the ones a measured spectrum does not supply. [Part 2](../2_llm_training/README.md) asks whether a model can produce them.

Three limits apply. Each model was trained once, so the small format-only gain (0.012 at 10,000 molecules) should not be relied on. The benchmark spectra are computed, not measured. The bitstream and audio models saw far less pretraining or training data than the best string model, so these comparisons test complete systems and not the token format alone.

## Methods

Details, full tables and file lists are in each folder: [strings](1_strings/README.md), [bitstream](2_bitstream/README.md), [audio](3_audio/README.md) and [EC-SERS](4_ec_sers/README.md). Data, splits and metrics are described in the [overview](../README.md#shared-methods).

## References

1. SpectraLLM. [arXiv:2508.08441](https://arxiv.org/abs/2508.08441).
2. Batzolis et al. CoBit / BitstreamDiffusion. [github.com/GBATZOLIS/BitstreamDiffusion](https://github.com/GBATZOLIS/BitstreamDiffusion).
3. Step-Audio 2. [arXiv:2507.16632](https://arxiv.org/abs/2507.16632).
