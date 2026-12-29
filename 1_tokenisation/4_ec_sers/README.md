[← Part 1: Tokenisation](../README.md) · [1 · Strings](../1_strings/README.md) · [2 · Bitstream](../2_bitstream/README.md) · [3 · Audio](../3_audio/README.md) · **4 · EC-SERS**

# Tokenising measured and electrochemical SERS

**Surface-enhanced Raman spectroscopy (SERS) can detect molecules at low concentration, and sweeping the electrode potential (EC-SERS) adds a second dimension, because bands change as molecules adsorb, reorient or react. This folder describes two ways to pass such data to a language model: a structured string for a static SERS spectrum, and a spectrogram for one full potential cycle. Strings gave a higher accuracy than raw spectra in a first test (33% against 7%), but the predictions were concentrated in a few classes. The EC-SERS pipeline is built and has been tested on synthetic data only.**

> **Status: preliminary.** Numbers here are from exploratory runs and have not been repeated.

## Results

### Strings help a language model name static SERS spectra

Each measured spectrum was written as a JSON string: acquisition settings, substrate, peak counts per 250 cm⁻¹ window, and one record per peak with its start, centre, end, intensity and, where known, its assignment. The set holds 869 strings: 20 amino acids, 9 indole-related molecules, and 840 spectra from *E. coli* samples supplemented with one of the 20 amino acids. The task was to name the molecule or the supplement.

| Input | Model | Correct | Accuracy |
|---|---|---|---|
| Raw spectrum | Qwen, fine-tuned (about 900 spectra in all) | 12 / 174 | 7% |
| SERS string | Qwen2.5-7B-Instruct, fine-tuned (869 strings in all) | 58 / 174 | 33% |

<img src="figures/sers_string_class_counts.png" alt="Predicted and true labels for the SERS strings" width="620">

**Fig. 1 | The string model concentrates its predictions in a few classes.** Number of test spectra per molecule by true label and by predicted label, n = 174. Threonine and cysteine make up 110 of the 174 predictions. Nine of the 22 classes present in the test set were never predicted correctly.

### One potential cycle becomes one spectrogram

![EC-SERS pipeline](figures/pipeline.svg)

**Fig. 2 | From an EC-SERS recording to audio tokens.** A recording holds about 249 spectra of 1,600 points, one every 1.2 s, while the potential is cycled between +0.5 V and −1.0 V. Solid boxes are built and tested on synthetic data; dashed boxes are planned.

1. **Cut.** The recording is cut at each upper vertex (+0.5 V). Only complete cycles are kept, four per recording, with about 50 spectra each.
2. **Resample.** Each cycle is interpolated onto a fixed potential grid, so that frame *k* has the same potential in every cycle. With F = 200 frames, about three in four frames are interpolated, not measured. F = 48 would keep close to one frame per measured spectrum.
3. **Bin.** Two views are made with 128 channels each: a full band (120–1,420 cm⁻¹, 10.2 cm⁻¹ per channel) and a zoom band (600–856 cm⁻¹, 2.0 cm⁻¹ per channel). The zoom band covers the ring-breathing region of adenine and cytosine.
4. **Encode.** The frozen encoder and adaptor of Step-Audio-2-mini turn each view into 25 tokens, so one cycle costs 50 tokens. Each token spans about 0.12 V.
5. **Add priors.** Experimental conditions enter as text. The potential and the sweep direction are added to each audio token.

This view differs from the one used for [static spectra](../3_audio/README.md). There, a window slides along the wavenumber axis and a channel has no fixed meaning. Here, a channel is always the same wavenumber and a frame is always the same potential.

## Limitations

- **Class collapse.** The 33% accuracy comes from a model that favours a few answers. It should not be read as reliable recognition of 20 amino acids.
- **Possible label leakage.** The string records contain a culture-medium field that names the supplement. We have not confirmed that this field was removed from the prompts, so the result needs to be repeated with it removed.
- **Replicates.** We have not verified that replicate spectra of one sample were kept on one side of the split.
- **Few molecules.** The EC-SERS recordings cover too few molecules to train structure prediction. We plan to use them for evaluation.
- **No result on EC-SERS yet.** The encoder was trained on speech. Whether its tokens keep the spectral information is untested.

## Next

- Repeat the string test without the medium field, split by sample.
- Compare audio tokens with peak features on a small task (analyte and concentration), leaving out one substrate at a time.
- Choose F, and normalise each recording so that tokens encode the molecule and not the substrate.

Raw spectra and recordings are not redistributed.

## References

1. Step-Audio 2. [arXiv:2507.16632](https://arxiv.org/abs/2507.16632).
