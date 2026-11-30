# Mai Drum Studio — model files

Model files that the Mai Drum Studio app downloads on first use.
Nothing else lives here.

## spleeter4-v1 · `spleeter4_drums.onnx`

Drum separation model for the app's on-device drum split.
It is the **Spleeter 4stems** pretrained model (Deezer) converted to ONNX.

- Input `mag` `[1, 2, 512, 1536]` — stereo magnitude spectrogram of the mix
  (STFT 4096 / hop 1024, periodic Hann, 44.1 kHz; the first 1536 bins, i.e. the `4stems-16kHz` setting).
- Output `mask` `[1, 2, 512, 1536]` — drum ratio mask `drums² / (vocals² + drums² + bass² + other²)`,
  exactly as in Spleeter's `_build_masks` (separation exponent 2).

The STFT, masking and inverse STFT run in the app, following Spleeter's own code.

| | |
|---|---|
| Size | 157,466,756 bytes |
| SHA-256 | `ca33ffcf756d1ba7d9871c511c7fc0ea25e9555299f7d6a9854e6c3af1e8f30f` |

The app checks the size and SHA-256 before it uses the file.

### Source and license

- **Spleeter** — Romain Hennequin, Anis Khlif, Felix Voituret, Manuel Moussallam,
  *Spleeter: a fast and efficient music source separation tool with pre-trained models*, JOSS 5(50), 2154 (2020).
  Code and pretrained models: <https://github.com/deezer/spleeter> — MIT License, Copyright (c) 2019-present, Deezer SA.
  Weights: the `4stems` release (v1.4.0, `4stems.tar.gz`).
- **Conversion** — [`tools/convert.py`](tools/convert.py) rebuilds the four U-Nets in PyTorch from the TensorFlow checkpoint,
  checks them against TensorFlow's own ops (max difference about 1e-5) and exports ONNX (opset 17).

See [LICENSE](LICENSE).
