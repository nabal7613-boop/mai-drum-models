# Mai Drum Studio — model files

Model files that the Mai Drum Studio app downloads on first use.
Nothing else lives here.

## htdemucs-v1 · `htdemucs_embedded.onnx`

Drum separation model (HTDemucs, 4 stems) exported to ONNX.

| | |
|---|---|
| Size | 180,534,758 bytes |
| SHA-256 | `e5e425c17683f163a472462eb5f5a4ffcd11c31858d57fbd0833b012d8b88077` |

The app checks the size and SHA-256 before it uses the file.

### Source and license

- **HTDemucs** — Simon Rouard, Francisco Massa, Alexandre Défossez, *Hybrid Transformers for Music Source Separation* (ICASSP 2023).
  Code and pretrained models: <https://github.com/facebookresearch/demucs> — MIT License, © Meta Platforms, Inc. and affiliates.
- **ONNX export** — byte-for-byte copy of `htdemucs_embedded.onnx` from <https://huggingface.co/timcsy/demucs-web-onnx>
  (used by demucs-web, MIT License).

See [LICENSE](LICENSE).
