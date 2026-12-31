# Ciada - neural forced alignment model

This is the model of [Ciada](https://github.com/moglearn/ciada) v0.3.1 for
`sherpa-onnx-fa --model-type=ciada` and the forced-alignment APIs of
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). It is one model for all
languages. The phones in the lexicon are IPA.

The files are made by `scripts/ciada/export.py` of sherpa-onnx from the Python
package `ciada`.

## Files

- `speech.onnx`: zipformer CTC model with IPA units
- `listen.onnx`: describes every step of 5 ms
- `pairs.onnx`: scores the changes between the phones of the lexicon. Its
  metadata contains the phone features

## Usage

You need a lexicon with IPA phones. The one in `english-mfa-v3.1.0.tar.bz2` at
https://github.com/k2-fsa/sherpa-onnx/releases/tag/fa-models works as it is, and
that package also has the recording that is used here:

```bash
sherpa-onnx-fa \
  --model-type=ciada \
  --model-dir=./ciada-v0.3.1 \
  --lexicon=./english-mfa-v3.1.0/lexicon.txt \
  --wav=./english-mfa-v3.1.0/en.wav \
  --text="ask not what your country can do for you, ask what you can do for your country." \
  --out=./en.TextGrid
```

See https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/ciada/README.md
for other languages and for what is not supported.

## License

Apache 2.0. See `LICENSE` and `NOTICE`.
