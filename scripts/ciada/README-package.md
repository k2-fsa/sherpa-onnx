# Ciada - neural forced alignment model

[Ciada](https://github.com/moglearn/ciada) v0.3.1 for the forced-alignment
support of [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). It is one model
for all languages.

## Usage

```bash
sherpa-onnx-fa \
  --model-type=ciada \
  --model-dir=./ciada-v0.3.1 \
  --lexicon=./ciada-v0.3.1/lexicon-en.txt \
  --wav=./ciada-v0.3.1/en.wav \
  --text="ask not what your country can do for you, ask what you can do for your country." \
  --out=./en.TextGrid
```

For other languages, see
https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/ciada/README.md

## Files

- `speech.onnx`: zipformer CTC model with IPA units
- `listen.onnx`: describes every step of 5 ms
- `pairs.onnx`: scores the changes between the phones of the lexicon
- `lexicon-en.txt`: English lexicon, 42k words
- `en.wav`: test wav

## License

The model is under Apache 2.0, see `LICENSE` and `NOTICE`. `lexicon-en.txt` is
the lexicon of `english-mfa-v3.1.0` in
https://github.com/k2-fsa/sherpa-onnx/releases/tag/fa-models. It is made from
the `english_mfa` dictionary v3.1.0 of
https://github.com/MontrealCorpusTools/mfa-models, which is under CC BY 4.0.
