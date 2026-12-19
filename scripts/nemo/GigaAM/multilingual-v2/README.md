---
license: mit
language: [en, ru, hy, az, ba, be, nl, fr, ka, de, it, kk, ky, pl, pt, ro, es, tg, tt, tk, uz]
tags: [onnx, sherpa-onnx, automatic-speech-recognition]
---

# GigaAM Multilingual-v2 offline RNN-T

This is the formatted-text RNN-T head of
[GigaAM Multilingual-v2](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2),
exported for sherpa-onnx's offline NeMo decoder. Choose FP32 or INT8.
The INT8 package quantizes the encoder's MatMul weights. Its
decoder and joiner are FP32.

Each precision has one `encoder.onnx` for all 21 languages. Both support
English (`en`), Russian (`ru`), Armenian (`hy`), Azerbaijani (`az`),
Bashkir (`ba`), Belarusian (`be`), Dutch (`nl`), French (`fr`),
Georgian (`ka`), German (`de`), Italian (`it`), Kazakh (`kk`),
Kyrgyz (`ky`), Polish (`pl`), Portuguese (`pt`), Romanian (`ro`),
Spanish (`es`), Tajik (`tg`), Tatar (`tt`), Turkmen (`tk`), and Uzbek (`uz`).
Keep `encoder.weights.data` beside the FP32 graph. The INT8 encoder
contains its weights. Keep each precision in its own directory.

## Download and verify

The GitHub [asr-models release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models)
provides one archive and checksum per precision. For example, download the INT8
archive and its `.SHA256SUMS` file, then run:

```bash
d=sherpa-onnx-nemo-transducer-punct-giga-am-multilingual-v2-2026-12-04-int8
shasum -a 256 -c "$d.tar.bz2.SHA256SUMS"
tar -xjf "$d.tar.bz2"
(cd "$d" && shasum -a 256 -c SHA256SUMS)
```

For FP32, use the same commands with the `-int8` suffix removed from `d`.
On Hugging Face, choose the [FP32 repository](https://huggingface.co/csukuangfj/sherpa-onnx-nemo-transducer-punct-giga-am-multilingual-v2-2026-12-04)
or the [INT8 repository](https://huggingface.co/csukuangfj/sherpa-onnx-nemo-transducer-punct-giga-am-multilingual-v2-2026-12-04-int8).
Each repository contains a complete model at its root.

## Recognize speech

Set `d` to the directory containing `encoder.onnx`. The sherpa-onnx example
uses a single utterance in a 16 kHz mono WAV file.

```bash
curl -fL https://huggingface.co/csukuangfj/tmp-files/resolve/main/GigaAM/example.wav -o speech.wav
sherpa-onnx-offline --encoder="$d/encoder.onnx" --decoder="$d/decoder.onnx" \
  --joiner="$d/joiner.onnx" --tokens="$d/tokens.txt" speech.wav
```

The sherpa-onnx CLI selects the language automatically. The included
ONNX Runtime example accepts `--language` to hint the language at inference
time. Both modes use the same encoder.

```bash
python3 -m pip install numpy onnxruntime sentencepiece soundfile kaldi-native-fbank librosa
python3 "$d/test-onnx-rnnt-multilingual-v2.py" --model-dir "$d" speech.wav
python3 "$d/test-onnx-rnnt-multilingual-v2.py" --model-dir "$d" --language ru speech.wav
```

The Python example accepts audio clips of 20 ms to 30 seconds. It uses the
first channel and resamples to 16 kHz. It computes features with
kaldi-native-fbank and uses the original model's greedy limit of three
tokens per encoder frame. The sherpa-onnx CLI can produce different
transcripts because it uses its own frontend and decoding settings.

See `LICENSE`, `LICENSE-APACHE-2.0`, and `NOTICE` for the model license and
upstream attribution.
