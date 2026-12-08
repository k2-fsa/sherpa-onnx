---
license: mit
language: [en, ru, hy, az, ba, be, nl, fr, ka, de, it, kk, ky, pl, pt, ro, es, tg, tt, tk, uz]
tags: [onnx, sherpa-onnx, automatic-speech-recognition]
---

# GigaAM Multilingual-v2 offline RNN-T

This is the formatted-text RNN-T head of
[GigaAM Multilingual-v2](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2/tree/c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8),
exported for sherpa-onnx's offline NeMo decoder. Choose the `fp32` or `int8`
directory. The INT8 package quantizes the encoder's MatMul weights. Its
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

For GitHub Releases, download the archive and its `.SHA256SUMS` from
[asr-models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models).
For example, to unpack INT8 from the directory containing both downloads:

```bash
archive=sherpa-onnx-nemo-transducer-punct-giga-am-multilingual-v2-2026-12-04-int8.tar.bz2
sha256sum --check "$archive.SHA256SUMS"
tar -xjf "$archive"
(cd int8 && sha256sum --check SHA256SUMS)
```

For FP32, use the `-fp32.tar.bz2` archive and verify inside `fp32`.
On [Hugging Face](https://huggingface.co/csukuangfj/sherpa-onnx-nemo-transducer-punct-giga-am-multilingual-v2-2026-12-04),
download all files from the chosen precision directory and verify its
`SHA256SUMS` there.

## Recognize speech

Run these commands from the parent of `int8` or replace `d` with the path to
your chosen precision directory. The examples below use a single utterance
in a 16 kHz mono WAV file.

```bash
d=int8
curl -fL https://huggingface.co/csukuangfj/tmp-files/resolve/b05ba5ae1fa5c44882ad099397e8a28034ad6e29/GigaAM/example.wav -o speech.wav
sherpa-onnx-offline --encoder="$d/encoder.onnx" --decoder="$d/decoder.onnx" \
  --joiner="$d/joiner.onnx" --tokens="$d/tokens.txt" speech.wav
```

The sherpa-onnx CLI selects the language automatically. The included
ONNX Runtime example accepts `--language` to hint the language at inference
time. Both modes use the same encoder.

```bash
python3 -m pip install numpy==2.5.1 onnxruntime==1.23.2 sentencepiece==0.2.2 \
  soundfile==0.14.0 kaldi-native-fbank==1.23.3 librosa==0.11.0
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
