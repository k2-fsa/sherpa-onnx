#!/usr/bin/env python3
#
# Copyright (c)  2026  zengyw
#
"""Decode a Korean recording using the released TinyASR INT8 package.

wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zapformer-ko-int8.tar.bz2
tar xvf sherpa-onnx-tiny-asr-zapformer-ko-int8.tar.bz2
python3 ./python-api-examples/offline-tiny-asr-decode-file.py
"""

import time

import sherpa_onnx
import soundfile as sf


def main():
    recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder="./sherpa-onnx-tiny-asr-zapformer-ko-int8/encoder.int8.onnx",
        decoder="./sherpa-onnx-tiny-asr-zapformer-ko-int8/decoder.int8.onnx",
        joiner="./sherpa-onnx-tiny-asr-zapformer-ko-int8/joiner.int8.onnx",
        tokens="./sherpa-onnx-tiny-asr-zapformer-ko-int8/tokens.txt",
    )
    samples, rate = sf.read(
        "./sherpa-onnx-tiny-asr-zapformer-ko-int8/test_wavs/0.wav", dtype="float32"
    )
    start = time.perf_counter()
    stream = recognizer.create_stream()
    stream.accept_waveform(rate, samples)
    recognizer.decode_stream(stream)
    elapsed = time.perf_counter() - start
    print(stream.result.text)
    print(f"RTF: {elapsed / (len(samples) / rate):.3f}")


if __name__ == "__main__":
    main()
