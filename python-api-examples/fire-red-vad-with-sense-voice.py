#!/usr/bin/env python3
# Copyright (c) 2026 Xiaomi Corporation

"""Decode FireRedVAD segments with a non-streaming SenseVoice model.

Run this file from a directory containing these files::

  fire_red_vad.onnx
  lei-jun-test.wav
  sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/model.int8.onnx
  sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/tokens.txt

The FireRedVAD model is available from the ``asr-models`` release:

  https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models

Download the files and extract the SenseVoice archive::

  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx
  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/lei-jun-test.wav
  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
  tar xf sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2

The VAD stream accepts the WAV sample rate and resamples internally to the
FireRedVAD model rate of 16 kHz.  Samples are read as floating point values in
the range [-1, 1].

Example::

  python3 fire-red-vad-with-sense-voice.py
"""

import numpy as np
import sherpa_onnx
import soundfile as sf


def main():
    vad_model = "./fire_red_vad.onnx"
    sense_voice_model = (
        "./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/model.int8.onnx"
    )
    tokens = "./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/tokens.txt"
    wav = "./lei-jun-test.wav"

    samples, sample_rate = sf.read(wav, dtype="float32", always_2d=True)
    samples = np.ascontiguousarray(samples[:, 0])

    vad_config = sherpa_onnx.VadModelConfig()
    vad_config.fire_red_vad.model = vad_model
    vad_config.fire_red_vad.threshold = 0.5
    vad_config.fire_red_vad.min_speech_duration = 0.25
    vad_config.fire_red_vad.min_silence_duration = 0.25
    vad = sherpa_onnx.VoiceActivityDetector(vad_config)
    vad_stream = vad.create_stream()

    recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=sense_voice_model,
        tokens=tokens,
        num_threads=2,
        use_itn=True,
    )

    chunk_duration = 0.1
    chunk_size = max(1, int(sample_rate * chunk_duration))
    index = 0
    for offset in range(0, len(samples), chunk_size):
        vad_stream.accept_waveform(sample_rate, samples[offset : offset + chunk_size])
        while vad.is_ready(vad_stream):
            vad.process(vad_stream)
            while not vad.empty(vad_stream):
                segment = vad.front_of(vad_stream)
                vad.pop(vad_stream)
                stream = recognizer.create_stream()
                stream.accept_waveform(vad.sample_rate, segment.samples)
                recognizer.decode_stream(stream)
                index += 1
                start = segment.start / vad.sample_rate
                end = start + len(segment.samples) / vad.sample_rate
                print(f"{index}: {start:.3f} -- {end:.3f}\n{stream.result.text}")

    vad.flush(vad_stream)
    while not vad.empty(vad_stream):
        segment = vad.front_of(vad_stream)
        vad.pop(vad_stream)
        stream = recognizer.create_stream()
        stream.accept_waveform(vad.sample_rate, segment.samples)
        recognizer.decode_stream(stream)
        index += 1
        start = segment.start / vad.sample_rate
        end = start + len(segment.samples) / vad.sample_rate
        print(f"{index}: {start:.3f} -- {end:.3f}\n{stream.result.text}")


if __name__ == "__main__":
    main()
