#!/usr/bin/env python3

"""
This file shows how to use a streaming kaldi nnet3 model exported
from a vosk model (https://alphacephei.com/vosk/models) with
scripts/vosk to decode files.

Please download model files from
https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models

For instance,

wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
unzip vosk-model-small-en-us-0.15-onnx-int8.zip
rm vosk-model-small-en-us-0.15-onnx-int8.zip
"""

import time
from pathlib import Path

import numpy as np
import soundfile as sf
import sherpa_onnx


def create_recognizer():
    model_dir = "./vosk-model-small-en-us-0.15-onnx-int8"

    for f in [
        model_dir + "/am/final.int8.onnx",
        model_dir + "/am/transition_model.mdl",
    ]:
        if not Path(f).is_file():
            print(f"{f} does not exist")

            raise ValueError("""Please download model files from
                https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
                """)

    return sherpa_onnx.OnlineRecognizer.from_kaldi(
        model_dir=model_dir,
        num_threads=1,
    )


def load_audio(filename):
    audio, sample_rate = sf.read(filename, dtype="float32", always_2d=True)
    audio = audio[:, 0]  # only use the first channel

    return np.ascontiguousarray(audio), sample_rate


def decode_single_file(recognizer, filename):
    samples, sample_rate = load_audio(filename)

    start_time = time.time()

    stream = recognizer.create_stream()
    stream.accept_waveform(sample_rate=sample_rate, waveform=samples)
    # No silence padding is needed for this model.
    stream.input_finished()

    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)

    end_time = time.time()
    elapsed_seconds = end_time - start_time
    audio_duration = len(samples) / sample_rate
    real_time_factor = elapsed_seconds / audio_duration

    print("---")
    print(filename)
    print(recognizer.get_result_all(stream))
    print(f"Elapsed seconds: {elapsed_seconds:.3f}")
    print(f"Audio duration in seconds: {audio_duration:.3f}")
    print(f"RTF: {elapsed_seconds:.3f}/{audio_duration:.3f} = {real_time_factor:.3f}")
    print()


def main():
    recognizer = create_recognizer()

    for filename in sorted(
        Path("./vosk-model-small-en-us-0.15-onnx-int8/test_wavs").glob("*.wav")
    ):
        decode_single_file(recognizer, filename)


if __name__ == "__main__":
    main()
