#!/usr/bin/env python3

"""
This file shows how to remove non-speech segments
and merge all speech segments into a large segment
and save it to a file.

Usage

python3 ./vad-remove-non-speech-segments.py \
        --silero-vad-model silero_vad.onnx

Please visit
https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
to download silero_vad.onnx

For instance,

wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf

try:
    import sounddevice as sd
except ImportError:
    print("Please install sounddevice first. You can use")
    print()
    print("  pip install sounddevice")
    print()
    print("to install it")
    sys.exit(-1)


def assert_file_exists(filename: str):
    assert Path(filename).is_file(), (
        f"{filename} does not exist!\n"
        "Please refer to "
        "https://k2-fsa.github.io/sherpa/onnx/pretrained_models/index.html to download it"
    )


def get_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--silero-vad-model",
        type=str,
        required=True,
        help="Path to silero_vad.onnx",
    )

    return parser.parse_args()


def main():
    devices = sd.query_devices()
    if len(devices) == 0:
        print("No microphone devices found")
        print(
            "If you are using Linux and you are sure there is a microphone "
            "on your system, please use "
            "./vad-remove-non-speech-segments-alsa.py"
        )
        sys.exit(0)

    print(devices)
    default_input_device_idx = sd.default.device[0]
    print(f'Use default device: {devices[default_input_device_idx]["name"]}')

    args = get_args()
    assert_file_exists(args.silero_vad_model)

    input_sample_rate = 16000
    samples_per_read = int(0.1 * input_sample_rate)  # 0.1 second = 100 ms

    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = args.silero_vad_model

    vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=30)
    stream = vad.create_stream()

    all_samples = []
    speech_samples = []

    print("Started! Please speak. Press Ctrl C to exit")

    try:
        with sd.InputStream(
            channels=1, dtype="float32", samplerate=input_sample_rate
        ) as s:
            while True:
                samples, _ = s.read(samples_per_read)  # a blocking read
                samples = samples.reshape(-1)
                all_samples.extend(samples)

                # Feed each microphone read directly; the VAD stream handles
                # buffering and resampling to config.sample_rate (default 16000).
                stream.accept_waveform(input_sample_rate, samples)
                while vad.is_ready(stream):
                    vad.process(stream)
                    # Consume completed segments after each processing step.
                    while not vad.empty(stream):
                        segment = vad.front_of(stream)
                        vad.pop(stream)
                        speech_samples.extend(segment.samples)
    except KeyboardInterrupt:
        print("\nCaught Ctrl + C. Saving & Exiting")

        # Flush finishes input, processes remaining windows, and finalizes speech.
        vad.flush(stream)
        while not vad.empty(stream):
            segment = vad.front_of(stream)
            vad.pop(stream)
            speech_samples.extend(segment.samples)

        speech_samples = np.array(speech_samples, dtype=np.float32)

        filename_for_speech = time.strftime("%Y%m%d-%H%M%S-speech.wav")
        # Speech segments use the model rate; the full recording uses the input rate.
        sf.write(filename_for_speech, speech_samples, samplerate=config.sample_rate)

        filename_for_all = time.strftime("%Y%m%d-%H%M%S-all.wav")
        sf.write(filename_for_all, all_samples, samplerate=input_sample_rate)

        print(f"Saved to {filename_for_speech} and {filename_for_all}")


if __name__ == "__main__":
    main()
