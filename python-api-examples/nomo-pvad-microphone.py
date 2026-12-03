#!/usr/bin/env python3
"""Detect when an enrolled speaker is talking into a microphone.

With CMake and a C++ compiler installed, run these commands in the repository root.

  python3 -m pip install . numpy sounddevice soundfile
  wget https://github.com/erquren/sherpa-onnx/releases/download/vad-models/nomo-pvad.onnx
  models=https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models
  wget "$models/3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx"

Enroll the target speaker from the microphone, or use an existing recording.

  python3 python-api-examples/nomo-pvad-microphone.py
  python3 python-api-examples/nomo-pvad-microphone.py --enroll-wav alice.wav

The timestamps show when the detector changes state, in seconds of microphone audio.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import sherpa_onnx
import sounddevice as sd
import soundfile as sf

SAMPLE_RATE = 16000


def get_args():
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--nomo-pvad-model", default="nomo-pvad.onnx", help="NOMO-PVAD ONNX model"
    )
    parser.add_argument(
        "--embedding-model",
        default="3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx",
        help="ERes2NetV2 model used for speaker enrollment",
    )
    parser.add_argument(
        "--enroll-wav", help="Recording of the target speaker alone. Omit to record live."
    )
    parser.add_argument(
        "--device", type=int, help="Input device ID (list with python3 -m sounddevice)"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.7, help="Target-speaker detection threshold"
    )
    parser.add_argument(
        "--num-threads", type=int, default=2, help="CPU inference threads"
    )
    args = parser.parse_args()
    for filename in (args.nomo_pvad_model, args.embedding_model, args.enroll_wav):
        if filename is not None and not Path(filename).is_file():
            parser.error(f"Cannot find {filename}")
    if not 0 < args.threshold < 1:
        parser.error("--threshold must be between 0 and 1 (exclusive)")
    if args.num_threads < 1:
        parser.error("--num-threads must be positive")
    return args


def enroll(args):
    config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=args.embedding_model, num_threads=args.num_threads
    )
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
    if extractor.dim != 192:
        sys.exit("NOMO-PVAD requires the 192-dimensional ERes2NetV2 model.")

    if args.enroll_wav:
        samples, rate = sf.read(args.enroll_wav, dtype="float32", always_2d=True)
    else:
        input("Press Enter, then have the target speaker speak alone for 10 seconds. ")
        rate = SAMPLE_RATE
        print("Recording enrollment...", flush=True)
        samples = sd.rec(
            10 * rate,
            samplerate=rate,
            channels=1,
            dtype="float32",
            device=args.device,
            blocking=True,
        )

    mono = samples.mean(axis=1)
    if not np.any(mono):
        sys.exit("The enrollment is silent or empty. Record the target speaker again.")
    stream = extractor.create_stream()
    stream.accept_waveform(rate, mono)
    stream.input_finished()
    if not extractor.is_ready(stream):
        sys.exit("The enrollment recording is too short.")
    embedding = extractor.compute(stream)
    if not np.all(np.isfinite(embedding)) or not np.any(embedding):
        sys.exit("Could not extract a voice embedding. Record the target speaker again.")
    return embedding


def main():
    args = get_args()
    if not hasattr(sherpa_onnx, "NomoPvadModelConfig"):
        sys.exit("Install sherpa-onnx from this checkout to enable NOMO-PVAD.")
    sd.check_input_settings(
        device=args.device, channels=1, dtype="float32", samplerate=SAMPLE_RATE
    )
    device_name = sd.query_devices(args.device, "input")["name"]
    print(f"Using microphone {device_name}", flush=True)
    embedding = enroll(args)
    config = sherpa_onnx.VadModelConfig(
        nomo_pvad=sherpa_onnx.NomoPvadModelConfig(
            model=args.nomo_pvad_model,
            speaker_embedding=embedding,
            threshold=args.threshold,
        ),
        sample_rate=SAMPLE_RATE,
        num_threads=args.num_threads,
    )
    vad = sherpa_onnx.VadModel.create(config)
    chunk_size = vad.window_size()  # 2560 samples (160 ms) for NOMO-PVAD
    speaking = False
    processed = 0
    with sd.InputStream(
        device=args.device,
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=chunk_size,
    ) as mic:
        print("Listening for the target speaker. Press Ctrl+C to stop.", flush=True)
        while True:
            samples, overflowed = mic.read(chunk_size)
            if overflowed:
                print("Microphone overflow. Restarting detection.", file=sys.stderr)
                vad.reset()
                speaking = False
            detected = vad.is_speech(samples[:, 0])
            processed += len(samples)
            if detected != speaking:
                speaking = detected
                state = "speaking" if speaking else "stopped"
                timestamp = processed / SAMPLE_RATE
                print(f"[{timestamp:.2f}s] Target speaker {state}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
    except sd.PortAudioError as error:
        sys.exit(f"{error}. Select a microphone with --device.")
