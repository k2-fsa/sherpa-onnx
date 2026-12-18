#!/usr/bin/env python3
"""
Synthesize a sentence with an MMS model exported by ./run.sh

Usage:
  ./test.py --model-dir vits-mms-urd-script_arabic --text "..." --output test.wav
"""

import argparse
import time

import sherpa_onnx
import soundfile as sf


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--output", type=str, default="test.wav")
    return parser.parse_args()


def main():
    args = get_args()
    config = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model=f"{args.model_dir}/model.onnx",
                tokens=f"{args.model_dir}/tokens.txt",
            ),
            num_threads=2,
        ),
    )
    assert config.validate(), config
    tts = sherpa_onnx.OfflineTts(config)

    start = time.time()
    audio = tts.generate(args.text)
    elapsed = time.time() - start

    assert len(audio.samples) > 0, "No audio was generated"
    duration = len(audio.samples) / audio.sample_rate
    sf.write(args.output, audio.samples, audio.sample_rate, subtype="PCM_16")
    print(f"Saved to {args.output}")
    print(f"Duration: {duration:.3f}s, elapsed: {elapsed:.3f}s, RTF: {elapsed / duration:.3f}")


if __name__ == "__main__":
    main()
