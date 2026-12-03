#!/usr/bin/env python3
"""
Test Kokoro English TTS model using lexicon
(no espeak-ng data needed).

Supported extra parameters in gen_config.extra (all optional):
  - debug, int, default from model config.

Download model, lexicon, and text normalization rules:
  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-en-v0_19.tar.bz2
  tar xf kokoro-en-v0_19.tar.bz2

  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-en-us.txt

  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/english-tn.tar.bz2
  tar xf english-tn.tar.bz2
"""

import time

import sherpa_onnx
import soundfile as sf

tts_config = sherpa_onnx.OfflineTtsConfig(
    model=sherpa_onnx.OfflineTtsModelConfig(
        kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
            model="./kokoro-en-v0_19/model.onnx",
            voices="./kokoro-en-v0_19/voices.bin",
            tokens="./kokoro-en-v0_19/tokens.txt",
            lexicon="./lexicon-en-us.txt",
        ),
        debug=True,
    ),
    rule_fsts="./english-tn/english_tn.fst",
)
tts = sherpa_onnx.OfflineTts(tts_config)

text = (
    "Today as always, men fall into two groups: slaves and free men. "
    "The meeting starts at 10:30 AM on May 5th, 2025. "
    "Tickets cost $12.50, about 15% less than last year."
)

gen_config = sherpa_onnx.GenerationConfig()
gen_config.sid = 0
gen_config.speed = 1.0

start = time.time()
audio = tts.generate(text, gen_config)
end = time.time()

assert len(audio.samples) > 0, "No audio generated!"
assert audio.sample_rate > 0, "Invalid sample rate!"

filename = "test-kokoro-en-lexicon.wav"
sf.write(filename, audio.samples, samplerate=audio.sample_rate)

elapsed_seconds = end - start
audio_duration = len(audio.samples) / audio.sample_rate
rtf = elapsed_seconds / audio_duration

print(f"Saved to {filename}")
print(f"Elapsed seconds: {elapsed_seconds:.3f}")
print(f"Audio duration in seconds: {audio_duration:.3f}")
print(f"RTF: {elapsed_seconds:.3f}/{audio_duration:.3f} = {rtf:.3f}")
