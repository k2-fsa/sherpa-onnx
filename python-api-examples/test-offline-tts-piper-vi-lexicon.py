#!/usr/bin/env python3
"""
Test a Vietnamese piper tts model using lexicon-based phonemization
(no espeak-ng data, no external phonemizer needed).

Download model, lexicon, and text normalization rules:
  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-vi_VN-vais1000-medium.tar.bz2
  tar xf vits-piper-vi_VN-vais1000-medium.tar.bz2

  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-vi.txt

  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vietnamese-tn.tar.bz2
  tar xf vietnamese-tn.tar.bz2
"""

import time

import sherpa_onnx
import soundfile as sf

tts_config = sherpa_onnx.OfflineTtsConfig(
    model=sherpa_onnx.OfflineTtsModelConfig(
        vits=sherpa_onnx.OfflineTtsVitsModelConfig(
            model="./vits-piper-vi_VN-vais1000-medium/vi_VN-vais1000-medium.onnx",
            tokens="./vits-piper-vi_VN-vais1000-medium/tokens.txt",
            lexicon="./lexicon-vi.txt",
        ),
        debug=True,
    ),
    rule_fsts="./vietnamese-tn/vietnamese_tn.fst",
)
tts = sherpa_onnx.OfflineTts(tts_config)

text = (
    "Xin chào các bạn. Hôm nay là ngày 20/11/2026, cuộc họp bắt đầu lúc 9h30 "
    "tại Hà Nội. Giá vé là 150.000đ, giảm 15% so với năm ngoái."
)

gen_config = sherpa_onnx.GenerationConfig()
gen_config.sid = 0
gen_config.speed = 1.0

start = time.time()
audio = tts.generate(text, gen_config)
end = time.time()

assert len(audio.samples) > 0, "No audio generated!"
assert audio.sample_rate > 0, "Invalid sample rate!"

filename = "test-piper-vi-lexicon.wav"
sf.write(filename, audio.samples, samplerate=audio.sample_rate)

elapsed_seconds = end - start
audio_duration = len(audio.samples) / audio.sample_rate
rtf = elapsed_seconds / audio_duration

print(f"Saved to {filename}")
print(f"Elapsed seconds: {elapsed_seconds:.3f}")
print(f"Audio duration in seconds: {audio_duration:.3f}")
print(f"RTF: {elapsed_seconds:.3f}/{audio_duration:.3f} = {rtf:.3f}")
