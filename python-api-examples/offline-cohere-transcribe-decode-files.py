#!/usr/bin/env python3

"""
This file shows how to use the non-streaming Cohere Transcribe v2 Nano model
to decode files.

Please download model files from
https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models


The example model supports 14 languages and it is converted from
https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano


It supports the following 14 languages:
    - European: English, French, German, Italian, Spanish, Portuguese, Greek, Dutch, Polish
    - AIPAC: Chinese (Mandarin), Japanese, Korean, Vietnamese
    - MENA: Arabic

For v2, set the stream language to a code such as en, zh, de, or es, or use
auto for automatic language detection. Cohere Transcribe v1 requires an
explicit language. V2 also supports the transcript_mode stream option:
verbatim (the default) or clean. V1 has no transcript mode and supports the
use_punct and use_itn prompt options; v2 does not.

See https://k2-fsa.github.io/sherpa/onnx/cohere_transcribe/index.html for the
model download instructions and the differences between v1 and v2.
"""

from pathlib import Path
import time

import sherpa_onnx
import soundfile as sf


def create_recognizer():
    # Keep these paths as single literals so they are easy to copy.
    encoder = "./sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-encoder.int8.onnx"
    decoder = "./sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-decoder.int8.onnx"
    tokens = "./sherpa-onnx-cohere-transcribe-2.0-nano-int8/tokens.txt"

    en_wav = "./sherpa-onnx-cohere-transcribe-2.0-nano-int8/test_wavs/en_us-1671__row_000110.wav"
    de_wav = "./sherpa-onnx-cohere-transcribe-2.0-nano-int8/test_wavs/de_de-1756__row_000453.wav"
    zh_wav = "./sherpa-onnx-cohere-transcribe-2.0-nano-int8/test_wavs/cmn_hans_cn-1972__row_000562.wav"

    if (
        not Path(encoder).is_file()
        or not Path(en_wav).is_file()
        or not Path(de_wav).is_file()
        or not Path(zh_wav).is_file()
    ):
        raise ValueError(
            """Please download model files from
            https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
            """
        )
    return (
        sherpa_onnx.OfflineRecognizer.from_cohere_transcribe(
            encoder=encoder,
            decoder=decoder,
            tokens=tokens,
            debug=False,
        ),
        en_wav,
        de_wav,
        zh_wav,
    )


def decode(recognizer, samples, sample_rate, lang, transcript_mode=None):
    """Decode audio with an explicit v2 language code or ``auto``."""
    stream = recognizer.create_stream()
    stream.set_option("language", lang)
    if transcript_mode is not None:
        stream.set_option("transcript_mode", transcript_mode)
    stream.accept_waveform(sample_rate, samples)

    recognizer.decode_stream(stream)
    return stream.result.text


def main():
    recognizer, en_wav, de_wav, zh_wav = create_recognizer()

    en_audio, en_sample_rate = sf.read(en_wav, dtype="float32", always_2d=True)
    en_audio = en_audio[:, 0]  # only use the first channel

    de_audio, de_sample_rate = sf.read(de_wav, dtype="float32", always_2d=True)
    de_audio = de_audio[:, 0]  # only use the first channel

    zh_audio, zh_sample_rate = sf.read(zh_wav, dtype="float32", always_2d=True)
    zh_audio = zh_audio[:, 0]  # only use the first channel

    audio_duration = (
        en_audio.shape[0] / en_sample_rate
        + de_audio.shape[0] / de_sample_rate
        + zh_audio.shape[0] / zh_sample_rate
    )

    start_time = time.time()
    en_wav_result = decode(recognizer, en_audio, en_sample_rate, lang="en")
    de_wav_result = decode(recognizer, de_audio, de_sample_rate, lang="de")
    # Cohere Transcribe v2 also accepts "auto" to detect the spoken language.
    # Use an explicit code for v1, which does not support automatic detection.
    zh_wav_result = decode(recognizer, zh_audio, zh_sample_rate, lang="auto")
    end_time = time.time()

    elapsed_seconds = end_time - start_time
    rtf = elapsed_seconds / audio_duration

    print("en_wav_result", en_wav_result)
    print("de_wav_result", de_wav_result)
    print("zh_wav_result", zh_wav_result)
    print(f"RTF = {elapsed_seconds:.3f}/{audio_duration:.3f} = {rtf:.3f}")


if __name__ == "__main__":
    main()
