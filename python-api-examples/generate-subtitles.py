#!/usr/bin/env python3
#
# Copyright (c)  2023  Xiaomi Corporation

"""
This file demonstrates how to use sherpa-onnx Python APIs to generate
subtitles.

Supported file formats are those supported by ffmpeg; for instance,
*.mov, *.mp4, *.wav, etc.

Note that you need a non-streaming model for this script.

Please visit
https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
to download silero_vad.onnx

For instance,

wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

or download ten-vad.onnx, for instance

wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx

Please replace --silero-vad-model with --ten-vad-model below to use ten-vad.

To use FireRedVAD, download fire_red_vad.onnx from
https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models and pass
--fire-red-vad-model=/path/to/fire_red_vad.onnx.

(1) For paraformer

    ./python-api-examples/generate-subtitles.py  \
      --silero-vad-model=/path/to/silero_vad.onnx \
      --tokens=/path/to/tokens.txt \
      --paraformer=/path/to/paraformer.onnx \
      --num-threads=2 \
      --decoding-method=greedy_search \
      --debug=false \
      --sample-rate=16000 \
      --feature-dim=80 \
      /path/to/test.mp4

(2) For transducer models from icefall

    ./python-api-examples/generate-subtitles.py  \
      --silero-vad-model=/path/to/silero_vad.onnx \
      --tokens=/path/to/tokens.txt \
      --encoder=/path/to/encoder.onnx \
      --decoder=/path/to/decoder.onnx \
      --joiner=/path/to/joiner.onnx \
      --num-threads=2 \
      --decoding-method=greedy_search \
      --debug=false \
      --sample-rate=16000 \
      --feature-dim=80 \
      /path/to/test.mp4

(3) For Moonshine models

./python-api-examples/generate-subtitles.py  \
  --silero-vad-model=/path/to/silero_vad.onnx \
  --moonshine-preprocessor=./sherpa-onnx-moonshine-tiny-en-int8/preprocess.onnx \
  --moonshine-encoder=./sherpa-onnx-moonshine-tiny-en-int8/encode.int8.onnx \
  --moonshine-uncached-decoder=./sherpa-onnx-moonshine-tiny-en-int8/uncached_decode.int8.onnx \
  --moonshine-cached-decoder=./sherpa-onnx-moonshine-tiny-en-int8/cached_decode.int8.onnx \
  --tokens=./sherpa-onnx-moonshine-tiny-en-int8/tokens.txt \
  --num-threads=2 \
  /path/to/test.mp4

(4) For Whisper models

./python-api-examples/generate-subtitles.py  \
  --silero-vad-model=/path/to/silero_vad.onnx \
  --whisper-encoder=./sherpa-onnx-whisper-base.en/base.en-encoder.int8.onnx \
  --whisper-decoder=./sherpa-onnx-whisper-base.en/base.en-decoder.int8.onnx \
  --tokens=./sherpa-onnx-whisper-base.en/base.en-tokens.txt \
  --whisper-task=transcribe \
  --num-threads=2 \
  /path/to/test.mp4

(5) For SenseVoice CTC models

./python-api-examples/generate-subtitles.py  \
  --silero-vad-model=/path/to/silero_vad.onnx \
  --sense-voice=./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/model.int8.onnx \
  --tokens=./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/tokens.txt \
  --num-threads=2 \
  /path/to/test.mp4

(6) For FireRedAsr models

./python-api-examples/generate-subtitles.py  \
  --silero-vad-model=/path/to/silero_vad.onnx \
  --tokens=./sherpa-onnx-fire-red-asr-large-zh_en-2025-02-16/tokens.txt \
  --fire-red-asr-encoder=./sherpa-onnx-fire-red-asr-large-zh_en-2025-02-16/encoder.int8.onnx \
  --fire-red-asr-decoder=./sherpa-onnx-fire-red-asr-large-zh_en-2025-02-16/decoder.int8.onnx \
  --num-threads=2 \
  /path/to/test.mp4

(7) For WeNet CTC models

./python-api-examples/generate-subtitles.py  \
  --silero-vad-model=/path/to/silero_vad.onnx \
  --wenet-ctc=./sherpa-onnx-wenetspeech-yue-u2pp-conformer-ctc-zh-en-cantonese-int8-2025-09-10/model.int8.onnx \
  --tokens=./sherpa-onnx-wenetspeech-yue-u2pp-conformer-ctc-zh-en-cantonese-int8-2025-09-10/tokens.txt \
  --num-threads=2 \
  /path/to/test.mp4

(8) For NeMo Parakeet TDT models

./python-api-examples/generate-subtitles.py  \
  --silero-vad-model=./silero_vad.onnx \
  --encoder ./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/encoder.int8.onnx \
  --decoder ./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/decoder.int8.onnx \
  --joiner ./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/joiner.int8.onnx \
  --tokens ./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/tokens.txt \
  --model-type nemo_transducer \
  /path/to/test.mp4

(9) For FireRedAsr CTC models

./python-api-examples/generate-subtitles.py  \
  --silero-vad-model=./silero_vad.onnx \
  --fire-red-asr-ctc=./sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25/model.int8.onnx \
  --tokens=./sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25/tokens.txt \
  --num-threads=2 \
  /path/to/test.mp4

(10) For FunASR Nano models

./python-api-examples/generate-subtitles.py  \
  --silero-vad-model=./silero_vad.onnx \
  --funasr-nano-encoder-adaptor=./sherpa-onnx-funasr-nano-int8-2025-12-30/encoder_adaptor.int8.onnx \
  --funasr-nano-llm=./sherpa-onnx-funasr-nano-int8-2025-12-30/llm.int8.onnx \
  --funasr-nano-tokenizer=./sherpa-onnx-funasr-nano-int8-2025-12-30/Qwen3-0.6B \
  --funasr-nano-embedding=./sherpa-onnx-funasr-nano-int8-2025-12-30/embedding.int8.onnx \
  --num-threads=2 \
  /path/to/test.mp4

(11) For Qwen3 ASR models

See https://k2-fsa.github.io/sherpa/onnx/qwen3-asr/pretrained.html#sherpa-onnx-qwen3-asr-0-6b-int8-2026-03-25

./python-api-examples/generate-subtitles.py  \
  --silero-vad-model=./silero_vad.onnx \
  --qwen3-asr-conv-frontend=./sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/conv_frontend.onnx \
  --qwen3-asr-encoder=./sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/encoder.int8.onnx \
  --qwen3-asr-decoder=./sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/decoder.int8.onnx \
  --qwen3-asr-tokenizer=./sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/tokenizer \
  --num-threads=2 \
  /path/to/test.mp4

Use --start-time-seconds=60 to start decoding at one minute into the input.
Subtitle timestamps remain relative to the beginning of the original file.

Please refer to
https://k2-fsa.github.io/sherpa/onnx/index.html
to install sherpa-onnx and to download non-streaming pre-trained models
used in this file.
"""

import argparse
import datetime as dt
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sherpa_onnx


def get_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--silero-vad-model",
        type=str,
        help="Path to silero_vad.onnx.",
    )

    parser.add_argument(
        "--ten-vad-model",
        type=str,
        help="Path to ten-vad.onnx",
    )

    parser.add_argument(
        "--fire-red-vad-model",
        type=str,
        help="Path to fire_red_vad.onnx.",
    )

    parser.add_argument(
        "--tokens",
        type=str,
        help="Path to tokens.txt",
    )

    parser.add_argument(
        "--encoder",
        default="",
        type=str,
        help="Path to the transducer encoder model",
    )

    parser.add_argument(
        "--decoder",
        default="",
        type=str,
        help="Path to the transducer decoder model",
    )

    parser.add_argument(
        "--joiner",
        default="",
        type=str,
        help="Path to the transducer joiner model",
    )

    parser.add_argument(
        "--model-type",
        default="",
        type=str,
        help="If using NeMo transducer models, please set it to nemo_transducer",
    )

    parser.add_argument(
        "--paraformer",
        default="",
        type=str,
        help="Path to the model.onnx from Paraformer",
    )

    parser.add_argument(
        "--sense-voice",
        default="",
        type=str,
        help="Path to the model.onnx from SenseVoice",
    )

    parser.add_argument(
        "--wenet-ctc",
        default="",
        type=str,
        help="Path to the CTC model.onnx from WeNet",
    )

    parser.add_argument(
        "--fire-red-asr-ctc",
        default="",
        type=str,
        help="Path to the FireRedAsr CTC model.onnx",
    )

    parser.add_argument(
        "--funasr-nano-encoder-adaptor",
        default="",
        type=str,
        help="Path to FunASR Nano encoder_adaptor.onnx",
    )

    parser.add_argument(
        "--funasr-nano-llm",
        default="",
        type=str,
        help="Path to FunASR Nano llm.onnx",
    )

    parser.add_argument(
        "--funasr-nano-tokenizer",
        default="",
        type=str,
        help="Path to FunASR Nano tokenizer directory (e.g., Qwen3-0.6B)",
    )

    parser.add_argument(
        "--funasr-nano-embedding",
        default="",
        type=str,
        help="Path to FunASR Nano embedding.onnx",
    )

    parser.add_argument(
        "--qwen3-asr-conv-frontend",
        default="",
        type=str,
        help="Path to Qwen3 ASR conv_frontend.onnx",
    )

    parser.add_argument(
        "--qwen3-asr-encoder",
        default="",
        type=str,
        help="Path to Qwen3 ASR encoder.onnx",
    )

    parser.add_argument(
        "--qwen3-asr-decoder",
        default="",
        type=str,
        help="Path to Qwen3 ASR decoder.onnx",
    )

    parser.add_argument(
        "--qwen3-asr-tokenizer",
        default="",
        type=str,
        help="Path to Qwen3 ASR tokenizer directory",
    )

    parser.add_argument(
        "--num-threads",
        type=int,
        default=2,
        help="Number of threads for neural network computation",
    )

    parser.add_argument(
        "--fire-red-asr-encoder",
        default="",
        type=str,
        help="Path to FireRedAsr encoder model",
    )

    parser.add_argument(
        "--fire-red-asr-decoder",
        default="",
        type=str,
        help="Path to FireRedAsr decoder model",
    )

    parser.add_argument(
        "--whisper-encoder",
        default="",
        type=str,
        help="Path to whisper encoder model",
    )

    parser.add_argument(
        "--whisper-decoder",
        default="",
        type=str,
        help="Path to whisper decoder model",
    )

    parser.add_argument(
        "--whisper-language",
        default="",
        type=str,
        help="""It specifies the spoken language in the input file.
        Example values: en, fr, de, zh, jp.
        Available languages for multilingual models can be found at
        https://github.com/openai/whisper/blob/main/whisper/tokenizer.py#L10
        If not specified, we infer the language from the input audio file.
        """,
    )

    parser.add_argument(
        "--whisper-task",
        default="transcribe",
        choices=["transcribe", "translate"],
        type=str,
        help="""For multilingual models, if you specify translate, the output
        will be in English.
        """,
    )

    parser.add_argument(
        "--whisper-tail-paddings",
        default=-1,
        type=int,
        help="""Number of tail padding frames.
        We have removed the 30-second constraint from whisper, so you need to
        choose the amount of tail padding frames by yourself.
        Use -1 to use a default value for tail padding.
        """,
    )

    parser.add_argument(
        "--moonshine-preprocessor",
        default="",
        type=str,
        help="Path to moonshine preprocessor model",
    )

    parser.add_argument(
        "--moonshine-encoder",
        default="",
        type=str,
        help="Path to moonshine encoder model",
    )

    parser.add_argument(
        "--moonshine-uncached-decoder",
        default="",
        type=str,
        help="Path to moonshine uncached decoder model",
    )

    parser.add_argument(
        "--moonshine-cached-decoder",
        default="",
        type=str,
        help="Path to moonshine cached decoder model",
    )

    parser.add_argument(
        "--decoding-method",
        type=str,
        default="greedy_search",
        help="""Valid values are greedy_search and modified_beam_search.
        modified_beam_search is valid only for transducer models.
        """,
    )
    parser.add_argument(
        "--debug",
        type=bool,
        default=False,
        help="True to show debug messages when loading modes.",
    )

    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="""Sample rate of the feature extractor. Must match the one
        expected by the model. Note: The input sound files can have a
        different sample rate from this argument.""",
    )

    parser.add_argument(
        "--feature-dim",
        type=int,
        default=80,
        help="Feature dimension. Must match the one expected by the model",
    )

    parser.add_argument(
        "--max-duration-seconds",
        type=float,
        default=0,
        help="""Process at most N seconds after --start-time-seconds. Use 0 to
        process the rest of the file.""",
    )

    parser.add_argument(
        "--start-time-seconds",
        type=float,
        default=0,
        help="Start decoding at this time in the input file.",
    )

    parser.add_argument(
        "sound_file",
        type=str,
        help="The input sound file to generate subtitles ",
    )

    return parser.parse_args()


def assert_file_exists(filename: str):
    assert Path(filename).exists(), (
        f"{filename} does not exist!\n"
        "Please refer to "
        "https://k2-fsa.github.io/sherpa/onnx/pretrained_models/index.html to download it"
    )


def create_recognizer(args) -> sherpa_onnx.OfflineRecognizer:
    if args.encoder:
        assert len(args.paraformer) == 0, args.paraformer
        assert len(args.sense_voice) == 0, args.sense_voice
        assert len(args.wenet_ctc) == 0, args.wenet_ctc
        assert len(args.whisper_encoder) == 0, args.whisper_encoder
        assert len(args.whisper_decoder) == 0, args.whisper_decoder
        assert len(args.fire_red_asr_encoder) == 0, args.fire_red_asr_encoder
        assert len(args.fire_red_asr_decoder) == 0, args.fire_red_asr_decoder
        assert len(args.fire_red_asr_ctc) == 0, args.fire_red_asr_ctc
        assert (
            len(args.funasr_nano_encoder_adaptor) == 0
        ), args.funasr_nano_encoder_adaptor
        assert len(args.moonshine_preprocessor) == 0, args.moonshine_preprocessor
        assert len(args.moonshine_encoder) == 0, args.moonshine_encoder
        assert (
            len(args.moonshine_uncached_decoder) == 0
        ), args.moonshine_uncached_decoder
        assert len(args.moonshine_cached_decoder) == 0, args.moonshine_cached_decoder
        assert len(args.qwen3_asr_conv_frontend) == 0, args.qwen3_asr_conv_frontend

        assert_file_exists(args.encoder)
        assert_file_exists(args.decoder)
        assert_file_exists(args.joiner)

        recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=args.encoder,
            decoder=args.decoder,
            joiner=args.joiner,
            tokens=args.tokens,
            model_type=args.model_type,
            num_threads=args.num_threads,
            sample_rate=args.sample_rate,
            feature_dim=args.feature_dim,
            decoding_method=args.decoding_method,
            debug=args.debug,
        )
    elif args.paraformer:
        assert len(args.sense_voice) == 0, args.sense_voice
        assert len(args.wenet_ctc) == 0, args.wenet_ctc
        assert len(args.whisper_encoder) == 0, args.whisper_encoder
        assert len(args.whisper_decoder) == 0, args.whisper_decoder
        assert len(args.fire_red_asr_encoder) == 0, args.fire_red_asr_encoder
        assert len(args.fire_red_asr_decoder) == 0, args.fire_red_asr_decoder
        assert len(args.fire_red_asr_ctc) == 0, args.fire_red_asr_ctc
        assert (
            len(args.funasr_nano_encoder_adaptor) == 0
        ), args.funasr_nano_encoder_adaptor
        assert len(args.moonshine_preprocessor) == 0, args.moonshine_preprocessor
        assert len(args.moonshine_encoder) == 0, args.moonshine_encoder
        assert (
            len(args.moonshine_uncached_decoder) == 0
        ), args.moonshine_uncached_decoder
        assert len(args.moonshine_cached_decoder) == 0, args.moonshine_cached_decoder
        assert len(args.qwen3_asr_conv_frontend) == 0, args.qwen3_asr_conv_frontend

        assert_file_exists(args.paraformer)

        recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(
            paraformer=args.paraformer,
            tokens=args.tokens,
            num_threads=args.num_threads,
            sample_rate=args.sample_rate,
            feature_dim=args.feature_dim,
            decoding_method=args.decoding_method,
            debug=args.debug,
        )
    elif args.sense_voice:
        assert len(args.wenet_ctc) == 0, args.wenet_ctc
        assert len(args.whisper_encoder) == 0, args.whisper_encoder
        assert len(args.whisper_decoder) == 0, args.whisper_decoder
        assert len(args.fire_red_asr_encoder) == 0, args.fire_red_asr_encoder
        assert len(args.fire_red_asr_decoder) == 0, args.fire_red_asr_decoder
        assert len(args.fire_red_asr_ctc) == 0, args.fire_red_asr_ctc
        assert (
            len(args.funasr_nano_encoder_adaptor) == 0
        ), args.funasr_nano_encoder_adaptor
        assert len(args.moonshine_preprocessor) == 0, args.moonshine_preprocessor
        assert len(args.moonshine_encoder) == 0, args.moonshine_encoder
        assert (
            len(args.moonshine_uncached_decoder) == 0
        ), args.moonshine_uncached_decoder
        assert len(args.moonshine_cached_decoder) == 0, args.moonshine_cached_decoder
        assert len(args.qwen3_asr_conv_frontend) == 0, args.qwen3_asr_conv_frontend

        assert_file_exists(args.sense_voice)
        recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=args.sense_voice,
            tokens=args.tokens,
            num_threads=args.num_threads,
            use_itn=True,
            debug=args.debug,
        )
    elif args.wenet_ctc:
        assert len(args.whisper_encoder) == 0, args.whisper_encoder
        assert len(args.whisper_decoder) == 0, args.whisper_decoder
        assert len(args.fire_red_asr_encoder) == 0, args.fire_red_asr_encoder
        assert len(args.fire_red_asr_decoder) == 0, args.fire_red_asr_decoder
        assert len(args.fire_red_asr_ctc) == 0, args.fire_red_asr_ctc
        assert (
            len(args.funasr_nano_encoder_adaptor) == 0
        ), args.funasr_nano_encoder_adaptor
        assert len(args.moonshine_preprocessor) == 0, args.moonshine_preprocessor
        assert len(args.moonshine_encoder) == 0, args.moonshine_encoder
        assert (
            len(args.moonshine_uncached_decoder) == 0
        ), args.moonshine_uncached_decoder
        assert len(args.moonshine_cached_decoder) == 0, args.moonshine_cached_decoder
        assert len(args.qwen3_asr_conv_frontend) == 0, args.qwen3_asr_conv_frontend

        assert_file_exists(args.wenet_ctc)

        recognizer = sherpa_onnx.OfflineRecognizer.from_wenet_ctc(
            model=args.wenet_ctc,
            tokens=args.tokens,
            num_threads=args.num_threads,
            sample_rate=args.sample_rate,
            feature_dim=args.feature_dim,
            decoding_method=args.decoding_method,
            debug=args.debug,
        )
    elif args.whisper_encoder:
        assert_file_exists(args.whisper_encoder)
        assert_file_exists(args.whisper_decoder)
        assert len(args.fire_red_asr_encoder) == 0, args.fire_red_asr_encoder
        assert len(args.fire_red_asr_decoder) == 0, args.fire_red_asr_decoder
        assert len(args.fire_red_asr_ctc) == 0, args.fire_red_asr_ctc
        assert (
            len(args.funasr_nano_encoder_adaptor) == 0
        ), args.funasr_nano_encoder_adaptor
        assert len(args.moonshine_preprocessor) == 0, args.moonshine_preprocessor
        assert len(args.moonshine_encoder) == 0, args.moonshine_encoder
        assert (
            len(args.moonshine_uncached_decoder) == 0
        ), args.moonshine_uncached_decoder
        assert len(args.moonshine_cached_decoder) == 0, args.moonshine_cached_decoder
        assert len(args.qwen3_asr_conv_frontend) == 0, args.qwen3_asr_conv_frontend

        recognizer = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=args.whisper_encoder,
            decoder=args.whisper_decoder,
            tokens=args.tokens,
            num_threads=args.num_threads,
            decoding_method=args.decoding_method,
            debug=args.debug,
            language=args.whisper_language,
            task=args.whisper_task,
            tail_paddings=args.whisper_tail_paddings,
        )
    elif args.moonshine_preprocessor:
        assert len(args.fire_red_asr_encoder) == 0, args.fire_red_asr_encoder
        assert len(args.fire_red_asr_decoder) == 0, args.fire_red_asr_decoder
        assert len(args.fire_red_asr_ctc) == 0, args.fire_red_asr_ctc
        assert (
            len(args.funasr_nano_encoder_adaptor) == 0
        ), args.funasr_nano_encoder_adaptor
        assert len(args.qwen3_asr_conv_frontend) == 0, args.qwen3_asr_conv_frontend
        assert_file_exists(args.moonshine_preprocessor)
        assert_file_exists(args.moonshine_encoder)
        assert_file_exists(args.moonshine_uncached_decoder)
        assert_file_exists(args.moonshine_cached_decoder)

        recognizer = sherpa_onnx.OfflineRecognizer.from_moonshine(
            preprocessor=args.moonshine_preprocessor,
            encoder=args.moonshine_encoder,
            uncached_decoder=args.moonshine_uncached_decoder,
            cached_decoder=args.moonshine_cached_decoder,
            tokens=args.tokens,
            num_threads=args.num_threads,
            decoding_method=args.decoding_method,
            debug=args.debug,
        )
    elif args.fire_red_asr_encoder:
        assert len(args.qwen3_asr_conv_frontend) == 0, args.qwen3_asr_conv_frontend

        recognizer = sherpa_onnx.OfflineRecognizer.from_fire_red_asr(
            encoder=args.fire_red_asr_encoder,
            decoder=args.fire_red_asr_decoder,
            tokens=args.tokens,
            num_threads=args.num_threads,
            decoding_method=args.decoding_method,
            debug=args.debug,
        )
    elif args.fire_red_asr_ctc:
        assert (
            len(args.funasr_nano_encoder_adaptor) == 0
        ), args.funasr_nano_encoder_adaptor
        assert len(args.qwen3_asr_conv_frontend) == 0, args.qwen3_asr_conv_frontend

        assert_file_exists(args.fire_red_asr_ctc)

        recognizer = sherpa_onnx.OfflineRecognizer.from_fire_red_asr_ctc(
            model=args.fire_red_asr_ctc,
            tokens=args.tokens,
            num_threads=args.num_threads,
            decoding_method=args.decoding_method,
            debug=args.debug,
        )
    elif args.funasr_nano_encoder_adaptor:
        assert len(args.qwen3_asr_conv_frontend) == 0, args.qwen3_asr_conv_frontend

        assert_file_exists(args.funasr_nano_encoder_adaptor)
        assert_file_exists(args.funasr_nano_llm)
        assert_file_exists(args.funasr_nano_tokenizer)
        assert_file_exists(args.funasr_nano_embedding)

        recognizer = sherpa_onnx.OfflineRecognizer.from_funasr_nano(
            encoder_adaptor=args.funasr_nano_encoder_adaptor,
            llm=args.funasr_nano_llm,
            embedding=args.funasr_nano_embedding,
            tokenizer=args.funasr_nano_tokenizer,
            num_threads=args.num_threads,
            debug=args.debug,
        )
    elif args.qwen3_asr_conv_frontend:
        assert_file_exists(args.qwen3_asr_conv_frontend)
        assert_file_exists(args.qwen3_asr_encoder)
        assert_file_exists(args.qwen3_asr_decoder)
        assert_file_exists(args.qwen3_asr_tokenizer)

        recognizer = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=args.qwen3_asr_conv_frontend,
            encoder=args.qwen3_asr_encoder,
            decoder=args.qwen3_asr_decoder,
            tokenizer=args.qwen3_asr_tokenizer,
            num_threads=args.num_threads,
            debug=args.debug,
        )
    else:
        raise ValueError("Please specify at least one model")

    return recognizer


def format_timestamp(seconds: float) -> str:
    """Format seconds as an SRT timestamp, i.e., HH:MM:SS,mmm"""
    ms = round(seconds * 1000)
    hours, ms = divmod(ms, 3600 * 1000)
    minutes, ms = divmod(ms, 60 * 1000)
    seconds, ms = divmod(ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{ms:03d}"


@dataclass
class Segment:
    start: float
    duration: float
    text: str = ""

    @property
    def end(self):
        return self.start + self.duration

    def __str__(self):
        s = format_timestamp(self.start)
        s += " --> "
        s += format_timestamp(self.end)
        s += "\n"
        s += self.text
        return s


def main():
    args = get_args()
    if args.start_time_seconds < 0:
        raise ValueError("--start-time-seconds must be non-negative")
    if not args.funasr_nano_encoder_adaptor and not args.qwen3_asr_conv_frontend:
        assert_file_exists(args.tokens)
    vad_models = [
        args.silero_vad_model,
        args.ten_vad_model,
        args.fire_red_vad_model,
    ]
    selected_vad_models = [model for model in vad_models if model]
    if len(selected_vad_models) != 1:
        raise ValueError(
            "Please supply exactly one of --silero-vad-model, "
            "--ten-vad-model, or --fire-red-vad-model"
        )
    assert_file_exists(selected_vad_models[0])

    assert args.num_threads > 0, args.num_threads

    if not Path(args.sound_file).is_file():
        raise ValueError(f"{args.sound_file} does not exist")

    srt_filename = Path(args.sound_file).with_suffix(".srt")
    txt_filename = Path(args.sound_file).with_suffix(".txt")

    existing = [p for p in (srt_filename, txt_filename) if p.exists()]
    if existing:
        for p in existing:
            print(f"warning: {p} exists!", file=sys.stderr)
        sys.exit("Please delete or rename the file(s) above first!")

    assert (
        args.sample_rate == 16000
    ), f"Only sample rate 16000 is supported.Given: {args.sample_rate}"

    recognizer = create_recognizer(args)

    max_duration = args.max_duration_seconds
    if max_duration and max_duration > 0:
        print(
            f"At most {max_duration} seconds after the start time are processed! "
            "Use --max-duration-seconds=0 for the rest of the file."
        )
    else:
        max_duration = 0

    ffmpeg_cmd = [
        "ffmpeg",
    ]
    if args.start_time_seconds > 0:
        ffmpeg_cmd += ["-ss", f"{args.start_time_seconds}"]
    ffmpeg_cmd += [
        "-i",
        args.sound_file,
    ]
    if max_duration > 0:
        ffmpeg_cmd += ["-t", f"{max_duration}"]
    ffmpeg_cmd += [
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",
        "-ar",
        str(args.sample_rate),
        "-",
    ]

    process = subprocess.Popen(
        ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )

    frames_per_read = int(args.sample_rate * 100)  # 100 second

    config = sherpa_onnx.VadModelConfig()
    if args.silero_vad_model:
        config.silero_vad.model = args.silero_vad_model
        config.silero_vad.threshold = 0.2
        config.silero_vad.min_silence_duration = 0.25  # seconds
        config.silero_vad.min_speech_duration = 0.25  # seconds

        # If the current segment is larger than this value, then it increases
        # the threshold to 0.9 internally. After detecting this segment,
        # it resets the threshold to its original value.
        config.silero_vad.max_speech_duration = 5  # seconds

        print("use silero-vad")
    elif args.ten_vad_model:
        config.ten_vad.model = args.ten_vad_model
        config.ten_vad.threshold = 0.2
        config.ten_vad.min_silence_duration = 0.25  # seconds
        config.ten_vad.min_speech_duration = 0.25  # seconds

        # If the current segment is larger than this value, then it increases
        # the threshold to 0.9 internally. After detecting this segment,
        # it resets the threshold to its original value.
        config.ten_vad.max_speech_duration = 5  # seconds

        print("use ten-vad")
    else:
        config.fire_red_vad.model = args.fire_red_vad_model
        config.fire_red_vad.threshold = 0.1
        config.fire_red_vad.min_silence_duration = 0.25  # seconds
        config.fire_red_vad.min_speech_duration = 0.25  # seconds
        config.fire_red_vad.max_speech_duration = 20  # seconds

        print("use fire-red-vad")

    vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=100)
    vad_stream = vad.create_stream()

    segment_list = []

    print("Started!")
    start_t = dt.datetime.now()
    num_processed_samples = 0

    is_eof = False
    # TODO(fangjun): Support multithreads
    while not is_eof:
        # *2 because int16_t has two bytes
        data = process.stdout.read(frames_per_read * 2)
        if not data:
            vad.flush(vad_stream)
            is_eof = True
        else:
            samples = np.frombuffer(data, dtype=np.int16)
            samples = samples.astype(np.float32) / 32768

            num_processed_samples += samples.shape[0]

            vad_stream.accept_waveform(args.sample_rate, samples)

        while vad.is_ready(vad_stream) or not vad.empty(vad_stream):
            if vad.is_ready(vad_stream):
                vad.process(vad_stream)

            while not vad.empty(vad_stream):
                speech = vad.front_of(vad_stream)
                vad.pop(vad_stream)
                stream = recognizer.create_stream()
                stream.accept_waveform(vad.sample_rate, speech.samples)
                recognizer.decode_stream(stream)
                text = stream.result.text
                if text in (".", "The."):
                    continue
                segment = Segment(
                    start=args.start_time_seconds
                    + speech.start / vad.sample_rate,
                    duration=len(speech.samples) / vad.sample_rate,
                )
                segment.text = text
                segment_list.append(segment)

    end_t = dt.datetime.now()
    elapsed_seconds = (end_t - start_t).total_seconds()
    duration = num_processed_samples / 16000
    rtf = elapsed_seconds / duration

    with open(srt_filename, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segment_list):
            print(i + 1, file=f)
            print(seg, file=f)
            print("", file=f)

    with open(txt_filename, "w", encoding="utf-8") as f:
        for seg in segment_list:
            s = format_timestamp(seg.start)
            s += " --> "
            s += format_timestamp(seg.end)
            s += "  "
            s += seg.text
            print(s, file=f)

    print(f"Saved to {srt_filename}")
    print(f"Saved to {txt_filename}")
    print(f"Audio duration:\t{duration:.3f} s")
    print(f"Elapsed:\t{elapsed_seconds:.3f} s")
    print(f"RTF = {elapsed_seconds:.3f}/{duration:.3f} = {rtf:.3f}")
    print("Done!")


if __name__ == "__main__":
    if shutil.which("ffmpeg") is None:
        sys.exit("Please install ffmpeg first!")
    main()
