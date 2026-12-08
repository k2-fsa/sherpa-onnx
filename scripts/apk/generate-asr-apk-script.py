#!/usr/bin/env python3

import argparse
from dataclasses import dataclass

import jinja2

from vosk_models import VOSK_MODELS


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--total",
        type=int,
        default=1,
        help="Number of runners",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Index of the current runner",
    )
    parser.add_argument(
        "--count",
        action="store_true",
        help="Print the total number of models and exit",
    )
    return parser.parse_args()


@dataclass
class Model:
    # We will download
    # https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{model_name}.tar.bz2
    model_name: str

    # The type of the model, e..g, 0, 1, 2. It is hardcoded in the kotlin code
    idx: int

    # e.g., zh, en, zh_en
    lang: str

    # e.g., whisper, paraformer, zipformer
    short_name: str = ""

    # cmd is used to remove extra file from the model directory
    cmd: str = ""

    download_cmd: str = ""
    config_cmd: str = ""

    rule_fsts: str = ""


def get_models():
    models = [
        Model(
            model_name="sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20",
            idx=8,
            lang="bilingual_zh_en",
            short_name="zipformer",
            rule_fsts="itn_zh_number.fst",
            cmd="""
            if [ ! -f itn_zh_number.fst ]; then
              curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/itn_zh_number.fst
            fi
            pushd $model_name
            rm -fv decoder-epoch-99-avg-1.int8.onnx
            rm -fv encoder-epoch-99-avg-1.onnx
            rm -fv joiner-epoch-99-avg-1.onnx

            rm -fv *.sh
            rm -fv bpe.model
            rm -fv README.md
            rm -fv .gitattributes
            rm -fv *state*
            rm -rfv test_wavs

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-streaming-zipformer-en-2023-06-26",
            idx=6,
            lang="en",
            short_name="zipformer2",
            cmd="""
            pushd $model_name
            rm -fv encoder-epoch-99-avg-1-chunk-16-left-128.onnx
            rm -fv decoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx
            rm -fv joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx

            rm -fv README.md
            rm -fv bpe.model
            rm -rfv test_wavs

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="icefall-asr-zipformer-streaming-wenetspeech-20230615",
            idx=3,
            lang="zh",
            short_name="zipformer2",
            rule_fsts="itn_zh_number.fst",
            cmd="""
            if [ ! -f itn_zh_number.fst ]; then
              curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/itn_zh_number.fst
            fi
            pushd $model_name
            rm -fv exp/encoder-epoch-12-avg-4-chunk-16-left-128.onnx
            rm -fv exp/decoder-epoch-12-avg-4-chunk-16-left-128.int8.onnx
            rm -fv exp/joiner-epoch-12-avg-4-chunk-16-left-128.int8.onnx

            rm -fv data/lang_char/lexicon.txt
            rm -fv data/lang_char/words.txt
            rm -rfv test_wavs
            rm -fv README.md

            ls -lh exp/
            ls -lh data/lang_char

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-streaming-zipformer-fr-2023-04-14",
            idx=7,
            lang="fr",
            short_name="zipformer",
            cmd="""
            pushd $model_name
            rm -fv encoder-epoch-29-avg-9-with-averaged-model.onnx
            rm -fv decoder-epoch-29-avg-9-with-averaged-model.int8.onnx
            rm -fv joiner-epoch-29-avg-9-with-averaged-model.int8.onnx

            rm -fv *.sh
            rm -rfv test_wavs
            rm README.md

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23",
            idx=9,
            lang="zh",
            short_name="small_zipformer_14M_2023_02_23",
            rule_fsts="itn_zh_number.fst",
            cmd="""
            if [ ! -f itn_zh_number.fst ]; then
              curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/itn_zh_number.fst
            fi
            pushd $model_name
            rm -fv encoder-epoch-99-avg-1.onnx
            rm -fv decoder-epoch-99-avg-1.int8.onnx
            rm -fv joiner-epoch-99-avg-1.onnx

            rm -fv *.sh
            rm -rf test_wavs
            rm README.md

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-streaming-zipformer-en-20M-2023-02-17",
            idx=10,
            lang="en",
            short_name="small_zipformer_20M_2023_02_17",
            cmd="""
            pushd $model_name
            rm -fv encoder-epoch-99-avg-1.onnx
            rm -fv decoder-epoch-99-avg-1.int8.onnx
            rm -fv joiner-epoch-99-avg-1.onnx

            rm -fv *.sh
            rm -rf test_wavs
            rm README.md

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-nemo-streaming-fast-conformer-ctc-en-80ms",
            idx=11,
            lang="en",
            short_name="nemo_ctc_80ms",
            cmd="""
            pushd $model_name
            rm -rf test_wavs

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-nemo-streaming-fast-conformer-ctc-en-480ms",
            idx=12,
            lang="en",
            short_name="nemo_ctc_480ms",
            cmd="""
            pushd $model_name
            rm -rf test_wavs

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-nemo-streaming-fast-conformer-ctc-en-1040ms",
            idx=13,
            lang="en",
            short_name="nemo_ctc_1040ms",
            cmd="""
            pushd $model_name
            rm -rf test_wavs

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-streaming-zipformer-korean-2024-06-16",
            idx=14,
            lang="ko",
            short_name="zipformer",
            cmd="""
            pushd $model_name
            rm -fv decoder-epoch-99-avg-1.int8.onnx
            rm -fv encoder-epoch-99-avg-1.onnx
            rm -fv joiner-epoch-99-avg-1.onnx

            rm -fv bpe.model
            rm -fv README.md
            rm -fv .gitattributes
            rm -rfv test_wavs

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-streaming-paraformer-bilingual-zh-en",
            idx=5,
            lang="zh_en",
            short_name="paraformer",
            cmd="""
            pushd $model_name
            rm -fv decoder.onnx
            rm -fv encoder.onnx

            rm -rfv test_wavs

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-streaming-zipformer-small-ctc-zh-int8-2025-04-01",
            idx=15,
            lang="zh",
            short_name="int8_small_zipformer_2025_04_01",
            rule_fsts="itn_zh_number.fst",
            cmd="""
            if [ ! -f itn_zh_number.fst ]; then
              curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/itn_zh_number.fst
            fi
            pushd $model_name
            rm -f bpe.model

            rm -rf test_wavs

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-streaming-zipformer-small-ctc-zh-2025-04-01",
            idx=16,
            lang="zh",
            short_name="small_zipformer_2025_04_01",
            rule_fsts="itn_zh_number.fst",
            cmd="""
            if [ ! -f itn_zh_number.fst ]; then
              curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/itn_zh_number.fst
            fi
            pushd $model_name
            rm -f bpe.model

            rm -rf test_wavs

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-streaming-zipformer-ctc-zh-int8-2025-06-30",
            idx=17,
            lang="zh",
            short_name="large_zipformer_int8",
            rule_fsts="itn_zh_number.fst",
            cmd="""
            if [ ! -f itn_zh_number.fst ]; then
              curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/itn_zh_number.fst
            fi
            pushd $model_name
            rm -fv bpe.model

            rm -rf test_wavs

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-streaming-zipformer-ctc-zh-2025-06-30",
            idx=18,
            lang="zh",
            short_name="large_zipformer",
            rule_fsts="itn_zh_number.fst",
            cmd="""
            if [ ! -f itn_zh_number.fst ]; then
              curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/itn_zh_number.fst
            fi
            pushd $model_name
            rm -fv bpe.model

            rm -rf test_wavs

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-streaming-zipformer-ctc-zh-fp16-2025-06-30",
            idx=19,
            lang="zh",
            short_name="large_zipformer_fp16",
            rule_fsts="itn_zh_number.fst",
            cmd="""
            if [ ! -f itn_zh_number.fst ]; then
              curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/itn_zh_number.fst
            fi
            pushd $model_name
            rm -fv bpe.model

            rm -rf test_wavs

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-streaming-zipformer-ctc-zh-int8-2025-06-30",
            idx=20,
            lang="zh",
            short_name="large_zipformer_int8",
            rule_fsts="itn_zh_number.fst",
            cmd="""
            if [ ! -f itn_zh_number.fst ]; then
              curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/itn_zh_number.fst
            fi
            pushd $model_name
            rm -fv bpe.model

            rm -rf test_wavs

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06",
            idx=21,
            lang="en",
            short_name="zipformer_kroko_asr",
            cmd="""
            pushd $model_name
            rm -rf test_wavs

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-streaming-zipformer-es-kroko-2025-08-06",
            idx=22,
            lang="es",
            short_name="zipformer_kroko_asr",
            cmd="""
            pushd $model_name
            rm -rf test_wavs

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-streaming-zipformer-fr-kroko-2025-08-06",
            idx=23,
            lang="fr",
            short_name="zipformer_kroko_asr",
            cmd="""
            pushd $model_name
            rm -rf test_wavs

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-streaming-zipformer-de-kroko-2025-08-06",
            idx=24,
            lang="de",
            short_name="zipformer_kroko_asr",
            cmd="""
            pushd $model_name
            rm -rf test_wavs

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-streaming-zipformer-small-ru-vosk-int8-2025-08-16",
            idx=25,
            lang="ru",
            short_name="small_zipformer_int8_2025_08_16",
            cmd="""
            pushd $model_name
            rm -rf test_wavs
            rm -fv bpe.model

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-streaming-zipformer-small-ru-vosk-2025-08-16",
            idx=26,
            lang="ru",
            short_name="small_zipformer_2025_08_16",
            cmd="""
            pushd $model_name
            rm -rf test_wavs
            rm -fv bpe.model

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-streaming-t-one-russian-2025-09-08",
            idx=27,
            lang="ru",
            short_name="t_one_ctc_2025_09_08",
            cmd="""
            pushd $model_name

            rm -v *.wav

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-nemotron-speech-streaming-en-0.6b-int8-2026-01-14",
            idx=28,
            lang="en",
            short_name="nemotron-speech-streaming-en-0.6b-int8-2026-01-14",
            cmd="""
            pushd $model_name

            rm -rf test_wavs

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-streaming-zipformer-bn-vosk-2026-02-09",
            idx=29,
            lang="bn",
            short_name="bengali_vosk_2026_02_09",
            cmd="""
            pushd $model_name

            rm -rf test_wavs

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-nemotron-speech-streaming-en-0.6b-80ms-int8-2026-04-25",
            idx=30,
            lang="en",
            short_name="nemotron-speech-streaming-en-0.6b-80ms-int8-2026-04-25",
            cmd="""
            pushd $model_name

            rm -rf test_wavs

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25",
            idx=31,
            lang="en",
            short_name="nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25",
            cmd="""
            pushd $model_name

            rm -rf test_wavs

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25",
            idx=32,
            lang="en",
            short_name="nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25",
            cmd="""
            pushd $model_name

            rm -rf test_wavs

            ls -lh

            popd
            """,
        ),
        Model(
            model_name="sherpa-onnx-nemotron-speech-streaming-en-0.6b-1120ms-int8-2026-04-25",
            idx=33,
            lang="en",
            short_name="nemotron-speech-streaming-en-0.6b-1120ms-int8-2026-04-25",
            cmd="""
            pushd $model_name

            rm -rf test_wavs

            ls -lh

            popd
            """,
        ),
    ]

    vosk = [
        Model(
            model_name=name,
            idx=34,
            lang=lang,
            short_name=name,
            download_cmd="""
            curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/${model_name}.zip
            unzip -o ${model_name}.zip
            rm ${model_name}.zip
            """,
            config_cmd="""
            sed -i.bak "s/vosk-model-small-en-us-0.15-onnx-int8/$model_name/g" sherpa-onnx/kotlin-api/OnlineRecognizer.kt
            """,
            cmd="rm -rf $model_name/test_wavs",
        )
        for name, lang, language, size in VOSK_MODELS
        if size < 100_000_000
    ]
    return vosk + models


def main():
    args = get_args()
    all_model_list = get_models()
    if args.count:
        print(len(all_model_list))
        return

    index = args.index
    total = args.total
    assert 0 <= index < total, (index, total)

    num_models = len(all_model_list)

    num_per_runner = num_models // total
    if num_per_runner <= 0:
        raise ValueError(f"num_models: {num_models}, num_runners: {total}")

    start = index * num_per_runner
    end = start + num_per_runner

    remaining = num_models - args.total * num_per_runner

    print(f"{index}/{total}: {start}-{end}/{num_models}")

    d = dict()
    d["model_list"] = all_model_list[start:end]
    if index < remaining:
        s = args.total * num_per_runner + index
        d["model_list"].append(all_model_list[s])
        print(f"{s}/{num_models}")

    filename_list = [
        "./build-apk-asr.sh",
    ]
    for filename in filename_list:
        environment = jinja2.Environment()
        with open(f"{filename}.in") as f:
            s = f.read()
        template = environment.from_string(s)

        s = template.render(**d)
        with open(filename, "w") as f:
            print(s, file=f)


if __name__ == "__main__":
    main()
