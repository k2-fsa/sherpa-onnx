#!/usr/bin/env python3

import argparse
from dataclasses import dataclass

import jinja2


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
    return parser.parse_args()


@dataclass
class Model:
    model_name: str
    short_name: str
    cmd: str = ""
    vad_model_name: str = ""
    vad_name: str = ""
    vad_title: str = ""


def get_models():
    return [
        Model(
            model_name="sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17",
            short_name="vad-asr-sense-voice-int8",
            cmd="""
            pushd $model_name
            mv -v model.int8.onnx ../sense-voice.onnx
            mv -v tokens.txt ../
            popd
            rm -rf $model_name
            sed -i.bak 's/Zipformer/SenseVoice Small int8 supporting English, Chinese, Japanese, Korean, Cantonese 中英日韩粤/g' ../index.html
            git diff
            """,
        ),
        Model(
            model_name="sherpa-onnx-whisper-tiny.en",
            short_name="vad-asr-whisper-tiny-en",
            cmd="""
            pushd $model_name
            mv -v tiny.en-encoder.int8.onnx ../whisper-encoder.onnx
            mv -v tiny.en-decoder.int8.onnx ../whisper-decoder.onnx
            mv -v tiny.en-tokens.txt ../tokens.txt
            popd
            rm -rf $model_name
            sed -i.bak 's/Zipformer/Whisper tiny.en supporting English 英文/g' ../index.html
            git diff
            """,
        ),
        Model(
            model_name="sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
            short_name="vad-asr-nemo-parakeet-tdt-0.6b-v2-int8",
            cmd="""
            pushd $model_name
            mv -v encoder.int8.onnx ../nemo-transducer-encoder.onnx
            mv -v decoder.int8.onnx ../nemo-transducer-decoder.onnx
            mv -v joiner.int8.onnx ../nemo-transducer-joiner.onnx
            mv -v tokens.txt ../
            popd
            rm -rf $model_name
            sed -i.bak 's/Zipformer/Nemo Parakeet TDT 0.6B v2 int8 supporting English 英语/g' ../index.html
            git diff
            """,
        ),
        Model(
            model_name="sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03",
            short_name="vad-asr-zipformer-ctc-zh-int8",
            cmd="""
            pushd $model_name
            mv -v model.int8.onnx ../zipformer-ctc.onnx
            mv -v tokens.txt ../
            mv -v bbpe.model ../
            popd
            rm -rf $model_name
            sed -i.bak 's/Zipformer/Zipformer CTC int8 supporting Chinese 中文/g' ../index.html
            git diff
            """,
        ),
    ]


def get_vad_models():
    return [
        {
            "model_name": "silero_vad.onnx",
            "short_name": "silero-vad",
            "title": '<a href="https://github.com/snakers4/silero-vad">Silero VAD</a>',
        },
        {
            "model_name": "ten-vad.onnx",
            "short_name": "ten-vad",
            "title": '<a href="https://github.com/TEN-framework/ten-vad">TEN VAD</a>',
        },
        {
            "model_name": "fire_red_vad.onnx",
            "short_name": "fire-red-vad",
            "title": '<a href="https://github.com/FireRedTeam/FireRedVAD">FireRed VAD</a>',
        },
    ]


def main():
    args = get_args()
    index = args.index
    total = args.total
    assert 0 <= index < total, (index, total)

    all_model_list = []
    for asr_model in get_models():
        for vad_model in get_vad_models():
            all_model_list.append(
                Model(
                    model_name=asr_model.model_name,
                    short_name=(
                        f"{asr_model.short_name}-{vad_model['short_name']}"
                    ),
                    cmd=asr_model.cmd,
                    vad_model_name=vad_model["model_name"],
                    vad_name=vad_model["short_name"],
                    vad_title=vad_model["title"],
                )
            )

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
        "./run-vad-asr.sh",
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
