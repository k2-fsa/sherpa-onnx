#!/usr/bin/env bash
# Copyright (c)  2026  Anthony Mercer

set -ex

log() {
  # This function is from espnet
  local fname=${BASH_SOURCE[1]##*/}
  echo -e "$(date '+%Y-%m-%d %H:%M:%S') (${fname}:${BASH_LINENO[0]}:${FUNCNAME[1]}) $*"
}

curl -SL -O https://huggingface.co/third-intelligence/Haas-ja-v1.5/resolve/main/Haas-ja-v1.5.nemo

curl -SL -O https://huggingface.co/csukuangfj/reazonspeech-k2-v2-ja-en/resolve/main/test_wavs/test_ja_1.wav
curl -SL -O https://huggingface.co/csukuangfj/reazonspeech-k2-v2-ja-en/resolve/main/test_wavs/test_ja_2.wav
curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ja2.wav

ls -lh

# haas-asr registers the custom KDA modules used by the checkpoint and pins
# NeMo and flash-linear-attention. The export does not run the flash-linear-
# attention kernels, so it works on a CPU.
# torch 2.14.0 brings triton 3.8.0. flash-linear-attention 0.5.2 fails to
# import with triton 3.9.0, which comes with torch 2.15.0.
pip install \
  torch==2.14.0 \
  "haas-asr @ git+https://github.com/third-intelligence/Haas-ASR.git@e8764a8b01a3db66b1260eb43b424c3a3536828a" \
  ipython \
  "kaldi-native-fbank>=1.24.0" \
  librosa \
  onnx \
  onnx_ir \
  onnxruntime \
  soundfile

python3 ./test_quantize_int4.py
python3 ./export_onnx.py
python3 ./quantize_int4.py
ls -lh *.onnx *.weights

for w in test_ja_1.wav test_ja_2.wav ja2.wav; do
  for mode in verbatim intended; do
    for precision in fp32 int8 int4; do
      if [ "$precision" = fp32 ]; then
        encoder=./encoder.onnx
        decoder=./decoder.onnx
        joiner=./joiner.onnx
      elif [ "$precision" = int8 ]; then
        encoder=./encoder.int8.onnx
        decoder=./decoder.int8.onnx
        joiner=./joiner.int8.onnx
      else
        encoder=./encoder.int4.onnx
        decoder=./decoder.mixed.onnx
        joiner=./joiner.mixed.onnx
      fi
      echo "---$precision $mode----"
      python3 ./test_onnx.py \
        --encoder "$encoder" \
        --decoder "$decoder" \
        --joiner "$joiner" \
        --tokens ./tokens.txt \
        --wav "$w" \
        --mode "$mode"
    done
  done
done
