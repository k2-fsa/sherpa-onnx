#!/usr/bin/env bash
# Copyright 2026 Agoro Oluwatimilehin (agorotimilehin05@gmail.com)

set -ex

# transformers >= 5.27.0 is needed for cohere_asr_v2 support (export only;
# test_onnx.py runs standalone ONNX inference plus kaldi-native-fbank)
pip install "torch" "transformers>=5.27.0" kaldi-native-fbank onnx onnxruntime soundfile

# always sync the checkpoint dir; snapshot_download reuses up-to-date files
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('CohereLabs/cohere-transcribe-2.0-nano', local_dir='./cohere-transcribe-2.0-nano')"

python3 ./export_onnx.py \
  --model-dir ./cohere-transcribe-2.0-nano \
  --output-dir ./onnx \
  --quantize

python3 ./test_onnx.py \
  --model-dir ./cohere-transcribe-2.0-nano \
  --onnx-dir ./onnx

# single-clip check with a wav shipped in the checkpoint repo
python3 ./test_onnx.py \
  --onnx-dir ./onnx \
  --wav ./cohere-transcribe-2.0-nano/tests/audio/en_us-1671__row_000110.wav \
  --language en

# package release dirs, mirroring other scripts/*/run.sh layouts, so the
# export workflow can pick up the tarballs directly
for kind in fp32 int8; do
  if [ "$kind" = "int8" ]; then
    d=sherpa-onnx-cohere-transcribe-2.0-nano-int8
    enc=cohere-encoder.int8.onnx
    dec=cohere-decoder.int8.onnx
  else
    d=sherpa-onnx-cohere-transcribe-2.0-nano
    enc=cohere-encoder.onnx
    dec=cohere-decoder.onnx
  fi
  rm -rf $d $d.tar.bz2
  mkdir -p $d/test_wavs
  cp -v ./onnx/$enc ./onnx/$dec ./onnx/tokens.txt $d/
  cp -v ./cohere-transcribe-2.0-nano/tests/audio/*.wav $d/test_wavs/
  cat > $d/README.md <<EOF
# $d

Exported from https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano
with scripts/cohere_transcribe/v2/export_onnx.py.

See https://github.com/k2-fsa/sherpa-onnx for how to use it with
sherpa-onnx-offline, e.g.

    sherpa-onnx-offline \
      --tokens=./$d/tokens.txt \
      --cohere-transcribe-encoder=./$d/$enc \
      --cohere-transcribe-decoder=./$d/$dec \
      --cohere-transcribe-language=en \
      ./$d/test_wavs/en_us-1671__row_000110.wav
EOF
  tar cjfv $d.tar.bz2 $d
done

ls -lh ./onnx ./*.tar.bz2
