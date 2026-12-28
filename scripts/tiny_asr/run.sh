#!/usr/bin/env bash
# Run from an empty working directory. See export-tiny-asr.yaml for dependencies.
set -euo pipefail

scripts=$(cd "$(dirname "$0")" && pwd)
revision=7a22af6ecb5b28aab96afb92be6b528b079a4d7d
base=https://huggingface.co/TelegramMessenger/TinyASR/resolve/$revision
target=${1:-ko}

fetch() {
  curl -fLsS --retry 3 "$1" -o "$2"
}

fetch "$base/checkpoints/manifest.json" manifest.json
if [[ $target == --matrix ]]; then
  python3 "$scripts/models.py" --matrix "${2:-all}"
  exit
fi

model=$(python3 "$scripts/models.py" "$target")
read -r package arch lang source_path origin sha256 <<<"$model"

checkpoint=${source_path%/*}
mkdir -p recipe "$checkpoint" "$package/test_wavs"
names=(decoder encoder_interface joiner scaling)
if [[ $arch == zapformer ]]; then
  recipe=zapformer_v10
  names+=(zap_subsampling zapformer zapformer_modules zapformer_utils)
else
  recipe=zipformer_v9a
  names+=(scaling_converter subsampling zipformer)
fi

# Only the training code requires k2 and icefall.
for name in "${names[@]}"; do
  fetch "$base/train/$recipe/$name.py" "recipe/$name.py.orig"
  sed -e '/^import k2$/d' \
    -e 's/^from icefall.utils import torch_autocast$/from torch.cuda.amp import autocast as torch_autocast/' \
    -e '/^from icefall.utils import /d' "recipe/$name.py.orig" >"recipe/$name.py"
done
export PYTHONPATH="$PWD/recipe${PYTHONPATH:+:$PYTHONPATH}"

for f in config.json tokens.json "${source_path##*/}"; do
  fetch "$base/$checkpoint/$f" "$checkpoint/$f"
done
echo "$sha256  $source_path" | sha256sum -c -

audio=https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models
case "$lang" in
ko)
  audio=https://huggingface.co/k2-fsa/sherpa-onnx-zipformer-korean-2024-06-24/resolve/4eecf29bd7799383116985ee57ec79239dbab8b4/test_wavs
  samples=(0.wav 1.wav 2.wav 3.wav trans.txt)
  ;;
ja* | zh-* | yue)
  audio=https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/2365baeacb507f821a0c8120fcee3d484dba7a07/test_wavs
  samples=("${lang%%-*}.wav")
  ;;
en | es | fr | de)
  samples=("$lang.wav")
  ;;
*)
  samples=(0.wav)
  audio=
  ;;
esac

if [[ -n $audio ]]; then
  for f in "${samples[@]}"; do
    fetch "$audio/$f" "$package/test_wavs/$f"
  done
  credit="The [sample audio]($audio/${samples[0]}) is for testing inference."
else
  credit=$(python3 "$scripts/download_test_wav.py" "$lang" "$package/test_wavs/0.wav")
fi

fetch "$base/LICENSE" "$package/LICENSE"
cat >"$package/README.md" <<EOF
---
language: "${lang%%[-_]*}"
license: gpl-3.0
pipeline_tag: automatic-speech-recognition
base_model: TelegramMessenger/TinyASR
---

# TinyASR ${arch^} ($lang)

These ONNX models come from the [$origin checkpoint](${base/resolve/blob}/$source_path)
in [TelegramMessenger/TinyASR](${base/resolve/tree}).

The checkpoint's SHA-256 digest is \`$sha256\`.

Run [run.sh](https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/tiny_asr/run.sh)
with the model ID \`$target\` to reproduce this export. The exporter fixes the
language to \`$lang\`, converts the vocabulary to \`tokens.txt\` and uses ONNX
Runtime dynamic quantization for \`*.int8.onnx\`. Recurrent decoders stay in
FP32. Use all three graphs from the same package with greedy search.

The export is verified with [test_onnx.py](https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/tiny_asr/test_onnx.py)
using ONNX Runtime. Recurrent Zipformer TDT and TinyASR RNN-T models require
additional sherpa-onnx runtime support beyond [#4611](https://github.com/k2-fsa/sherpa-onnx/pull/4611).

See [LICENSE](LICENSE) for the upstream model license.
$credit
EOF

cd "$package"
args=(--checkpoint "../$source_path" --language "$lang")
python3 "$scripts/export_onnx.py" "${args[@]}"
ls -lh ./*.onnx
python3 "$scripts/verify_export.py" "${args[@]}" test_wavs/*.wav

for suffix in onnx int8.onnx; do
  decoder=decoder.$suffix
  if [[ ! -f $decoder ]]; then
    decoder=decoder.onnx
  fi
  python3 "$scripts/test_onnx.py" \
    --encoder "encoder.$suffix" \
    --decoder "$decoder" \
    --joiner "joiner.$suffix" \
    --tokens tokens.txt \
    --wav "test_wavs/${samples[0]}"
done
