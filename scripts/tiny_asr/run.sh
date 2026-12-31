#!/usr/bin/env bash
# Run from an empty working directory. See export-tiny-asr.yaml for dependencies.
set -euo pipefail

scripts=$(cd "$(dirname "$0")" && pwd)
revision=7a22af6ecb5b28aab96afb92be6b528b079a4d7d
base=https://huggingface.co/TelegramMessenger/TinyASR/resolve/$revision
lang=${1:-ko}
pack=$lang
locale=
arch=zapformer
case "$lang" in
  ko)
    source_model="original Korean"
    weights=model.safetensors
    sha256=a1f5fc11fbc3a370d5abb2e7c1e827d029091cd56b7a11e9b00385eea2cf8eb4
    audio=https://huggingface.co/k2-fsa/sherpa-onnx-zipformer-korean-2024-06-24/resolve/4eecf29bd7799383116985ee57ec79239dbab8b4
    samples=(0.wav 1.wav 2.wav 3.wav trans.txt)
    ;;
  ja)
    source_model="dequantized Japanese"
    weights=model.dequantized.safetensors
    sha256=7b9be41eb965c671307c74a477389b986192d01b4b35a2bf525268e3bc014121
    audio=https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/2365baeacb507f821a0c8120fcee3d484dba7a07
    samples=(ja.wav)
    ;;
  lt | lv)
    pack=lt-lv
    source_model="original Lithuanian and Latvian"
    weights=model.safetensors
    sha256=49e5195f9ba771148849c0aba70f714f156507e1c71c6b9d652e7da55f80f117
    locale=${lang}_$lang
    ;;
  kk | ky)
    pack=kk-ky
    source_model="original Kazakh and Kyrgyz"
    weights=model.safetensors
    sha256=6748de2ff5ff57b2bd66dd311b00f47c011f0611f72989808fcb1d1514f58bb3
    case "$lang" in
      kk) locale=kk_kz ;;
      ky) locale=ky_kg ;;
    esac
    ;;
  th | lo)
    pack=th-lo
    source_model="original Thai and Lao"
    weights=model.safetensors
    sha256=5c441ceed14152ac8ef9b40248525ee1c82997d21f16466644da2ca6fc83b2d6
    case "$lang" in
      th) locale=th_th ;;
      lo) locale=lo_la ;;
    esac
    ;;
  zh-hans | zh-hant)
    pack=zh
    arch=zipformer
    source_model="dequantized Chinese"
    weights=model.dequantized.safetensors
    sha256=f875fb6aae8cde09a5df1f503e88560db878f52d5c324ba59590c3938f0bdb15
    locale=cmn_hans_cn
    lang=${lang/zh-h/zh-H}
    ;;
  fr | de)
    pack=fr-de
    arch=zipformer
    source_model="dequantized French and German"
    weights=model.dequantized.safetensors
    sha256=19893e6e4377780f2636779680c6eedee512498f2fb7038c7a78d9e093e5c70b
    locale=${lang}_$lang
    ;;
  en | es | it | pt)
    pack=en-es-it-pt
    arch=zipformer
    source_model="original English, Spanish, Italian and Portuguese"
    weights=model.safetensors
    sha256=d1e1800a1db4a6ea9c4d1f019bc933efa05076c44087b348a7c77e1a2bc85532
    case "$lang" in
      en) locale=en_us ;;
      es) locale=es_419 ;;
      it) locale=it_it ;;
      pt) locale=pt_br ;;
    esac
    ;;
  *)
    echo "Usage: $0 [ko|ja|lt|lv|kk|ky|th|lo|zh-hans|zh-hant|fr|de|en|es|it|pt]" >&2
    exit 1
    ;;
esac

package=sherpa-onnx-tiny-asr-$arch-${lang,,}
checkpoint=checkpoint-$pack
mkdir -p recipe "$checkpoint" "$package/test_wavs"
fetch() {
  curl -fLsS --retry 3 "$1" -o "$2"
}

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
    -e '/^from icefall.utils import /d' "recipe/$name.py.orig" > "recipe/$name.py"
done
export PYTHONPATH="$PWD/recipe${PYTHONPATH:+:$PYTHONPATH}"

for f in config.json tokens.json "$weights"; do
  fetch "$base/checkpoints/float32/$pack/$f" "$checkpoint/$f"
done
python3 - "$checkpoint/$weights" "$sha256" <<'PY'
import hashlib
import sys

with open(sys.argv[1], "rb") as f:
    digest = hashlib.file_digest(f, "sha256").hexdigest()
if digest != sys.argv[2]:
    raise SystemExit("TinyASR checkpoint checksum mismatch")
PY

fetch "$base/LICENSE" "$package/LICENSE"
cat > "$package/README.md" <<EOF
---
language: ${lang%%-*}
license: apache-2.0
pipeline_tag: automatic-speech-recognition
base_model: TelegramMessenger/TinyASR
---

# TinyASR ${arch^} ($lang)

These ONNX models come from the [$source_model checkpoint](${base/resolve/blob}/checkpoints/float32/$pack/$weights)
in [TelegramMessenger/TinyASR](${base/resolve/tree}).

The checkpoint's SHA-256 digest is \`$sha256\`.

[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) exports the encoder,
decoder and joiner with \`scripts/tiny_asr/export_onnx.py\`. The exporter uses
ONNX Runtime dynamic quantization to produce the \`*.int8.onnx\` files from
the FP32 graphs. It converts the upstream \`tokens.json\` to \`tokens.txt\`.

See [LICENSE](LICENSE) for the upstream model license.
EOF

if [[ -n $locale ]]; then
  samples=(0.wav)
  python3 "$scripts/download_test_wav.py" "$locale" "$package/test_wavs/0.wav" >> "$package/README.md"
else
  for f in "${samples[@]}"; do
    fetch "$audio/test_wavs/$f" "$package/test_wavs/$f"
  done
  echo "The [test audio](${audio/resolve/tree}/test_wavs) comes from a separate repository." >> "$package/README.md"
fi

if [[ $arch == zipformer ]]; then
  cat >> "$package/README.md" << 'EOF'

For native inference, use a sherpa-onnx build with
[TinyASR Zipformer support](https://github.com/k2-fsa/sherpa-onnx/pull/4641).
EOF
fi

cd "$package"
args=(--checkpoint "../$checkpoint/$weights" --language "$lang")
python3 "$scripts/export_onnx.py" "${args[@]}"
ls -lh ./*.onnx
python3 "$scripts/verify_export.py" "${args[@]}" test_wavs/*.wav

for suffix in onnx int8.onnx; do
  decoder=decoder.$suffix
  if [[ ! -f $decoder ]]; then
    decoder=decoder.onnx
    cat >> README.md << 'EOF'
The INT8 package keeps the recurrent decoder in FP32. Use
`decoder.onnx` with `encoder.int8.onnx` and `joiner.int8.onnx`.
EOF
  fi
  echo "Testing encoder.$suffix, $decoder and joiner.$suffix"
  python3 "$scripts/test_onnx.py" \
    --encoder "encoder.$suffix" \
    --decoder "$decoder" \
    --joiner "joiner.$suffix" \
    --tokens tokens.txt \
    --wav "test_wavs/${samples[0]}"
done
