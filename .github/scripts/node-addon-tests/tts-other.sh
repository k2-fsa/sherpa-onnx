#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common.sh"
d=nodejs-addon-examples
echo "dir: $d"
cd "$SCRIPT_DIR/../../../$d"
arch=$(node -p "require('os').arch()")
platform=$(node -p "require('os').platform()")
node_version=$(node -p "process.versions.node.split('.')[0]")

echo "----------tts----------"

# Kokoro and Matcha lexicon examples require this asset in a fresh shard.
# Previously it was left behind by the earlier Kitten TTS test.
download https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-en-us.txt

download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_0.tar.bz2

node ./test_tts_non_streaming_kokoro_zh_en_lexicon.js
node ./test_tts_non_streaming_kokoro_zh_en_lexicon_async.js
ls -lh *.wav
rm -rf kokoro-multi-lang-v1_0

download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-en-v0_19.tar.bz2

node ./test_tts_non_streaming_kokoro_en_lexicon.js
node ./test_tts_non_streaming_kokoro_en_lexicon_async.js
node ./test_tts_non_streaming_kokoro_en_phonemize.js
node ./test_tts_non_streaming_kokoro_en_phonemize_async.js
ls -lh *.wav
rm -rf kokoro-en-v0_19

download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/matcha-icefall-en_US-ljspeech.tar.bz2
download https://github.com/k2-fsa/sherpa-onnx/releases/download/vocoder-models/vocos-22khz-univ.onnx

node ./test_tts_non_streaming_matcha_icefall_en_lexicon.js
node ./test_tts_non_streaming_matcha_icefall_en_lexicon_async.js
node ./test_tts_non_streaming_matcha_icefall_en_phonemize.js
node ./test_tts_non_streaming_matcha_icefall_en_phonemize_async.js
rm vocos-22khz-univ.onnx
rm -rf matcha-icefall-en_US-ljspeech

download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/matcha-icefall-zh-baker.tar.bz2
download https://github.com/k2-fsa/sherpa-onnx/releases/download/vocoder-models/vocos-22khz-univ.onnx

node ./test_tts_non_streaming_matcha_icefall_zh_lexicon.js
node ./test_tts_non_streaming_matcha_icefall_zh_lexicon_async.js
rm vocos-22khz-univ.onnx
rm -rf matcha-icefall-zh-baker
ls -lh *.wav

download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_GB-cori-medium.tar.bz2

node ./test_tts_non_streaming_vits_piper_en_lexicon.js
node ./test_tts_non_streaming_vits_piper_en_lexicon_async.js
node ./test_tts_async_callback_stress_lexicon.js ./vits-piper-en_GB-cori-medium 30
node ./test_tts_non_streaming_vits_piper_en_phonemize.js
node ./test_tts_non_streaming_vits_piper_en_phonemize_async.js
node ./test_tts_async_callback_stress_phonemize.js ./vits-piper-en_GB-cori-medium 30

download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-de_DE-glados-low.tar.bz2

node ./test_tts_non_streaming_vits_piper_de_phonemize.js
node ./test_tts_non_streaming_vits_piper_de_phonemize_async.js

rm -rf vits-piper-de_DE-glados-low
rm -f lexicon-en-us.txt
rm -rf vits-piper-en_GB-cori-medium

download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-vi_VN-vais1000-medium.tar.bz2
download https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-vi.txt
download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vietnamese-tn.tar.bz2

node ./test_tts_non_streaming_vits_piper_vi_lexicon.js
node ./test_tts_non_streaming_vits_piper_vi_lexicon_async.js

rm -rf vits-piper-vi_VN-vais1000-medium vietnamese-tn
rm -f lexicon-vi.txt

download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-coqui-de-css10.tar.bz2

node ./test_tts_non_streaming_vits_coqui_de.js
node ./test_tts_non_streaming_vits_coqui_de_async.js
rm -rf vits-coqui-de-css10

download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-vits-zh-ll.tar.bz2

node ./test_tts_non_streaming_vits_zh_ll_lexicon.js
node ./test_tts_non_streaming_vits_zh_ll_lexicon_async.js
rm -rf sherpa-onnx-vits-zh-ll

download_and_extract https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-icefall-zh-aishell3.tar.bz2

node ./test_tts_non_streaming_vits_zh_aishell3_lexicon.js
node ./test_tts_non_streaming_vits_zh_aishell3_lexicon_async.js
rm -rf vits-icefall-zh-aishell3


ls -lh *.wav
