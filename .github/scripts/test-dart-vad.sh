#!/usr/bin/env bash
set -ex
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../dart-api-examples"

pushd vad
for vad in silero ten fire-red; do
  ./run.sh "$vad"
done
rm -f silero_vad.onnx ten-vad.onnx fire_red_vad.onnx
popd

pushd non-streaming-asr
echo '----------VAD with paraformer----------'
for vad in silero ten fire-red; do
  ./run-vad-with-paraformer.sh "$vad"
done
rm -rf sherpa-onnx-*
popd

pushd vad-with-non-streaming-asr

echo '----------Zipformer CTC----------'
for vad in silero ten fire-red; do
  ./run-zipformer-ctc.sh "$vad"
done
rm -rf sherpa-onnx-*

echo '----------Dolphin CTC----------'
for vad in silero ten fire-red; do
  ./run-dolphin-ctc.sh "$vad"
done
rm -rf sherpa-onnx-*

echo '----------TeleSpeech CTC----------'
for vad in silero ten fire-red; do
  ./run-telespeech-ctc.sh "$vad"
done
rm -rf sherpa-onnx-*

echo "----zipformer transducer----"
for vad in silero ten fire-red; do
  ./run-zipformer-transducer.sh "$vad"
done
rm -rf sherpa-onnx-*

echo "----moonshine----"
for vad in silero ten fire-red; do
  ./run-moonshine.sh "$vad"
done
rm -rf sherpa-onnx-*

echo "----whisper----"
for vad in silero ten fire-red; do
  ./run-whisper.sh "$vad"
done
rm -rf sherpa-onnx-*

echo "----paraformer----"
for vad in silero ten fire-red; do
  ./run-paraformer.sh "$vad"
done
rm -rf sherpa-onnx-*

echo "----SenseVoice zh----"
for vad in silero ten fire-red; do
  ./run-sense-voice-zh-2.sh "$vad"
done
for vad in silero ten fire-red; do
  ./run-sense-voice-zh.sh "$vad"
done
rm -rf sherpa-onnx-*

echo "----SenseVoice en----"
for vad in silero ten fire-red; do
  ./run-sense-voice-en.sh "$vad"
done
rm -rf sherpa-onnx-*

popd
