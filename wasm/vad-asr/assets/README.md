# Introduction

## Download VAD models

Download one VAD model and put it into `wasm/vad-asr/assets`:

- [Silero VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx)
- [TEN VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx)
- [FireRed VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx)

The browser example selects the first model it finds in the order Silero, TEN,
then FireRed.

## Download non-streaming ASR models

Please refer to
https://k2-fsa.github.io/sherpa/onnx/pretrained_models/index.html
to download a non-streaming ASR model, i.e., an offline ASR model.

After downloading, you should rename the model files.

The VAD + ASR release workflow packages these four ASR models:

- SenseVoice int8
- Whisper tiny.en
- Nemo Parakeet TDT 0.6B v2 int8
- Zipformer CTC Chinese int8

Please refer to
https://k2-fsa.github.io/sherpa/onnx/lazarus/generate-subtitles.html#download-a-speech-recognition-model
for how to rename.

The renamed file should be put in the current folder( ```/<repo>/wasm/vad-asr/assets```)
Example after download sense-voice model
```
tree ~/work/github/sherpa-onnx/wasm/vad-asr/assets
/home/gxy/work/github/sherpa-onnx/wasm/vad-asr/assets
├── README.md
├── sense-voice.onnx
├── silero_vad.onnx
└── tokens.txt

1 directory, 4 files
```


You can find example build scripts at the following address:

  https://github.com/k2-fsa/sherpa-onnx/blob/master/.github/workflows/wasm-vad-asr.yaml
