# Introduction

This folder contains Go API examples for [sherpa-onnx][sherpa-onnx].

Please refer to the documentation
https://k2-fsa.github.io/sherpa/onnx/go-api/index.html
for details.

- [./add-punctuation](./add-punctuation) It shows how to use
  a punctuation model to add punctuations to text

- [./add-punctuation-online](./add-punctuation-online) It shows how to use
  an online punctuation model to add punctuations and casing to text

- [./add-diacritics](./add-diacritics) It shows how to use
  the CATT diacritization model to add diacritics to Arabic text

- [./offline-machine-translation](./offline-machine-translation) translates
  two English sentences into Chinese with the same VoxNexus text stream.
  Run `cd offline-machine-translation && bash ./run.sh` with Go and cgo enabled.
  The script downloads and extracts the [INT4 model](https://github.com/k2-fsa/sherpa-onnx/releases/tag/mt-models)
  when missing. Keep `shared_weights.data` beside the encoder and decoder.
  Before using or redistributing the weights, read the model's `LICENSE`,
  `GEMMA_TERMS` and `NOTICE`. The weights have their own license.

- [./non-streaming-decode-files](./non-streaming-decode-files) It shows how to use
  a non-streaming ASR model to decode files

- [./non-streaming-vosk-decode-files](./non-streaming-vosk-decode-files) It shows how to use
  an exported Vosk ONNX model for non-streaming ASR

- [./non-streaming-speaker-diarization](./non-streaming-speaker-diarization) It shows how to use
  a speaker segmentation model and a speaker embedding model for speaker diarization.

- [./speech-enhancement-gtcrn](./speech-enhancement-gtcrn) It shows how to use
  the offline speech denoiser API with GTCRN models.

- [./speech-enhancement-dpdfnet](./speech-enhancement-dpdfnet) It shows how to use
  the offline speech denoiser API with DPDFNet models.

- [./streaming-speech-enhancement-gtcrn](./streaming-speech-enhancement-gtcrn) It shows how to use
  the online speech denoiser API with GTCRN models.

- [./streaming-speech-enhancement-dpdfnet](./streaming-speech-enhancement-dpdfnet) It shows how to use
  the online speech denoiser API with DPDFNet models.

- [./speech-enhancement-voxlock](./speech-enhancement-voxlock) It shows how to use
  the offline speech denoiser API with VoxLock.

- [./speech-enhancement-voxlock-with-voice-sample](./speech-enhancement-voxlock-with-voice-sample) It shows how to use
  the offline speech denoiser API with VoxLock and a voice sample.

- [./streaming-speech-enhancement-voxlock](./streaming-speech-enhancement-voxlock) It shows how to use
  the online speech denoiser API with VoxLock.

- [./streaming-speech-enhancement-voxlock-with-voice-sample](./streaming-speech-enhancement-voxlock-with-voice-sample) It shows how to use
  the online speech denoiser API with VoxLock and a voice sample.

- [./non-streaming-tts](./non-streaming-tts) It shows how to use a non-streaming TTS
  model to convert text to speech. It uses a lexicon file for text normalization.

- [./non-streaming-tts-phonemize](./non-streaming-tts-phonemize) It shows how to use a
  non-streaming TTS model to convert text to speech. It phonemizes the text outside of
  sherpa-onnx with [piper-phonemize-go](https://github.com/csukuangfj/piper-phonemize-go)
  and passes the phoneme codepoints to sherpa-onnx.

- [./offline-tts-play](./offline-tts-play) It shows how to use a non-streaming TTS
  model to convert text to speech. It plays the audio back as it is being generated.

- [./zero-shot-pocket-tts](./zero-shot-pocket-tts) It shows how to use a PocketTTS
  model for zero-shot TTS.

- [./zero-shot-pocket-tts-play](./zero-shot-pocket-tts-play) It shows how to use a PocketTTS
  model for zero-shot TTS. It plays the audio back as it is being generated.

- [./zero-shot-zipvoice-tts](./zero-shot-zipvoice-tts) It shows how to use a ZipVoice
  model for zero-shot TTS with the GenerationConfig API.

- [./zero-shot-zipvoice-tts-play](./zero-shot-zipvoice-tts-play) It shows how to use a
  ZipVoice model for zero-shot TTS. It plays the audio back as it is being generated.

- [./real-time-speech-recognition-from-microphone](./real-time-speech-recognition-from-microphone)
  It shows how to use a streaming ASR model to recognize speech from a microphone in real-time

- [./speaker-identification](./speaker-identification) It shows how to use a speaker
  embedding model for speaker identification.

- [./streaming-decode-files](./streaming-decode-files) It shows how to use a streaming
  model for streaming speech recognition

- [./streaming-vosk-decode-files](./streaming-vosk-decode-files) It shows how to use
  an exported Vosk ONNX model for streaming ASR

- [./streaming-hlg-decoding](./streaming-hlg-decoding) It shows how to use a streaming
  model for streaming speech recognition with HLG decoding

- [./vad](./vad) It shows how to save speech segments with Silero, TEN, or FireRed VAD.

- [./vad-asr-paraformer](./vad-asr-paraformer) It shows how to use Silero, TEN, or FireRed VAD + Paraformer
  for speech recognition.

- [./vad-asr-whisper](./vad-asr-whisper) It shows how to use Silero, TEN, or FireRed VAD + Whisper
  for speech recognition.

- [./vad-asr-sense-voice](./vad-asr-sense-voice) It shows how to recognize a WAV
  file using SenseVoice with Silero, TEN, or FireRed VAD.

- [./vad-speaker-identification](./vad-speaker-identification) It shows how to use Go API for VAD + speaker identification.

- [./vad-spoken-language-identification](./vad-spoken-language-identification) It shows how to use Silero, TEN, or FireRed VAD + Whisper
  for spoken language identification.

[sherpa-onnx]: https://github.com/k2-fsa/sherpa-onnx

## Voice activity detection

All VAD examples use an independent `OnlineStream` created by the detector.
They support these models (download **one** into the example directory):

| Model | Download |
|---|---|
| Silero VAD | [silero_vad.onnx](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) |
| TEN VAD | [ten-vad.onnx](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) |
| FireRed VAD | [fire_red_vad.onnx](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx) |

Examples select the first model present, in the order Silero, TEN, FireRed.
If none is present, `run.sh` downloads Silero VAD. To switch models, move the
previous VAD model out of the example directory and download the desired one.
`vad_config.go` and `vad_file.go` are shared using relative symbolic links.

For example, to transcribe a WAV file using FireRed VAD and SenseVoice:

```bash
cd go-api-examples/vad-asr-sense-voice
curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx
./run.sh
```

The runner downloads SenseVoice and `lei-jun-test.wav`. Pass a filename to use
another WAV file:

```bash
./run.sh /path/to/audio.wav
```

The other VAD examples also accept an optional WAV filename. Without one,
`vad`, `vad-asr-whisper`, `vad-asr-paraformer`,
`vad-spoken-language-identification`, and `vad-speaker-identification` capture
audio from the microphone. The standalone `vad` example stops on Enter; the
PortAudio examples stop on Ctrl+C. They flush pending speech before exiting.
PortAudio examples require PortAudio development files (`portaudio19-dev` and
`pkg-config` on Ubuntu, or `brew install portaudio pkg-config` on macOS).

File input uses 0.2-second chunks, including the last short chunk. Examples
check speech state and drain completed segments after each model window, then
flush and drain any final segment. The input sample rate comes from the WAV
file or capture device. Model sample rate and window size use defaults; segment
samples and timestamps use `vad.SampleRate()`.
