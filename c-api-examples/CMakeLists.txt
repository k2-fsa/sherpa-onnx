include_directories(${PROJECT_SOURCE_DIR})
add_executable(version-c-api version-c-api.c)
target_link_libraries(version-c-api sherpa-onnx-c-api)

add_executable(offline-machine-translation-c-api
               offline-machine-translation-c-api.c)
target_link_libraries(offline-machine-translation-c-api sherpa-onnx-c-api)

add_executable(decode-file-c-api decode-file-c-api.c)
target_link_libraries(decode-file-c-api sherpa-onnx-c-api)

add_executable(kws-c-api kws-c-api.c)
target_link_libraries(kws-c-api sherpa-onnx-c-api)

add_executable(speech-enhancement-gtcrn-c-api speech-enhancement-gtcrn-c-api.c)
target_link_libraries(speech-enhancement-gtcrn-c-api sherpa-onnx-c-api)

add_executable(source-separation-spleeter-c-api source-separation-spleeter-c-api.c)
target_link_libraries(source-separation-spleeter-c-api sherpa-onnx-c-api)

add_executable(source-separation-uvr-c-api source-separation-uvr-c-api.c)
target_link_libraries(source-separation-uvr-c-api sherpa-onnx-c-api)

add_executable(speech-enhancement-dpdfnet-c-api speech-enhancement-dpdfnet-c-api.c)
target_link_libraries(speech-enhancement-dpdfnet-c-api sherpa-onnx-c-api)

add_executable(online-speech-enhancement-gtcrn-c-api
               online-speech-enhancement-gtcrn-c-api.c)
target_link_libraries(online-speech-enhancement-gtcrn-c-api sherpa-onnx-c-api)

add_executable(online-speech-enhancement-dpdfnet-c-api
               online-speech-enhancement-dpdfnet-c-api.c)
target_link_libraries(online-speech-enhancement-dpdfnet-c-api sherpa-onnx-c-api)

add_executable(speech-enhancement-voxlock-c-api
               speech-enhancement-voxlock-c-api.c)
target_link_libraries(speech-enhancement-voxlock-c-api sherpa-onnx-c-api)

add_executable(speech-enhancement-voxlock-with-voice-sample-c-api
               speech-enhancement-voxlock-with-voice-sample-c-api.c)
target_link_libraries(speech-enhancement-voxlock-with-voice-sample-c-api
                      sherpa-onnx-c-api)

add_executable(online-speech-enhancement-voxlock-c-api
               online-speech-enhancement-voxlock-c-api.c)
target_link_libraries(online-speech-enhancement-voxlock-c-api sherpa-onnx-c-api)

add_executable(online-speech-enhancement-voxlock-with-voice-sample-c-api
               online-speech-enhancement-voxlock-with-voice-sample-c-api.c)
target_link_libraries(online-speech-enhancement-voxlock-with-voice-sample-c-api
                      sherpa-onnx-c-api)

if(SHERPA_ONNX_ENABLE_TTS)
  add_executable(offline-tts-c-api offline-tts-c-api.c)
  target_link_libraries(offline-tts-c-api sherpa-onnx-c-api)

  add_executable(matcha-tts-zh-c-api matcha-tts-zh-c-api.c)
  target_link_libraries(matcha-tts-zh-c-api sherpa-onnx-c-api)

  add_executable(matcha-tts-en-c-api matcha-tts-en-c-api.c)
  target_link_libraries(matcha-tts-en-c-api sherpa-onnx-c-api)

  add_executable(kokoro-tts-en-c-api kokoro-tts-en-c-api.c)
  target_link_libraries(kokoro-tts-en-c-api sherpa-onnx-c-api)

  add_executable(kitten-tts-en-c-api kitten-tts-en-c-api.c)
  target_link_libraries(kitten-tts-en-c-api sherpa-onnx-c-api)

  add_executable(kokoro-tts-zh-en-c-api kokoro-tts-zh-en-c-api.c)
  target_link_libraries(kokoro-tts-zh-en-c-api sherpa-onnx-c-api)

  add_executable(pocket-tts-en-c-api pocket-tts-en-c-api.c)
  target_link_libraries(pocket-tts-en-c-api sherpa-onnx-c-api)

  add_executable(supertonic-tts-en-c-api supertonic-tts-en-c-api.c)
  target_link_libraries(supertonic-tts-en-c-api sherpa-onnx-c-api)

  add_executable(zipvoice-tts-zh-en-c-api zipvoice-tts-zh-en-c-api.c)
  target_link_libraries(zipvoice-tts-zh-en-c-api sherpa-onnx-c-api)

  add_executable(offline-tts-piper-vi-c-api offline-tts-piper-vi-c-api.c)
  target_link_libraries(offline-tts-piper-vi-c-api sherpa-onnx-c-api)
endif()

if(SHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION)
  add_executable(offline-speaker-diarization-c-api offline-speaker-diarization-c-api.c)
  target_link_libraries(offline-speaker-diarization-c-api sherpa-onnx-c-api)

  add_executable(online-speaker-diarization-c-api online-speaker-diarization-c-api.c)
  target_link_libraries(online-speaker-diarization-c-api sherpa-onnx-c-api)
endif()

add_executable(spoken-language-identification-c-api spoken-language-identification-c-api.c)
target_link_libraries(spoken-language-identification-c-api sherpa-onnx-c-api)

add_executable(speaker-identification-c-api speaker-identification-c-api.c)
target_link_libraries(speaker-identification-c-api sherpa-onnx-c-api)

add_executable(streaming-hlg-decode-file-c-api streaming-hlg-decode-file-c-api.c)
target_link_libraries(streaming-hlg-decode-file-c-api sherpa-onnx-c-api)

add_executable(streaming-t-one-ctc-c-api streaming-t-one-ctc-c-api.c)
target_link_libraries(streaming-t-one-ctc-c-api sherpa-onnx-c-api)

add_executable(audio-tagging-c-api audio-tagging-c-api.c)
target_link_libraries(audio-tagging-c-api sherpa-onnx-c-api)

add_executable(add-punctuation-c-api add-punctuation-c-api.c)
target_link_libraries(add-punctuation-c-api sherpa-onnx-c-api)

add_executable(add-punctuation-online-c-api add-punctuation-online-c-api.c)
target_link_libraries(add-punctuation-online-c-api sherpa-onnx-c-api)

add_executable(whisper-c-api whisper-c-api.c)
target_link_libraries(whisper-c-api sherpa-onnx-c-api)

add_executable(fire-red-asr-c-api fire-red-asr-c-api.c)
target_link_libraries(fire-red-asr-c-api sherpa-onnx-c-api)

add_executable(nemo-canary-c-api nemo-canary-c-api.c)
target_link_libraries(nemo-canary-c-api sherpa-onnx-c-api)

add_executable(cohere-transcribe-c-api cohere-transcribe-c-api.c)
target_link_libraries(cohere-transcribe-c-api sherpa-onnx-c-api)

add_executable(nemo-parakeet-c-api nemo-parakeet-c-api.c)
target_link_libraries(nemo-parakeet-c-api sherpa-onnx-c-api)

add_executable(nemo-giga-am-v2-c-api nemo-giga-am-v2-c-api.c)
target_link_libraries(nemo-giga-am-v2-c-api sherpa-onnx-c-api)

add_executable(nemo-ctc-c-api nemo-ctc-c-api.c)
target_link_libraries(nemo-ctc-c-api sherpa-onnx-c-api)

add_executable(streaming-nemo-ctc-c-api streaming-nemo-ctc-c-api.c)
target_link_libraries(streaming-nemo-ctc-c-api sherpa-onnx-c-api)

add_executable(sense-voice-c-api sense-voice-c-api.c)
target_link_libraries(sense-voice-c-api sherpa-onnx-c-api)

add_executable(funasr-nano-c-api funasr-nano-c-api.c)
target_link_libraries(funasr-nano-c-api sherpa-onnx-c-api)

add_executable(qwen3-asr-c-api qwen3-asr-c-api.c)
target_link_libraries(qwen3-asr-c-api sherpa-onnx-c-api)

add_executable(sense-voice-with-hr-c-api sense-voice-with-hr-c-api.c)
target_link_libraries(sense-voice-with-hr-c-api sherpa-onnx-c-api)

add_executable(dolphin-ctc-c-api dolphin-ctc-c-api.c)
target_link_libraries(dolphin-ctc-c-api sherpa-onnx-c-api)

add_executable(moonshine-c-api moonshine-c-api.c)
target_link_libraries(moonshine-c-api sherpa-onnx-c-api)

add_executable(moonshine-v2-c-api moonshine-v2-c-api.c)
target_link_libraries(moonshine-v2-c-api sherpa-onnx-c-api)

add_executable(zipformer-c-api zipformer-c-api.c)
target_link_libraries(zipformer-c-api sherpa-onnx-c-api)

add_executable(zipformer-ctc-hlg-c-api zipformer-ctc-hlg-c-api.c)
target_link_libraries(zipformer-ctc-hlg-c-api sherpa-onnx-c-api)

add_executable(wenet-ctc-c-api wenet-ctc-c-api.c)
target_link_libraries(wenet-ctc-c-api sherpa-onnx-c-api)

add_executable(omnilingual-asr-ctc-c-api omnilingual-asr-ctc-c-api.c)
target_link_libraries(omnilingual-asr-ctc-c-api sherpa-onnx-c-api)

add_executable(medasr-ctc-c-api medasr-ctc-c-api.c)
target_link_libraries(medasr-ctc-c-api sherpa-onnx-c-api)

add_executable(fire-red-asr-ctc-c-api fire-red-asr-ctc-c-api.c)
target_link_libraries(fire-red-asr-ctc-c-api sherpa-onnx-c-api)

add_executable(w2v-bert-ctc-c-api w2v-bert-ctc-c-api.c)
target_link_libraries(w2v-bert-ctc-c-api sherpa-onnx-c-api)

add_executable(streaming-zipformer-c-api streaming-zipformer-c-api.c)
target_link_libraries(streaming-zipformer-c-api sherpa-onnx-c-api)

add_executable(streaming-nemotron-c-api streaming-nemotron-c-api.c)
target_link_libraries(streaming-nemotron-c-api sherpa-onnx-c-api)

add_executable(streaming-zipformer-with-hr-c-api streaming-zipformer-with-hr-c-api.c)
target_link_libraries(streaming-zipformer-with-hr-c-api sherpa-onnx-c-api)

add_executable(paraformer-c-api paraformer-c-api.c)
target_link_libraries(paraformer-c-api sherpa-onnx-c-api)

add_executable(streaming-paraformer-c-api streaming-paraformer-c-api.c)
target_link_libraries(streaming-paraformer-c-api sherpa-onnx-c-api)

add_executable(telespeech-c-api telespeech-c-api.c)
target_link_libraries(telespeech-c-api sherpa-onnx-c-api)

add_executable(vad-sense-voice-c-api vad-sense-voice-c-api.c)
target_link_libraries(vad-sense-voice-c-api sherpa-onnx-c-api)

add_executable(vad-whisper-c-api vad-whisper-c-api.c)
target_link_libraries(vad-whisper-c-api sherpa-onnx-c-api)

add_executable(vad-moonshine-c-api vad-moonshine-c-api.c)
target_link_libraries(vad-moonshine-c-api sherpa-onnx-c-api)

add_executable(streaming-zipformer-buffered-tokens-hotwords-c-api
               streaming-zipformer-buffered-tokens-hotwords-c-api.c)
target_link_libraries(streaming-zipformer-buffered-tokens-hotwords-c-api sherpa-onnx-c-api)

add_executable(streaming-paraformer-buffered-tokens-c-api
               streaming-paraformer-buffered-tokens-c-api.c)
target_link_libraries(streaming-paraformer-buffered-tokens-c-api sherpa-onnx-c-api)

add_executable(streaming-ctc-buffered-tokens-c-api
               streaming-ctc-buffered-tokens-c-api.c)
target_link_libraries(streaming-ctc-buffered-tokens-c-api sherpa-onnx-c-api)

add_executable(keywords-spotter-buffered-tokens-keywords-c-api
               keywords-spotter-buffered-tokens-keywords-c-api.c)
target_link_libraries(keywords-spotter-buffered-tokens-keywords-c-api sherpa-onnx-c-api)

add_executable(offline-tdnn-buffered-tokens-c-api
               offline-tdnn-buffered-tokens-c-api.c)
target_link_libraries(offline-tdnn-buffered-tokens-c-api sherpa-onnx-c-api)

add_executable(forced-alignment-en-c-api forced-alignment-en-c-api.c)
target_link_libraries(forced-alignment-en-c-api sherpa-onnx-c-api)

add_executable(forced-alignment-zh-c-api forced-alignment-zh-c-api.c)
target_link_libraries(forced-alignment-zh-c-api sherpa-onnx-c-api)

if(SHERPA_ONNX_HAS_ALSA)
  add_subdirectory(./asr-microphone-example)
elseif((UNIX AND NOT APPLE) OR LINUX)
  message(WARNING "Not include ./asr-microphone-example since alsa is not available")
endif()

add_executable(vosk-c-api vosk-c-api.c)
target_link_libraries(vosk-c-api sherpa-onnx-c-api)

add_executable(streaming-vosk-c-api streaming-vosk-c-api.c)
target_link_libraries(streaming-vosk-c-api sherpa-onnx-c-api)
