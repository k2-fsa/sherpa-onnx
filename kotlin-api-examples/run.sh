#!/usr/bin/env bash
#
# This scripts shows how to build JNI libs for sherpa-onnx
# Note: This scripts runs only on Linux and macOS, though sherpa-onnx
# supports building JNI libs for Windows.

set -ex

if [[ ! -f ../build/lib/libsherpa-onnx-jni.dylib  && ! -f ../build/lib/libsherpa-onnx-jni.so ]]; then
  mkdir -p ../build
  pushd ../build
  cmake \
    -DSHERPA_ONNX_ENABLE_PYTHON=OFF \
    -DSHERPA_ONNX_ENABLE_TESTS=OFF \
    -DSHERPA_ONNX_ENABLE_CHECK=OFF \
    -DBUILD_SHARED_LIBS=ON \
    -DSHERPA_ONNX_ENABLE_PORTAUDIO=OFF \
    -DSHERPA_ONNX_ENABLE_JNI=ON \
    ..

  make -j4
  ls -lh lib
  popd
fi

export LD_LIBRARY_PATH=$PWD/../build/lib:$LD_LIBRARY_PATH
echo $LD_LIBRARY_PATH

function testVersion() {
  out_filename=test_version.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_version.kt \
    VersionInfo.kt

  ls -lh $out_filename

  java -Djava.library.path=../build/lib -jar $out_filename
}

function testVoskAsr() {
  if [ ! -f vosk-model-small-en-us-0.15-onnx-int8/am/final.int8.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
    unzip -o vosk-model-small-en-us-0.15-onnx-int8.zip
    rm vosk-model-small-en-us-0.15-onnx-int8.zip
  fi

  for mode in offline online; do
    out_filename=test_${mode}_vosk.jar
    if [[ "$mode" == "offline" ]]; then
      recognizer=OfflineRecognizer.kt
      stream=OfflineStream.kt
    else
      recognizer=OnlineRecognizer.kt
      stream=OnlineStream.kt
    fi
    kotlinc-jvm -include-runtime -d "$out_filename" \
      "test_${mode}_vosk.kt" \
      "$recognizer" "$stream" \
      KaldiModelConfig.kt \
      FeatureConfig.kt \
      HomophoneReplacerConfig.kt \
      QnnConfig.kt \
      WaveReader.kt \
      faked-asset-manager.kt \
      faked-log.kt

    java -Djava.library.path=../build/lib -jar "$out_filename"
  done
}

function testPocketTts() {
  if [ ! -f ./sherpa-onnx-pocket-tts-int8-2026-01-26/encoder.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-pocket-tts-int8-2026-01-26.tar.bz2
    tar xvf sherpa-onnx-pocket-tts-int8-2026-01-26.tar.bz2
    rm sherpa-onnx-pocket-tts-int8-2026-01-26.tar.bz2
  fi

  out_filename=test_pocket_tts.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_pocket_tts.kt \
    Tts.kt \
    WaveReader.kt \
    faked-asset-manager.kt \
    faked-log.kt

  ls -lh $out_filename

  java -Djava.library.path=../build/lib -jar $out_filename
}

function testOfflineMachineTranslation() {
  if [ ! -f ./sherpa-onnx-voxnexus-mt-0.6b-int4/encoder.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
    tar xvf sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
    rm sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
  fi

  out_filename=test_offline_machine_translation.jar
  kotlinc-jvm -include-runtime -d "$out_filename" \
    test_offline_machine_translation.kt \
    ../sherpa-onnx/kotlin-api/MachineTranslation.kt \
    faked-asset-manager.kt

  ls -lh "$out_filename"
  java -Djava.library.path=../build/lib -jar "$out_filename"
}

function testZipVoiceTtsLexicon() {
  if [ ! -f ./sherpa-onnx-zipvoice-distill-int8-zh-en-emilia/encoder.int8.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-zipvoice-distill-int8-zh-en-emilia.tar.bz2
    tar xvf sherpa-onnx-zipvoice-distill-int8-zh-en-emilia.tar.bz2
    rm sherpa-onnx-zipvoice-distill-int8-zh-en-emilia.tar.bz2
  fi

  if [ ! -f ./vocos_24khz.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/vocoder-models/vocos_24khz.onnx
  fi

  out_filename=test_zipvoice_tts_lexicon.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_zipvoice_tts_lexicon.kt \
    Tts.kt \
    WaveReader.kt \
    faked-asset-manager.kt \
    faked-log.kt

  ls -lh $out_filename

  java -Djava.library.path=../build/lib -jar $out_filename
}

function testSupertonicTts() {
  if [ ! -f ./sherpa-onnx-supertonic-3-tts-int8-2026-05-11/duration_predictor.int8.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2
    tar xvf sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2
    rm sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2
  fi

  out_filename=test_supertonic_tts.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_supertonic_tts.kt \
    Tts.kt \
    WaveReader.kt \
    faked-asset-manager.kt \
    faked-log.kt

  ls -lh $out_filename

  java -Djava.library.path=../build/lib -jar $out_filename
}

function testSpeakerEmbeddingExtractor() {
  if [ ! -f ./3dspeaker_speech_eres2net_large_sv_zh-cn_3dspeaker_16k.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_large_sv_zh-cn_3dspeaker_16k.onnx
  fi

  if [ ! -f ./speaker1_a_cn_16k.wav ]; then
    curl -fSL -O https://github.com/csukuangfj/sr-data/raw/main/test/3d-speaker/speaker1_a_cn_16k.wav
  fi

  if [ ! -f ./speaker1_b_cn_16k.wav ]; then
    curl -fSL -O https://github.com/csukuangfj/sr-data/raw/main/test/3d-speaker/speaker1_b_cn_16k.wav
  fi

  if [ ! -f ./speaker2_a_cn_16k.wav ]; then
    curl -fSL -O https://github.com/csukuangfj/sr-data/raw/main/test/3d-speaker/speaker2_a_cn_16k.wav
  fi

  out_filename=test_speaker_id.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_speaker_id.kt \
    OnlineStream.kt \
    Speaker.kt \
    SpeakerEmbeddingExtractorConfig.kt \
    WaveReader.kt \
    faked-asset-manager.kt \
    faked-log.kt

  ls -lh $out_filename

  java -Djava.library.path=../build/lib -jar $out_filename
}


function testOnlineAsr() {
  if [ ! -f ./sherpa-onnx-streaming-t-one-russian-2025-09-08/tokens.txt ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-t-one-russian-2025-09-08.tar.bz2
    tar xvf sherpa-onnx-streaming-t-one-russian-2025-09-08.tar.bz2
    rm sherpa-onnx-streaming-t-one-russian-2025-09-08.tar.bz2
  fi

  if [ ! -f ./sherpa-onnx-streaming-zipformer-en-2023-02-21/tokens.txt ]; then
    git lfs install
    GIT_CLONE_PROTECTION_ACTIVE=false git clone https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-02-21
  fi

  if [ ! -f ./sherpa-onnx-nemo-streaming-fast-conformer-ctc-en-80ms/tokens.txt ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-streaming-fast-conformer-ctc-en-80ms.tar.bz2
    tar xvf sherpa-onnx-nemo-streaming-fast-conformer-ctc-en-80ms.tar.bz2
    rm sherpa-onnx-nemo-streaming-fast-conformer-ctc-en-80ms.tar.bz2
  fi

  if [ ! -d ./sherpa-onnx-streaming-zipformer-ctc-multi-zh-hans-2023-12-13 ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-ctc-multi-zh-hans-2023-12-13.tar.bz2
    tar xvf sherpa-onnx-streaming-zipformer-ctc-multi-zh-hans-2023-12-13.tar.bz2
    rm sherpa-onnx-streaming-zipformer-ctc-multi-zh-hans-2023-12-13.tar.bz2
  fi

  if [ ! -d ./sherpa-onnx-streaming-zipformer-ctc-small-2024-03-18 ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-ctc-small-2024-03-18.tar.bz2
    tar xvf sherpa-onnx-streaming-zipformer-ctc-small-2024-03-18.tar.bz2
    rm sherpa-onnx-streaming-zipformer-ctc-small-2024-03-18.tar.bz2
  fi

  out_filename=test_online_asr.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_online_asr.kt \
    FeatureConfig.kt \
    HomophoneReplacerConfig.kt \
    QnnConfig.kt \
    OnlineRecognizer.kt \
    KaldiModelConfig.kt \
    OnlineStream.kt \
    WaveReader.kt \
    faked-asset-manager.kt \
    faked-log.kt

  ls -lh $out_filename

  java -Djava.library.path=../build/lib -jar $out_filename
}

function setupPhonemize() {
  # Download the piper-phonemize JVM jar and the native jar for this platform.
  # The espeak-ng-data used by the phonemizer is embedded in those jars; it
  # only feeds piper-phonemize, not sherpa-onnx.
  PIPER_PHONEMIZE_VERSION=v1.6.1
  PIPER_BASE_URL=https://jitpack.io/com/github/csukuangfj/piper-phonemize

  # The native jar must match the JVM's architecture, not the shell's: Git
  # Bash on Windows ARM reports x86_64 while the JVM is aarch64. This mirrors
  # LibraryUtils.getOsArch() so the jar's internal resource path is found.
  jvm_props=$(java -XshowSettings:properties -version 2>&1)
  jvm_os=$(printf '%s\n' "$jvm_props" | sed -n 's/.*os\.name = //p' | head -1 |
    tr '[:upper:]' '[:lower:]')
  jvm_arch=$(printf '%s\n' "$jvm_props" | sed -n 's/.*os\.arch = //p' | head -1 |
    tr '[:upper:]' '[:lower:]')

  case "$jvm_os" in
    *mac* | *darwin*) piper_os=osx ;;
    *win*) piper_os=win ;;
    *nux*) piper_os=linux ;;
    *)
      echo "Unsupported OS: $jvm_os" >&2
      exit 1
      ;;
  esac

  case "$jvm_arch" in
    amd64* | x86_64*) piper_arch=x64 ;;
    aarch64* | arm64*)
      if [ "$piper_os" = "win" ]; then piper_arch=arm64; else piper_arch=aarch64; fi
      ;;
    x86*) piper_arch=x86 ;;
    arm*) piper_arch=arm ;;
    *)
      echo "Unsupported architecture: $jvm_arch" >&2
      exit 1
      ;;
  esac

  piper_plat="$piper_os-$piper_arch"

  PIPER_JVM_JAR=piper-phonemize-jvm-$PIPER_PHONEMIZE_VERSION.jar
  piper_native_jar=piper-phonemize-native-lib-$piper_plat-$PIPER_PHONEMIZE_VERSION.jar

  if [ ! -f ./$PIPER_JVM_JAR ]; then
    curl -fSL -O $PIPER_BASE_URL/piper-phonemize-jvm/$PIPER_PHONEMIZE_VERSION/$PIPER_JVM_JAR
  fi

  if [ ! -f ./$piper_native_jar ]; then
    curl -fSL -O \
      $PIPER_BASE_URL/piper-phonemize-native-lib-$piper_plat/$PIPER_PHONEMIZE_VERSION/$piper_native_jar
  fi

  case "$jvm_os" in
    *win*) piper_sep=';' ;;
    *) piper_sep=':' ;;
  esac

  export PIPER_CLASSPATH="$PIPER_JVM_JAR$piper_sep$piper_native_jar"
}

function testTtsLexicon() {
  if [ ! -f ./vits-piper-en_US-amy-low/en_US-amy-low.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_US-amy-low.tar.bz2
    tar xf vits-piper-en_US-amy-low.tar.bz2
    rm vits-piper-en_US-amy-low.tar.bz2
  fi

  if [ ! -f ./matcha-icefall-zh-baker/model-steps-3.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/matcha-icefall-zh-baker.tar.bz2
    tar xvf matcha-icefall-zh-baker.tar.bz2
    rm matcha-icefall-zh-baker.tar.bz2
  fi

  if [ ! -f ./vocos-22khz-univ.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/vocoder-models/vocos-22khz-univ.onnx
  fi

  if [ ! -f ./kokoro-multi-lang-v1_0/model.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_0.tar.bz2
    tar xf kokoro-multi-lang-v1_0.tar.bz2
    rm kokoro-multi-lang-v1_0.tar.bz2
  fi

  if [ ! -f ./kokoro-en-v0_19/model.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-en-v0_19.tar.bz2
    tar xf kokoro-en-v0_19.tar.bz2
    rm kokoro-en-v0_19.tar.bz2
  fi

  if [ ! -f ./kitten-nano-en-v0_1-fp16/model.fp16.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kitten-nano-en-v0_1-fp16.tar.bz2
    tar xf kitten-nano-en-v0_1-fp16.tar.bz2
    rm kitten-nano-en-v0_1-fp16.tar.bz2
  fi

  if [ ! -f ./lexicon-en-us.txt ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-en-us.txt
  fi

  out_filename=test_tts_lexicon.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_tts_lexicon.kt \
    Tts.kt \
    faked-asset-manager.kt \
    faked-log.kt

  ls -lh $out_filename

  java -Djava.library.path=../build/lib -jar $out_filename
}

function testTtsPiperViLexicon() {
  if [ ! -f ./vits-piper-vi_VN-vais1000-medium/tokens.txt ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-vi_VN-vais1000-medium.tar.bz2
    tar xf vits-piper-vi_VN-vais1000-medium.tar.bz2
    rm vits-piper-vi_VN-vais1000-medium.tar.bz2
  fi

  if [ ! -f ./lexicon-vi.txt ]; then
    (
      tmp_lexicon=$(mktemp ./lexicon-vi.txt.XXXXXX)
      trap 'rm -f "$tmp_lexicon"' EXIT
      curl -fSL -o "$tmp_lexicon" https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-vi.txt
      mv "$tmp_lexicon" ./lexicon-vi.txt
    )
  fi

  if [ ! -f ./vietnamese-tn/vietnamese_tn.fst ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vietnamese-tn.tar.bz2
    tar xf vietnamese-tn.tar.bz2
    rm vietnamese-tn.tar.bz2
  fi

  out_filename=test_tts_piper_vi_lexicon.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_tts_piper_vi_lexicon.kt \
    Tts.kt \
    faked-asset-manager.kt \
    faked-log.kt

  ls -lh $out_filename

  java -Dfile.encoding=UTF-8 -Dstdout.encoding=UTF-8 -Dstderr.encoding=UTF-8 \
    -Djava.library.path=../build/lib -jar $out_filename
}

function testTtsPhonemize() {
  if [ ! -f ./vits-piper-en_US-amy-low/en_US-amy-low.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_US-amy-low.tar.bz2
    tar xf vits-piper-en_US-amy-low.tar.bz2
    rm vits-piper-en_US-amy-low.tar.bz2
  fi

  if [ ! -f ./kokoro-en-v0_19/model.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-en-v0_19.tar.bz2
    tar xf kokoro-en-v0_19.tar.bz2
    rm kokoro-en-v0_19.tar.bz2
  fi

  if [ ! -f ./kitten-nano-en-v0_1-fp16/model.fp16.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kitten-nano-en-v0_1-fp16.tar.bz2
    tar xf kitten-nano-en-v0_1-fp16.tar.bz2
    rm kitten-nano-en-v0_1-fp16.tar.bz2
  fi

  if [ ! -f ./vits-piper-de_DE-glados-low/de_DE-glados-low.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-de_DE-glados-low.tar.bz2
    tar xf vits-piper-de_DE-glados-low.tar.bz2
    rm vits-piper-de_DE-glados-low.tar.bz2
  fi

  setupPhonemize

  out_filename=test_tts_phonemize.jar
  kotlinc-jvm -include-runtime -cp "$PIPER_JVM_JAR" -d $out_filename \
    test_tts_phonemize.kt \
    Tts.kt \
    faked-asset-manager.kt \
    faked-log.kt

  ls -lh $out_filename

  java -Djava.library.path=../build/lib \
    -cp "$out_filename:$PIPER_CLASSPATH" \
    com.k2fsa.sherpa.onnx.Test_tts_phonemizeKt
}

function testAudioTagging() {
  if [ ! -d sherpa-onnx-zipformer-audio-tagging-2024-04-09 ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/audio-tagging-models/sherpa-onnx-zipformer-audio-tagging-2024-04-09.tar.bz2
    tar xvf sherpa-onnx-zipformer-audio-tagging-2024-04-09.tar.bz2
    rm sherpa-onnx-zipformer-audio-tagging-2024-04-09.tar.bz2
  fi

  out_filename=test_audio_tagging.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_audio_tagging.kt \
    AudioTagging.kt \
    OfflineStream.kt \
    WaveReader.kt \
    faked-asset-manager.kt \
    faked-log.kt

  ls -lh $out_filename

  java -Djava.library.path=../build/lib -jar $out_filename
}


function testSpokenLanguageIdentification() {
  if [ ! -f ./sherpa-onnx-whisper-tiny/tiny-encoder.int8.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.tar.bz2
    tar xvf sherpa-onnx-whisper-tiny.tar.bz2
    rm sherpa-onnx-whisper-tiny.tar.bz2
  fi

  if [ ! -f ./spoken-language-identification-test-wavs/ar-arabic.wav ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/spoken-language-identification-test-wavs.tar.bz2
    tar xvf spoken-language-identification-test-wavs.tar.bz2
    rm spoken-language-identification-test-wavs.tar.bz2
  fi

  out_filename=test_language_id.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_language_id.kt \
    SpokenLanguageIdentification.kt \
    OfflineStream.kt \
    WaveReader.kt \
    faked-asset-manager.kt \
    faked-log.kt

  ls -lh $out_filename

  java -Djava.library.path=../build/lib -jar $out_filename
}

function testOfflineAsr() {
  if [ ! -f ./sherpa-onnx-dolphin-base-ctc-multi-lang-int8-2025-04-02/model.int8.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-dolphin-base-ctc-multi-lang-int8-2025-04-02.tar.bz2
    tar xvf sherpa-onnx-dolphin-base-ctc-multi-lang-int8-2025-04-02.tar.bz2
    rm sherpa-onnx-dolphin-base-ctc-multi-lang-int8-2025-04-02.tar.bz2
    ls -lh sherpa-onnx-dolphin-base-ctc-multi-lang-int8-2025-04-02
  fi

  if [ ! -f ./sherpa-onnx-fire-red-asr-large-zh_en-2025-02-16/encoder.int8.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-fire-red-asr-large-zh_en-2025-02-16.tar.bz2
    tar xvf sherpa-onnx-fire-red-asr-large-zh_en-2025-02-16.tar.bz2
    rm sherpa-onnx-fire-red-asr-large-zh_en-2025-02-16.tar.bz2
    ls -lh sherpa-onnx-fire-red-asr-large-zh_en-2025-02-16
  fi

  if [ ! -f ./sherpa-onnx-moonshine-tiny-en-int8/tokens.txt ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-moonshine-tiny-en-int8.tar.bz2
    tar xvf sherpa-onnx-moonshine-tiny-en-int8.tar.bz2
    rm sherpa-onnx-moonshine-tiny-en-int8.tar.bz2
  fi

  if [ ! -f ./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/tokens.txt ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
    tar xvf sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
    rm sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
  fi

  if [ ! -f ./sherpa-onnx-whisper-tiny.en/tiny.en-encoder.int8.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2
    tar xvf sherpa-onnx-whisper-tiny.en.tar.bz2
    rm sherpa-onnx-whisper-tiny.en.tar.bz2
  fi

  if [ ! -f ./sherpa-onnx-nemo-ctc-en-citrinet-512/tokens.txt ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-ctc-en-citrinet-512.tar.bz2
    tar xvf sherpa-onnx-nemo-ctc-en-citrinet-512.tar.bz2
    rm sherpa-onnx-nemo-ctc-en-citrinet-512.tar.bz2
  fi

  if [ ! -f ./sherpa-onnx-paraformer-zh-2023-09-14/tokens.txt ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2
    tar xvf sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2
    rm sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2
  fi

  if [ ! -f ./sherpa-onnx-zipformer-multi-zh-hans-2023-9-2/tokens.txt ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipformer-multi-zh-hans-2023-9-2.tar.bz2
    tar xvf sherpa-onnx-zipformer-multi-zh-hans-2023-9-2.tar.bz2
    rm sherpa-onnx-zipformer-multi-zh-hans-2023-9-2.tar.bz2
  fi

  if [ ! -f ./sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03/model.int8.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03.tar.bz2

    tar xvf sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03.tar.bz2
    rm sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03.tar.bz2
  fi

  out_filename=test_offline_asr.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_offline_asr.kt \
    FeatureConfig.kt \
    QnnConfig.kt \
    HomophoneReplacerConfig.kt \
    OfflineRecognizer.kt \
    KaldiModelConfig.kt \
    OfflineStream.kt \
    WaveReader.kt \
    faked-asset-manager.kt

  ls -lh $out_filename
  java -Djava.library.path=../build/lib -jar $out_filename
}

function testInverseTextNormalizationOfflineAsr() {
  if [ ! -f ./sherpa-onnx-paraformer-zh-2023-09-14/tokens.txt ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2
    tar xvf sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2
    rm sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2
  fi

  if [ ! -f ./itn-zh-number.wav ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/itn-zh-number.wav
  fi

  if [ ! -f ./itn_zh_number.fst ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/itn_zh_number.fst
  fi

  out_filename=test_itn_offline_asr.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_itn_offline_asr.kt \
    FeatureConfig.kt \
    QnnConfig.kt \
    HomophoneReplacerConfig.kt \
    OfflineRecognizer.kt \
    KaldiModelConfig.kt \
    OfflineStream.kt \
    WaveReader.kt \
    faked-asset-manager.kt

  ls -lh $out_filename
  java -Djava.library.path=../build/lib -jar $out_filename
}

function testInverseTextNormalizationOnlineAsr() {
  if [ ! -f ./sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/tokens.txt ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2
    tar xvf sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2
    rm sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2
  fi

  if [ ! -f ./itn-zh-number.wav ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/itn-zh-number.wav
  fi

  if [ ! -f ./itn_zh_number.fst ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/itn_zh_number.fst
  fi

  out_filename=test_itn_online_asr.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_itn_online_asr.kt \
    FeatureConfig.kt \
    HomophoneReplacerConfig.kt \
    QnnConfig.kt \
    OnlineRecognizer.kt \
    KaldiModelConfig.kt \
    OnlineStream.kt \
    WaveReader.kt \
    faked-asset-manager.kt

  ls -lh $out_filename
  java -Djava.library.path=../build/lib -jar $out_filename
}

function testOfflinePunctuation() {
  if [ ! -f ./sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12/model.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/punctuation-models/sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12.tar.bz2
    tar xvf sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12.tar.bz2
    rm sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12.tar.bz2
  fi

  out_filename=test_offline_punctuation.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    ./test_offline_punctuation.kt \
    ./OfflinePunctuation.kt \
    faked-asset-manager.kt \
    faked-log.kt

  ls -lh $out_filename

  java -Djava.library.path=../build/lib -jar $out_filename
}

function testOfflineDiacritization() {
  if [[ ! -f ./catt_eo_model_onnx/encoder.onnx || ! -f ./catt_eo_model_onnx/decoder.onnx ]]; then
    curl -SL -O https://github.com/abjadai/catt/releases/download/v2/eo_model_onnx.zip
    rm -rf catt_eo_model_onnx
    unzip -o eo_model_onnx.zip -d catt_eo_model_onnx
    rm eo_model_onnx.zip
  fi

  out_filename=test_offline_diacritization.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    ./test_offline_diacritization.kt \
    ./OfflineDiacritization.kt \
    faked-asset-manager.kt \
    faked-log.kt

  ls -lh $out_filename

  java -Djava.library.path=../build/lib -jar $out_filename
}

function testOnlinePunctuation() {
  if [ ! -f ./sherpa-onnx-online-punct-en-2024-08-06/model.int8.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/punctuation-models/sherpa-onnx-online-punct-en-2024-08-06.tar.bz2
    tar xvf sherpa-onnx-online-punct-en-2024-08-06.tar.bz2
    rm sherpa-onnx-online-punct-en-2024-08-06.tar.bz2
  fi

  out_filename=test_online_punctuation.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    ./test_online_punctuation.kt \
    ./OnlinePunctuation.kt \
    faked-asset-manager.kt \
    faked-log.kt

  ls -lh $out_filename

  java -Djava.library.path=../build/lib -jar $out_filename
}

function testOfflineSpeakerDiarization() {
  if [ ! -f ./sherpa-onnx-pyannote-segmentation-3-0/model.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2
    tar xvf sherpa-onnx-pyannote-segmentation-3-0.tar.bz2
    rm sherpa-onnx-pyannote-segmentation-3-0.tar.bz2
  fi

  if [ ! -f ./3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx
  fi

  if [ ! -f ./0-four-speakers-zh.wav ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/0-four-speakers-zh.wav
  fi

  out_filename=test_offline_speaker_diarization.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_offline_speaker_diarization.kt \
    OfflineSpeakerDiarization.kt \
    Speaker.kt \
    SpeakerEmbeddingExtractorConfig.kt \
    OnlineStream.kt \
    WaveReader.kt \
    faked-asset-manager.kt \
    faked-log.kt

  ls -lh $out_filename

  java -Djava.library.path=../build/lib -jar $out_filename
}

function testOfflineSpeechDenoiser() {
  if [ ! -f ./gtcrn_simple.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx
  fi

  if [ ! -f ./dpdfnet_baseline.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/dpdfnet_baseline.onnx
  fi

  if [ ! -f ./inp_16k.wav ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/inp_16k.wav
  fi

  out_filename=test_offline_speech_denoiser_gtcrn.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_offline_speech_denoiser.kt \
    OfflineSpeechDenoiser.kt \
    DenoisedAudio.kt \
    WaveReader.kt \
    faked-asset-manager.kt \
    faked-log.kt

  ls -lh $out_filename

  java -Djava.library.path=../build/lib -jar $out_filename

  out_filename=test_offline_speech_denoiser_dpdfnet.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_offline_speech_denoiser_dpdfnet.kt \
    OfflineSpeechDenoiser.kt \
    DenoisedAudio.kt \
    WaveReader.kt \
    faked-asset-manager.kt \
    faked-log.kt

  ls -lh $out_filename

  java -Djava.library.path=../build/lib -jar $out_filename

  ls -lh *.wav
}

function testOnlineSpeechDenoiser() {
  if [ ! -f ./gtcrn_simple.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx
  fi

  if [ ! -f ./dpdfnet_baseline.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/dpdfnet_baseline.onnx
  fi

  if [ ! -f ./inp_16k.wav ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/inp_16k.wav
  fi

  out_filename=test_online_speech_denoiser.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_online_speech_denoiser.kt \
    OnlineSpeechDenoiser.kt \
    OfflineSpeechDenoiser.kt \
    DenoisedAudio.kt \
    WaveReader.kt \
    faked-asset-manager.kt \
    faked-log.kt

  ls -lh $out_filename

  java -Djava.library.path=../build/lib -jar $out_filename

  ls -lh *.wav
}

function testOfflineSenseVoiceWithHr() {
  if [ ! -f ./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/tokens.txt ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
    tar xvf sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
    rm sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
  fi

  if [ ! -d dict ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/hr-files/dict.tar.bz2
    tar xf dict.tar.bz2
    rm dict.tar.bz2

    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/hr-files/replace.fst
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/hr-files/test-hr.wav
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/hr-files/lexicon.txt
  fi

  out_filename=test_offline_sense_voice_with_hr.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_offline_sense_voice_with_hr.kt \
    FeatureConfig.kt \
    QnnConfig.kt \
    HomophoneReplacerConfig.kt \
    OfflineRecognizer.kt \
    KaldiModelConfig.kt \
    OfflineStream.kt \
    WaveReader.kt \
    faked-asset-manager.kt

  ls -lh $out_filename
  java -Djava.library.path=../build/lib -jar $out_filename
}

function testOfflineNeMoCanary() {
  if [ ! -f sherpa-onnx-nemo-canary-180m-flash-en-es-de-fr-int8/encoder.int8.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-canary-180m-flash-en-es-de-fr-int8.tar.bz2
    tar xvf sherpa-onnx-nemo-canary-180m-flash-en-es-de-fr-int8.tar.bz2
    rm sherpa-onnx-nemo-canary-180m-flash-en-es-de-fr-int8.tar.bz2
  fi

  out_filename=test_offline_nemo_canary.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_offline_nemo_canary.kt \
    FeatureConfig.kt \
    QnnConfig.kt \
    HomophoneReplacerConfig.kt \
    OfflineRecognizer.kt \
    KaldiModelConfig.kt \
    OfflineStream.kt \
    WaveReader.kt \
    faked-asset-manager.kt

  ls -lh $out_filename
  java -Djava.library.path=../build/lib -jar $out_filename
}


function testOfflineOmnilingualAsrCtc() {
  if [ ! -f sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12/tokens.txt ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12.tar.bz2
    tar xvf sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12.tar.bz2
    rm sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12.tar.bz2
  fi

  out_filename=test_offline_omnilingual_asr_ctc.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_offline_omnilingual_asr_ctc.kt \
    FeatureConfig.kt \
    QnnConfig.kt \
    HomophoneReplacerConfig.kt \
    OfflineRecognizer.kt \
    KaldiModelConfig.kt \
    OfflineStream.kt \
    WaveReader.kt \
    faked-asset-manager.kt

  ls -lh $out_filename
  java -Djava.library.path=../build/lib -jar $out_filename
}

function testOfflineMedAsrCtc() {
  if [ ! -f ./sherpa-onnx-medasr-ctc-en-int8-2025-12-25/tokens.txt ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-medasr-ctc-en-int8-2025-12-25.tar.bz2
    tar xvf sherpa-onnx-medasr-ctc-en-int8-2025-12-25.tar.bz2
    rm sherpa-onnx-medasr-ctc-en-int8-2025-12-25.tar.bz2
  fi

  out_filename=test_offline_medasr_ctc.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_offline_medasr_ctc.kt \
    FeatureConfig.kt \
    QnnConfig.kt \
    HomophoneReplacerConfig.kt \
    OfflineRecognizer.kt \
    KaldiModelConfig.kt \
    OfflineStream.kt \
    WaveReader.kt \
    faked-asset-manager.kt

  ls -lh $out_filename
  java -Djava.library.path=../build/lib -jar $out_filename
}

function testOfflineMoonshineAsrV2() {
  if [ ! -f ./sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27/encoder_model.ort ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27.tar.bz2
    tar xvf sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27.tar.bz2
    rm sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27.tar.bz2
  fi

  out_filename=test_offline_moonshine_asr_v2.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_offline_moonshine_asr_v2.kt \
    FeatureConfig.kt \
    QnnConfig.kt \
    HomophoneReplacerConfig.kt \
    OfflineRecognizer.kt \
    KaldiModelConfig.kt \
    OfflineStream.kt \
    WaveReader.kt \
    faked-asset-manager.kt

  ls -lh $out_filename
  java -Djava.library.path=../build/lib -jar $out_filename
}

function testOfflineFireRedAsrCtc() {
  if [ ! -f ./sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25/tokens.txt ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25.tar.bz2
    tar xvf sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25.tar.bz2
    rm sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25.tar.bz2
  fi

  out_filename=test_offline_fire_red_asr_ctc.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_offline_fire_red_asr_ctc.kt \
    FeatureConfig.kt \
    QnnConfig.kt \
    HomophoneReplacerConfig.kt \
    OfflineRecognizer.kt \
    KaldiModelConfig.kt \
    OfflineStream.kt \
    WaveReader.kt \
    faked-asset-manager.kt

  ls -lh $out_filename
  java -Djava.library.path=../build/lib -jar $out_filename
}

function testOfflineFunAsrNano() {
  if [ ! -f ./sherpa-onnx-funasr-nano-int8-2025-12-30/embedding.int8.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-funasr-nano-int8-2025-12-30.tar.bz2
    tar xvf sherpa-onnx-funasr-nano-int8-2025-12-30.tar.bz2
    rm sherpa-onnx-funasr-nano-int8-2025-12-30.tar.bz2
  fi

  out_filename=test_offline_funasr_nano.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_offline_funasr_nano.kt \
    FeatureConfig.kt \
    QnnConfig.kt \
    HomophoneReplacerConfig.kt \
    OfflineRecognizer.kt \
    KaldiModelConfig.kt \
    OfflineStream.kt \
    WaveReader.kt \
    faked-asset-manager.kt

  ls -lh $out_filename
  java -Djava.library.path=../build/lib -jar $out_filename
}

function testOfflineQwen3Asr() {
  if [ ! -f ./sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/encoder.int8.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2
    tar xvf sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2
    rm sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2
  fi

  out_filename=test_offline_qwen3_asr.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_offline_qwen3_asr.kt \
    FeatureConfig.kt \
    QnnConfig.kt \
    HomophoneReplacerConfig.kt \
    OfflineRecognizer.kt \
    KaldiModelConfig.kt \
    OfflineStream.kt \
    WaveReader.kt \
    faked-asset-manager.kt

  ls -lh $out_filename
  java -Djava.library.path=../build/lib -jar $out_filename
}

function testOfflineCohereTranscribe() {
  if [ ! -f ./sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-encoder.int8.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
    tar xvf sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
    rm sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
  fi

  out_filename=test_offline_cohere_transcribe.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_offline_cohere_transcribe.kt \
    FeatureConfig.kt \
    QnnConfig.kt \
    HomophoneReplacerConfig.kt \
    OfflineRecognizer.kt \
    KaldiModelConfig.kt \
    OfflineStream.kt \
    WaveReader.kt \
    faked-asset-manager.kt

  ls -lh $out_filename
  java -Djava.library.path=../build/lib -jar $out_filename
}

function testOfflineW2vBertCtc() {
  if [ ! -f ./sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20/tokens.txt ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20.tar.bz2
    tar xvf sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20.tar.bz2
    rm sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20.tar.bz2
  fi

  out_filename=test_offline_w2v_bert_ctc.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_offline_w2v_bert_ctc.kt \
    FeatureConfig.kt \
    QnnConfig.kt \
    HomophoneReplacerConfig.kt \
    OfflineRecognizer.kt \
    KaldiModelConfig.kt \
    OfflineStream.kt \
    WaveReader.kt \
    faked-asset-manager.kt

  ls -lh $out_filename
  java -Djava.library.path=../build/lib -jar $out_filename
}

function testOfflineWenetCtc() {
  if [ ! -f sherpa-onnx-wenetspeech-yue-u2pp-conformer-ctc-zh-en-cantonese-int8-2025-09-10/model.int8.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-wenetspeech-yue-u2pp-conformer-ctc-zh-en-cantonese-int8-2025-09-10.tar.bz2
    tar xvf sherpa-onnx-wenetspeech-yue-u2pp-conformer-ctc-zh-en-cantonese-int8-2025-09-10.tar.bz2
    rm sherpa-onnx-wenetspeech-yue-u2pp-conformer-ctc-zh-en-cantonese-int8-2025-09-10.tar.bz2
  fi

  out_filename=test_offline_wenet_ctc.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_offline_wenet_ctc.kt \
    FeatureConfig.kt \
    QnnConfig.kt \
    HomophoneReplacerConfig.kt \
    OfflineRecognizer.kt \
    KaldiModelConfig.kt \
    OfflineStream.kt \
    WaveReader.kt \
    faked-asset-manager.kt

  ls -lh $out_filename
  java -Djava.library.path=../build/lib -jar $out_filename
}

function testOfflineZipformerCtcHlg() {
  if [ ! -f sherpa-onnx-zipformer-ctc-en-2023-10-02/model.int8.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipformer-ctc-en-2023-10-02.tar.bz2
    tar xvf sherpa-onnx-zipformer-ctc-en-2023-10-02.tar.bz2
    rm sherpa-onnx-zipformer-ctc-en-2023-10-02.tar.bz2
  fi

  out_filename=test_offline_zipformer_ctc_hlg.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_offline_zipformer_ctc_hlg.kt \
    FeatureConfig.kt \
    QnnConfig.kt \
    HomophoneReplacerConfig.kt \
    OfflineRecognizer.kt \
    KaldiModelConfig.kt \
    OfflineStream.kt \
    WaveReader.kt \
    faked-asset-manager.kt

  ls -lh $out_filename
  java -Djava.library.path=../build/lib -jar $out_filename
}

function testOfflineSpeechDenoiserVoxLock() {
  if [ ! -d ./sherpa-onnx-voxlock-int8 ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/sherpa-onnx-voxlock-int8.tar.bz2
    tar xvf sherpa-onnx-voxlock-int8.tar.bz2
    rm sherpa-onnx-voxlock-int8.tar.bz2
  fi

  out_filename=test_offline_speech_denoiser_voxlock.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_offline_speech_denoiser_voxlock.kt \
    OfflineSpeechDenoiser.kt \
    DenoisedAudio.kt \
    WaveReader.kt \
    faked-asset-manager.kt \
    faked-log.kt

  ls -lh $out_filename

  java -Djava.library.path=../build/lib -jar $out_filename

  mkdir -p test_offline_speech_denoiser_voxlock
  mv voxlock-enhanced-16k.wav test_offline_speech_denoiser_voxlock/
  cp sherpa-onnx-voxlock-int8/test_wavs/en-combined.wav test_offline_speech_denoiser_voxlock/
}

function testOfflineSpeechDenoiserVoxLockWithVoiceSample() {
  if [ ! -d ./sherpa-onnx-voxlock-int8 ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/sherpa-onnx-voxlock-int8.tar.bz2
    tar xvf sherpa-onnx-voxlock-int8.tar.bz2
    rm sherpa-onnx-voxlock-int8.tar.bz2
  fi

  out_filename=test_offline_speech_denoiser_voxlock_with_voice_sample.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_offline_speech_denoiser_voxlock_with_voice_sample.kt \
    OfflineSpeechDenoiser.kt \
    DenoisedAudio.kt \
    WaveReader.kt \
    faked-asset-manager.kt \
    faked-log.kt

  ls -lh $out_filename

  java -Djava.library.path=../build/lib -jar $out_filename

  mkdir -p test_offline_speech_denoiser_voxlock_with_voice_sample
  mv voxlock-enhanced-with-voice-sample-16k.wav test_offline_speech_denoiser_voxlock_with_voice_sample/
  cp sherpa-onnx-voxlock-int8/test_wavs/en-combined.wav sherpa-onnx-voxlock-int8/test_wavs/en-voice-sample-f.wav test_offline_speech_denoiser_voxlock_with_voice_sample/
}

function testOnlineSpeechDenoiserVoxLock() {
  if [ ! -d ./sherpa-onnx-voxlock-int8 ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/sherpa-onnx-voxlock-int8.tar.bz2
    tar xvf sherpa-onnx-voxlock-int8.tar.bz2
    rm sherpa-onnx-voxlock-int8.tar.bz2
  fi

  out_filename=test_online_speech_denoiser_voxlock.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_online_speech_denoiser_voxlock.kt \
    OnlineSpeechDenoiser.kt \
    OfflineSpeechDenoiser.kt \
    DenoisedAudio.kt \
    WaveReader.kt \
    faked-asset-manager.kt \
    faked-log.kt

  ls -lh $out_filename

  java -Djava.library.path=../build/lib -jar $out_filename

  mkdir -p test_online_speech_denoiser_voxlock
  mv voxlock-enhanced-online-16k.wav test_online_speech_denoiser_voxlock/
  cp sherpa-onnx-voxlock-int8/test_wavs/en-combined.wav test_online_speech_denoiser_voxlock/
}

function testOnlineSpeechDenoiserVoxLockWithVoiceSample() {
  if [ ! -d ./sherpa-onnx-voxlock-int8 ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/sherpa-onnx-voxlock-int8.tar.bz2
    tar xvf sherpa-onnx-voxlock-int8.tar.bz2
    rm sherpa-onnx-voxlock-int8.tar.bz2
  fi

  out_filename=test_online_speech_denoiser_voxlock_with_voice_sample.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_online_speech_denoiser_voxlock_with_voice_sample.kt \
    OnlineSpeechDenoiser.kt \
    OfflineSpeechDenoiser.kt \
    DenoisedAudio.kt \
    WaveReader.kt \
    faked-asset-manager.kt \
    faked-log.kt

  ls -lh $out_filename

  java -Djava.library.path=../build/lib -jar $out_filename

  mkdir -p test_online_speech_denoiser_voxlock_with_voice_sample
  mv voxlock-enhanced-online-with-voice-sample-16k.wav test_online_speech_denoiser_voxlock_with_voice_sample/
  cp sherpa-onnx-voxlock-int8/test_wavs/en-combined.wav sherpa-onnx-voxlock-int8/test_wavs/en-voice-sample-f.wav test_online_speech_denoiser_voxlock_with_voice_sample/
}

function testForcedAlignmentEnglish() {
  if [ ! -d ./english-mfa-v3.1.0 ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/english-mfa-v3.1.0.tar.bz2
    tar xvf english-mfa-v3.1.0.tar.bz2
    rm english-mfa-v3.1.0.tar.bz2
  fi

  out_filename=test_forced_alignment_english.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    ForcedAlignmentEnglish.kt \
    AlignmentInterval.kt \
    AlignmentTier.kt \
    ForcedAligner.kt \
    ForcedAlignerConfig.kt \
    ForcedAlignmentOptions.kt \
    ForcedAlignmentResult.kt \
    OfflineStream.kt \
    WaveReader.kt \
    faked-asset-manager.kt \
    faked-log.kt

  ls -lh $out_filename

  java -Djava.library.path=../build/lib -Dstdout.encoding=UTF-8 \
    -Dstderr.encoding=UTF-8 -jar $out_filename

  mkdir -p test_forced_alignment_english
  mv en.TextGrid test_forced_alignment_english/
  cp english-mfa-v3.1.0/en.wav test_forced_alignment_english/
}

function testForcedAlignmentChinese() {
  if [ ! -d ./zh-aishell3-pinyin ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/zh-aishell3-pinyin.tar.bz2
    tar xvf zh-aishell3-pinyin.tar.bz2
    rm zh-aishell3-pinyin.tar.bz2
  fi

  out_filename=test_forced_alignment_chinese.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    ForcedAlignmentChinese.kt \
    AlignmentInterval.kt \
    AlignmentTier.kt \
    ForcedAligner.kt \
    ForcedAlignerConfig.kt \
    ForcedAlignmentOptions.kt \
    ForcedAlignmentResult.kt \
    OfflineStream.kt \
    WaveReader.kt \
    faked-asset-manager.kt \
    faked-log.kt

  ls -lh $out_filename

  java -Djava.library.path=../build/lib -Dstdout.encoding=UTF-8 \
    -Dstderr.encoding=UTF-8 -jar $out_filename

  mkdir -p test_forced_alignment_chinese
  mv zh.TextGrid test_forced_alignment_chinese/
  cp zh-aishell3-pinyin/zh.wav test_forced_alignment_chinese/
}

testVersion
testOfflineMachineTranslation
testVoskAsr
testForcedAlignmentEnglish
testForcedAlignmentChinese
testOfflineSpeechDenoiserVoxLock
testOfflineSpeechDenoiserVoxLockWithVoiceSample
testOnlineSpeechDenoiserVoxLock
testOnlineSpeechDenoiserVoxLockWithVoiceSample
testPocketTts
testZipVoiceTtsLexicon
testSupertonicTts
testTtsLexicon
testTtsPiperViLexicon
testTtsPhonemize
testOfflineSpeakerDiarization
testOfflineCohereTranscribe
testOfflineW2vBertCtc
testOfflineQwen3Asr
testOfflineMoonshineAsrV2
function downloadVadModels() {
  if [ ! -f ./silero_vad.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
  fi

  if [ ! -f ./ten-vad.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx
  fi

  if [ ! -f ./fire_red_vad.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx
  fi

  for wav in Obama.wav lei-jun-test.wav; do
    if [ ! -f ./$wav ]; then
      curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$wav
    fi
  done
}

function testVadFireRed() {
  downloadVadModels

  out_filename=test_vad_fire_red.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_vad_fire_red.kt \
    Vad.kt \
    WaveReader.kt \
    faked-asset-manager.kt

  ls -lh $out_filename
  java -Djava.library.path=../build/lib -jar $out_filename
}

function testVadAsr() {
  downloadVadModels

  if [ ! -f ./sherpa-onnx-whisper-tiny.en/tiny.en-encoder.int8.onnx ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2
    tar xvf sherpa-onnx-whisper-tiny.en.tar.bz2
    rm sherpa-onnx-whisper-tiny.en.tar.bz2
  fi

  if [ ! -f ./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/tokens.txt ]; then
    curl -fSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
    tar xvf sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
    rm sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
  fi

  out_filename=test_vad_asr.jar
  kotlinc-jvm -include-runtime -d $out_filename \
    test_vad_asr.kt \
    Vad.kt \
    OfflineRecognizer.kt \
    OfflineStream.kt \
    FeatureConfig.kt \
    QnnConfig.kt \
    HomophoneReplacerConfig.kt \
    KaldiModelConfig.kt \
    WaveReader.kt \
    faked-asset-manager.kt \
    faked-log.kt

  ls -lh $out_filename

  for vad_type in 0 1 2; do
    java -Djava.library.path=../build/lib -jar $out_filename $vad_type whisper ./Obama.wav
    java -Djava.library.path=../build/lib -jar $out_filename $vad_type sensevoice ./lei-jun-test.wav
  done
}

testOfflineFireRedAsrCtc
testOfflineFunAsrNano
testOfflineMedAsrCtc
testOfflineOmnilingualAsrCtc
testOfflineWenetCtc
testOfflineZipformerCtcHlg
testOfflineNeMoCanary
testOfflineSenseVoiceWithHr
testOfflineSpeechDenoiser
testOnlineSpeechDenoiser
testSpeakerEmbeddingExtractor
testOnlineAsr
testAudioTagging
testSpokenLanguageIdentification
testOfflineAsr
testOfflinePunctuation
testOfflineDiacritization
testOnlinePunctuation
testInverseTextNormalizationOfflineAsr
testInverseTextNormalizationOnlineAsr
testVadFireRed
testVadAsr
