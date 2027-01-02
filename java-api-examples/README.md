# Java API examples

Each Java source is an independent example with its own `main` method, except `VadMicStream`, which is a helper. Maven, Gradle, and Gradle Kotlin DSL compile the shared sources in `src/main/java` and resolve the released sherpa-onnx JVM/native packages through their dependency systems. Users do not need to build sherpa-onnx from source or set a native library path.

Developers who want to build the native library from source and run examples directly with `javac` and `java` can follow [for-developers.md](for-developers.md).

## Quick index

| Group | Examples |
|---|---|
| Offline ASR and text normalization | [InverseTextNormalizationNonStreamingParaformer](#inversetextnormalizationnonstreamingparaformer)<br>[NonStreamingDecodeFileCohereTranscribe](#nonstreamingdecodefilecoheretranscribe)<br>[NonStreamingDecodeFileDolphinCtc](#nonstreamingdecodefiledolphinctc)<br>[NonStreamingDecodeFileFireRedAsr](#nonstreamingdecodefilefireredasr)<br>[NonStreamingDecodeFileFireRedAsrCtc](#nonstreamingdecodefilefireredasrctc)<br>[NonStreamingDecodeFileFunAsrNano](#nonstreamingdecodefilefunasrnano)<br>[NonStreamingDecodeFileMedAsrCtc](#nonstreamingdecodefilemedasrctc)<br>[NonStreamingDecodeFileMoonshine](#nonstreamingdecodefilemoonshine)<br>[NonStreamingDecodeFileMoonshineV2](#nonstreamingdecodefilemoonshinev2)<br>[NonStreamingDecodeFileNemo](#nonstreamingdecodefilenemo)<br>[NonStreamingDecodeFileNemoCanary](#nonstreamingdecodefilenemocanary)<br>[NonStreamingDecodeFileOmnilingualAsrCtc](#nonstreamingdecodefileomnilingualasrctc)<br>[NonStreamingDecodeFileParaformer](#nonstreamingdecodefileparaformer)<br>[NonStreamingDecodeFileQwen3Asr](#nonstreamingdecodefileqwen3asr)<br>[NonStreamingDecodeFileSenseVoice](#nonstreamingdecodefilesensevoice)<br>[NonStreamingDecodeFileSenseVoiceWithHr](#nonstreamingdecodefilesensevoicewithhr)<br>[NonStreamingDecodeFileTeleSpeechCtc](#nonstreamingdecodefiletelespeechctc)<br>[NonStreamingDecodeFileTransducer](#nonstreamingdecodefiletransducer)<br>[NonStreamingDecodeFileTransducerHotwords](#nonstreamingdecodefiletransducerhotwords)<br>[NonStreamingDecodeFileVosk](#nonstreamingdecodefilevosk)<br>[NonStreamingDecodeFileW2vBertCtc](#nonstreamingdecodefilew2vbertctc)<br>[NonStreamingDecodeFileWenetCtc](#nonstreamingdecodefilewenetctc)<br>[NonStreamingDecodeFileWhisper](#nonstreamingdecodefilewhisper)<br>[NonStreamingDecodeFileWhisperMultiple](#nonstreamingdecodefilewhispermultiple)<br>[NonStreamingDecodeFileZipformerCtc](#nonstreamingdecodefilezipformerctc)<br>[NonStreamingZipformerCtcHlg](#nonstreamingzipformerctchlg) |
| Streaming ASR | [InverseTextNormalizationStreamingTransducer](#inversetextnormalizationstreamingtransducer)<br>[StreamingAsrFromMicTransducer](#streamingasrfrommictransducer)<br>[StreamingDecodeFileCtc](#streamingdecodefilectc)<br>[StreamingDecodeFileCtcHLG](#streamingdecodefilectchlg)<br>[StreamingDecodeFileParaformer](#streamingdecodefileparaformer)<br>[StreamingDecodeFileToneCtc](#streamingdecodefiletonectc)<br>[StreamingDecodeFileTransducer](#streamingdecodefiletransducer)<br>[StreamingDecodeFileVosk](#streamingdecodefilevosk) |
| Voice activity detection | [VadAsr](#vadasr)<br>[VadFromMic](#vadfrommic)<br>[VadFromMicWithNonStreamingMoonshine](#vadfrommicwithnonstreamingmoonshine)<br>[VadFromMicWithNonStreamingParaformer](#vadfrommicwithnonstreamingparaformer)<br>[VadFromMicWithNonStreamingSenseVoice](#vadfrommicwithnonstreamingsensevoice)<br>[VadFromMicWithNonStreamingWhisper](#vadfrommicwithnonstreamingwhisper)<br>[VadRemoveSilence](#vadremovesilence) |
| Text to speech | [NonStreamingTtsCoquiDe](#nonstreamingttscoquide)<br>[NonStreamingTtsKittenEnLexicon](#nonstreamingttskittenenlexicon)<br>[NonStreamingTtsKittenEnPhonemize](#nonstreamingttskittenenphonemize)<br>[NonStreamingTtsKokoroEnLexicon](#nonstreamingttskokoroenlexicon)<br>[NonStreamingTtsKokoroEnPhonemize](#nonstreamingttskokoroenphonemize)<br>[NonStreamingTtsKokoroZhEnLexicon](#nonstreamingttskokorozhenlexicon)<br>[NonStreamingTtsMatchaEnLexicon](#nonstreamingttsmatchaenlexicon)<br>[NonStreamingTtsMatchaEnPhonemize](#nonstreamingttsmatchaenphonemize)<br>[NonStreamingTtsMatchaZhLexicon](#nonstreamingttsmatchazhlexicon)<br>[NonStreamingTtsPiperEnLexicon](#nonstreamingttspiperenlexicon)<br>[NonStreamingTtsPiperEnPhonemize](#nonstreamingttspiperenphonemize)<br>[NonStreamingTtsPiperEnWithCallbackLexicon](#nonstreamingttspiperenwithcallbacklexicon)<br>[NonStreamingTtsPiperEnWithCallbackPhonemize](#nonstreamingttspiperenwithcallbackphonemize)<br>[NonStreamingTtsPiperViLexicon](#nonstreamingttspipervilexicon)<br>[NonStreamingTtsVitsDePhonemize](#nonstreamingttsvitsdephonemize)<br>[NonStreamingTtsVitsZhLexicon](#nonstreamingttsvitszhlexicon)<br>[PocketTts](#pockettts)<br>[SupertonicTts](#supertonictts)<br>[ZipVoiceTtsLexicon](#zipvoicettslexicon) |
| Speech enhancement | [NonStreamingSpeechEnhancementDpdfNet](#nonstreamingspeechenhancementdpdfnet)<br>[NonStreamingSpeechEnhancementGtcrn](#nonstreamingspeechenhancementgtcrn)<br>[NonStreamingSpeechEnhancementVoxLock](#nonstreamingspeechenhancementvoxlock)<br>[NonStreamingSpeechEnhancementVoxLockWithVoiceSample](#nonstreamingspeechenhancementvoxlockwithvoicesample)<br>[StreamingSpeechEnhancementDpdfNet](#streamingspeechenhancementdpdfnet)<br>[StreamingSpeechEnhancementGtcrn](#streamingspeechenhancementgtcrn)<br>[StreamingSpeechEnhancementVoxLock](#streamingspeechenhancementvoxlock)<br>[StreamingSpeechEnhancementVoxLockWithVoiceSample](#streamingspeechenhancementvoxlockwithvoicesample) |
| Forced alignment | [ForcedAlignmentChinese](#forcedalignmentchinese)<br>[ForcedAlignmentEnglish](#forcedalignmentenglish) |
| Punctuation, diacritics, and translation | [OfflineAddDiacritics](#offlineadddiacritics)<br>[OfflineAddPunctuation](#offlineaddpunctuation)<br>[OfflineMachineTranslationExample](#offlinemachinetranslationexample)<br>[OnlineAddPunctuation](#onlineaddpunctuation) |
| Audio tagging | [AudioTaggingCEDFromFile](#audiotaggingcedfromfile)<br>[AudioTaggingZipformerFromFile](#audiotaggingzipformerfromfile) |
| Keyword spotting | [KeywordSpotterFromFile](#keywordspotterfromfile) |
| Speaker tasks | [OfflineSpeakerDiarizationDemo](#offlinespeakerdiarizationdemo)<br>[SpeakerIdentification](#speakeridentification) |
| Language identification | [SpokenLanguageIdentificationWhisper](#spokenlanguageidentificationwhisper) |
| WebSocket | [NonStreamingWebsocketClient](#nonstreamingwebsocketclient) |
| API and shared helper | [VadMicStream](#vadmicstream)<br>[VersionTest](#versiontest) |

## Three build approaches

Run these commands from the sherpa-onnx repository root:

### 1. Maven

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn package
mvn compile exec:java -Dexample.mainClass=VersionTest
```

### 2. Gradle

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew build
./gradlew run -PexampleMainClass=VersionTest
```

### 3. Gradle Kotlin DSL

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew build
./gradlew run -PexampleMainClass=VersionTest
```

Every example section below gives copy/paste commands to download and extract its data, then run that class with all three approaches. Each build tool sets the example working directory to `java-api-examples`, so relative model and input paths resolve there even though the command is launched from a Maven or Gradle project directory. Download commands start from the repository root. Maven detects Linux x64/ARM64, macOS x64/ARM64, and Windows x64/ARM64/x86. Gradle and Gradle Kotlin DSL detect the host platform. Cross-target overrides are `-Dsherpa.native.classifier=linux-aarch64` for Maven and `-PnativeClassifier=linux-aarch64` for Gradle. Supported values: `linux-x64`, `linux-aarch64`, `osx-x64`, `osx-aarch64`, `win-x64`, `win-arm64`, `win-x86`. Piper phonemization is unavailable on Windows x86 because no `win-x86` Piper native JAR is published; other examples and the sherpa-onnx native API support Windows x86.

## Examples

### AudioTaggingCEDFromFile

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-ced-mini-audio-tagging-2024-04-19.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/audio-tagging-models/sherpa-onnx-ced-mini-audio-tagging-2024-04-19.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-ced-mini-audio-tagging-2024-04-19.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=AudioTaggingCEDFromFile
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=AudioTaggingCEDFromFile
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=AudioTaggingCEDFromFile
```

### AudioTaggingZipformerFromFile

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-zipformer-small-audio-tagging-2024-04-15.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/audio-tagging-models/sherpa-onnx-zipformer-small-audio-tagging-2024-04-15.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-zipformer-small-audio-tagging-2024-04-15.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=AudioTaggingZipformerFromFile
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=AudioTaggingZipformerFromFile
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=AudioTaggingZipformerFromFile
```

### ForcedAlignmentChinese

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/zh-aishell3-pinyin.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/zh-aishell3-pinyin.tar.bz2
tar -xjf java-api-examples/zh-aishell3-pinyin.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=ForcedAlignmentChinese
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=ForcedAlignmentChinese
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=ForcedAlignmentChinese
```

### ForcedAlignmentEnglish

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/english-mfa-v3.1.0.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/english-mfa-v3.1.0.tar.bz2
tar -xjf java-api-examples/english-mfa-v3.1.0.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=ForcedAlignmentEnglish
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=ForcedAlignmentEnglish
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=ForcedAlignmentEnglish
```

### InverseTextNormalizationNonStreamingParaformer

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2 -C java-api-examples

cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/itn-zh-number.wav https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/itn-zh-number.wav

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/itn_zh_number.fst https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/itn_zh_number.fst
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=InverseTextNormalizationNonStreamingParaformer
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=InverseTextNormalizationNonStreamingParaformer
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=InverseTextNormalizationNonStreamingParaformer
```

### InverseTextNormalizationStreamingTransducer

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2 -C java-api-examples

cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/itn-zh-number.wav https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/itn-zh-number.wav

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/itn_zh_number.fst https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/itn_zh_number.fst
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=InverseTextNormalizationStreamingTransducer
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=InverseTextNormalizationStreamingTransducer
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=InverseTextNormalizationStreamingTransducer
```

### KeywordSpotterFromFile

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=KeywordSpotterFromFile
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=KeywordSpotterFromFile
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=KeywordSpotterFromFile
```

### NonStreamingDecodeFileCohereTranscribe

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileCohereTranscribe
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileCohereTranscribe
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileCohereTranscribe
```

### NonStreamingDecodeFileDolphinCtc

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-dolphin-base-ctc-multi-lang-int8-2025-04-02.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-dolphin-base-ctc-multi-lang-int8-2025-04-02.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-dolphin-base-ctc-multi-lang-int8-2025-04-02.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileDolphinCtc
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileDolphinCtc
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileDolphinCtc
```

### NonStreamingDecodeFileFireRedAsr

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-fire-red-asr-large-zh_en-2025-02-16.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-fire-red-asr-large-zh_en-2025-02-16.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-fire-red-asr-large-zh_en-2025-02-16.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileFireRedAsr
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileFireRedAsr
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileFireRedAsr
```

### NonStreamingDecodeFileFireRedAsrCtc

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileFireRedAsrCtc
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileFireRedAsrCtc
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileFireRedAsrCtc
```

### NonStreamingDecodeFileFunAsrNano

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-funasr-nano-int8-2025-12-30.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-funasr-nano-int8-2025-12-30.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-funasr-nano-int8-2025-12-30.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileFunAsrNano
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileFunAsrNano
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileFunAsrNano
```

### NonStreamingDecodeFileMedAsrCtc

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-medasr-ctc-en-int8-2025-12-25.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-medasr-ctc-en-int8-2025-12-25.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-medasr-ctc-en-int8-2025-12-25.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileMedAsrCtc
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileMedAsrCtc
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileMedAsrCtc
```

### NonStreamingDecodeFileMoonshine

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-moonshine-tiny-en-int8.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-moonshine-tiny-en-int8.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-moonshine-tiny-en-int8.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileMoonshine
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileMoonshine
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileMoonshine
```

### NonStreamingDecodeFileMoonshineV2

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileMoonshineV2
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileMoonshineV2
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileMoonshineV2
```

### NonStreamingDecodeFileNemo

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-nemo-ctc-en-citrinet-512.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-ctc-en-citrinet-512.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-nemo-ctc-en-citrinet-512.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileNemo
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileNemo
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileNemo
```

### NonStreamingDecodeFileNemoCanary

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-nemo-canary-180m-flash-en-es-de-fr-int8.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-canary-180m-flash-en-es-de-fr-int8.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-nemo-canary-180m-flash-en-es-de-fr-int8.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileNemoCanary
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileNemoCanary
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileNemoCanary
```

### NonStreamingDecodeFileOmnilingualAsrCtc

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileOmnilingualAsrCtc
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileOmnilingualAsrCtc
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileOmnilingualAsrCtc
```

### NonStreamingDecodeFileParaformer

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileParaformer
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileParaformer
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileParaformer
```

### NonStreamingDecodeFileQwen3Asr

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileQwen3Asr
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileQwen3Asr
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileQwen3Asr
```

### NonStreamingDecodeFileSenseVoice

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileSenseVoice
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileSenseVoice
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileSenseVoice
```

### NonStreamingDecodeFileSenseVoiceWithHr

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2 -C java-api-examples

cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/dict.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/hr-files/dict.tar.bz2
tar -xjf java-api-examples/dict.tar.bz2 -C java-api-examples

cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/replace.fst https://github.com/k2-fsa/sherpa-onnx/releases/download/hr-files/replace.fst

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/test-hr.wav https://github.com/k2-fsa/sherpa-onnx/releases/download/hr-files/test-hr.wav

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/lexicon.txt https://github.com/k2-fsa/sherpa-onnx/releases/download/hr-files/lexicon.txt
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileSenseVoiceWithHr
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileSenseVoiceWithHr
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileSenseVoiceWithHr
```

### NonStreamingDecodeFileTeleSpeechCtc

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-telespeech-ctc-int8-zh-2024-06-04.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-telespeech-ctc-int8-zh-2024-06-04.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-telespeech-ctc-int8-zh-2024-06-04.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileTeleSpeechCtc
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileTeleSpeechCtc
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileTeleSpeechCtc
```

### NonStreamingDecodeFileTransducer

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-zipformer-gigaspeech-2023-12-12.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipformer-gigaspeech-2023-12-12.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-zipformer-gigaspeech-2023-12-12.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileTransducer
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileTransducer
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileTransducer
```

### NonStreamingDecodeFileTransducerHotwords

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-conformer-zh-stateless2-2023-05-23.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-conformer-zh-stateless2-2023-05-23.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-conformer-zh-stateless2-2023-05-23.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileTransducerHotwords
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileTransducerHotwords
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileTransducerHotwords
```

### NonStreamingDecodeFileVosk

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/vosk-model-small-en-us-0.15-onnx-int8.zip https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
unzip -o java-api-examples/vosk-model-small-en-us-0.15-onnx-int8.zip -d java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileVosk
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileVosk
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileVosk
```

### NonStreamingDecodeFileW2vBertCtc

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileW2vBertCtc
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileW2vBertCtc
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileW2vBertCtc
```

### NonStreamingDecodeFileWenetCtc

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-wenetspeech-yue-u2pp-conformer-ctc-zh-en-cantonese-int8-2025-09-10.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-wenetspeech-yue-u2pp-conformer-ctc-zh-en-cantonese-int8-2025-09-10.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-wenetspeech-yue-u2pp-conformer-ctc-zh-en-cantonese-int8-2025-09-10.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileWenetCtc
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileWenetCtc
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileWenetCtc
```

### NonStreamingDecodeFileWhisper

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-whisper-tiny.en.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-whisper-tiny.en.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileWhisper
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileWhisper
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileWhisper
```

### NonStreamingDecodeFileWhisperMultiple

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-whisper-tiny.en.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-whisper-tiny.en.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileWhisperMultiple
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileWhisperMultiple
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileWhisperMultiple
```

### NonStreamingDecodeFileZipformerCtc

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileZipformerCtc
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileZipformerCtc
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingDecodeFileZipformerCtc
```

### NonStreamingSpeechEnhancementDpdfNet

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/dpdfnet_baseline.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/dpdfnet_baseline.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/inp_16k.wav https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/inp_16k.wav
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingSpeechEnhancementDpdfNet
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingSpeechEnhancementDpdfNet
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingSpeechEnhancementDpdfNet
```

### NonStreamingSpeechEnhancementGtcrn

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/gtcrn_simple.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/inp_16k.wav https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/inp_16k.wav
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingSpeechEnhancementGtcrn
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingSpeechEnhancementGtcrn
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingSpeechEnhancementGtcrn
```

### NonStreamingSpeechEnhancementVoxLock

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-voxlock-int8.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/sherpa-onnx-voxlock-int8.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-voxlock-int8.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingSpeechEnhancementVoxLock
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingSpeechEnhancementVoxLock
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingSpeechEnhancementVoxLock
```

### NonStreamingSpeechEnhancementVoxLockWithVoiceSample

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-voxlock-int8.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/sherpa-onnx-voxlock-int8.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-voxlock-int8.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingSpeechEnhancementVoxLockWithVoiceSample
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingSpeechEnhancementVoxLockWithVoiceSample
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingSpeechEnhancementVoxLockWithVoiceSample
```

### NonStreamingTtsCoquiDe

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/vits-coqui-de-css10.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-coqui-de-css10.tar.bz2
tar -xjf java-api-examples/vits-coqui-de-css10.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingTtsCoquiDe
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingTtsCoquiDe
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingTtsCoquiDe
```

### NonStreamingTtsKittenEnLexicon

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/kitten-nano-en-v0_1-fp16.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kitten-nano-en-v0_1-fp16.tar.bz2
tar -xjf java-api-examples/kitten-nano-en-v0_1-fp16.tar.bz2 -C java-api-examples

cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/lexicon-en-us.txt https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-en-us.txt
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingTtsKittenEnLexicon
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingTtsKittenEnLexicon
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingTtsKittenEnLexicon
```

### NonStreamingTtsKittenEnPhonemize

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/kitten-nano-en-v0_1-fp16.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kitten-nano-en-v0_1-fp16.tar.bz2
tar -xjf java-api-examples/kitten-nano-en-v0_1-fp16.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingTtsKittenEnPhonemize
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingTtsKittenEnPhonemize
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingTtsKittenEnPhonemize
```

### NonStreamingTtsKokoroEnLexicon

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/kokoro-en-v0_19.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-en-v0_19.tar.bz2
tar -xjf java-api-examples/kokoro-en-v0_19.tar.bz2 -C java-api-examples

cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/lexicon-en-us.txt https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-en-us.txt
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingTtsKokoroEnLexicon
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingTtsKokoroEnLexicon
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingTtsKokoroEnLexicon
```

### NonStreamingTtsKokoroEnPhonemize

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/kokoro-en-v0_19.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-en-v0_19.tar.bz2
tar -xjf java-api-examples/kokoro-en-v0_19.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingTtsKokoroEnPhonemize
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingTtsKokoroEnPhonemize
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingTtsKokoroEnPhonemize
```

### NonStreamingTtsKokoroZhEnLexicon

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/kokoro-multi-lang-v1_0.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_0.tar.bz2
tar -xjf java-api-examples/kokoro-multi-lang-v1_0.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingTtsKokoroZhEnLexicon
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingTtsKokoroZhEnLexicon
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingTtsKokoroZhEnLexicon
```

### NonStreamingTtsMatchaEnLexicon

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/matcha-icefall-en_US-ljspeech.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/matcha-icefall-en_US-ljspeech.tar.bz2
tar -xjf java-api-examples/matcha-icefall-en_US-ljspeech.tar.bz2 -C java-api-examples

cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/vocos-22khz-univ.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/vocoder-models/vocos-22khz-univ.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/lexicon-en-us.txt https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-en-us.txt
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingTtsMatchaEnLexicon
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingTtsMatchaEnLexicon
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingTtsMatchaEnLexicon
```

### NonStreamingTtsMatchaEnPhonemize

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/matcha-icefall-en_US-ljspeech.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/matcha-icefall-en_US-ljspeech.tar.bz2
tar -xjf java-api-examples/matcha-icefall-en_US-ljspeech.tar.bz2 -C java-api-examples

cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/vocos-22khz-univ.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/vocoder-models/vocos-22khz-univ.onnx
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingTtsMatchaEnPhonemize
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingTtsMatchaEnPhonemize
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingTtsMatchaEnPhonemize
```

### NonStreamingTtsMatchaZhLexicon

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/matcha-icefall-zh-baker.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/matcha-icefall-zh-baker.tar.bz2
tar -xjf java-api-examples/matcha-icefall-zh-baker.tar.bz2 -C java-api-examples

cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/vocos-22khz-univ.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/vocoder-models/vocos-22khz-univ.onnx
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingTtsMatchaZhLexicon
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingTtsMatchaZhLexicon
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingTtsMatchaZhLexicon
```

### NonStreamingTtsPiperEnLexicon

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/vits-piper-en_GB-cori-medium.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_GB-cori-medium.tar.bz2
tar -xjf java-api-examples/vits-piper-en_GB-cori-medium.tar.bz2 -C java-api-examples

cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/lexicon-en-us.txt https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-en-us.txt
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingTtsPiperEnLexicon
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingTtsPiperEnLexicon
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingTtsPiperEnLexicon
```

### NonStreamingTtsPiperEnPhonemize

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/vits-piper-en_GB-cori-medium.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_GB-cori-medium.tar.bz2
tar -xjf java-api-examples/vits-piper-en_GB-cori-medium.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingTtsPiperEnPhonemize
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingTtsPiperEnPhonemize
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingTtsPiperEnPhonemize
```

### NonStreamingTtsPiperEnWithCallbackLexicon

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/vits-piper-en_GB-cori-medium.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_GB-cori-medium.tar.bz2
tar -xjf java-api-examples/vits-piper-en_GB-cori-medium.tar.bz2 -C java-api-examples

cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/lexicon-en-us.txt https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-en-us.txt
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingTtsPiperEnWithCallbackLexicon
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingTtsPiperEnWithCallbackLexicon
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingTtsPiperEnWithCallbackLexicon
```

### NonStreamingTtsPiperEnWithCallbackPhonemize

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/vits-piper-en_GB-cori-medium.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_GB-cori-medium.tar.bz2
tar -xjf java-api-examples/vits-piper-en_GB-cori-medium.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingTtsPiperEnWithCallbackPhonemize
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingTtsPiperEnWithCallbackPhonemize
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingTtsPiperEnWithCallbackPhonemize
```

### NonStreamingTtsPiperViLexicon

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/vits-piper-vi_VN-vais1000-medium.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-vi_VN-vais1000-medium.tar.bz2
tar -xjf java-api-examples/vits-piper-vi_VN-vais1000-medium.tar.bz2 -C java-api-examples

cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/lexicon-vi.txt https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-vi.txt

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/vietnamese-tn.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vietnamese-tn.tar.bz2
tar -xjf java-api-examples/vietnamese-tn.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingTtsPiperViLexicon
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingTtsPiperViLexicon
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingTtsPiperViLexicon
```

### NonStreamingTtsVitsDePhonemize

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/vits-piper-de_DE-glados-low.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-de_DE-glados-low.tar.bz2
tar -xjf java-api-examples/vits-piper-de_DE-glados-low.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingTtsVitsDePhonemize
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingTtsVitsDePhonemize
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingTtsVitsDePhonemize
```

### NonStreamingTtsVitsZhLexicon

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/vits-zh-hf-fanchen-C.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-zh-hf-fanchen-C.tar.bz2
tar -xjf java-api-examples/vits-zh-hf-fanchen-C.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingTtsVitsZhLexicon
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingTtsVitsZhLexicon
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingTtsVitsZhLexicon
```

### NonStreamingWebsocketClient

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/zh.wav https://hf-mirror.com/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/test_wavs/zh.wav
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingWebsocketClient
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingWebsocketClient
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingWebsocketClient
```

### NonStreamingZipformerCtcHlg

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-zipformer-ctc-en-2023-10-02.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipformer-ctc-en-2023-10-02.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-zipformer-ctc-en-2023-10-02.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=NonStreamingZipformerCtcHlg
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=NonStreamingZipformerCtcHlg
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=NonStreamingZipformerCtcHlg
```

### OfflineAddDiacritics

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/eo_model_onnx.zip https://github.com/abjadai/catt/releases/download/v2/eo_model_onnx.zip
unzip -o java-api-examples/eo_model_onnx.zip -d java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=OfflineAddDiacritics
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=OfflineAddDiacritics
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=OfflineAddDiacritics
```

### OfflineAddPunctuation

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/punctuation-models/sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=OfflineAddPunctuation
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=OfflineAddPunctuation
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=OfflineAddPunctuation
```

### OfflineMachineTranslationExample

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=OfflineMachineTranslationExample
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=OfflineMachineTranslationExample
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=OfflineMachineTranslationExample
```

### OfflineSpeakerDiarizationDemo

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2 -C java-api-examples

cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/0-four-speakers-zh.wav https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/0-four-speakers-zh.wav
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=OfflineSpeakerDiarizationDemo
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=OfflineSpeakerDiarizationDemo
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=OfflineSpeakerDiarizationDemo
```

### OnlineAddPunctuation

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-online-punct-en-2024-08-06.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/punctuation-models/sherpa-onnx-online-punct-en-2024-08-06.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-online-punct-en-2024-08-06.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=OnlineAddPunctuation
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=OnlineAddPunctuation
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=OnlineAddPunctuation
```

### PocketTts

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-pocket-tts-int8-2026-01-26.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-pocket-tts-int8-2026-01-26.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-pocket-tts-int8-2026-01-26.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=PocketTts
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=PocketTts
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=PocketTts
```

### SpeakerIdentification

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/v1.0.0.tar.gz https://github.com/csukuangfj/sr-data/archive/refs/tags/v1.0.0.tar.gz
tar -xzf java-api-examples/v1.0.0.tar.gz -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=SpeakerIdentification
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=SpeakerIdentification
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=SpeakerIdentification
```

### SpokenLanguageIdentificationWhisper

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-whisper-tiny.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-whisper-tiny.tar.bz2 -C java-api-examples

cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/spoken-language-identification-test-wavs.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/spoken-language-identification-test-wavs.tar.bz2
tar -xjf java-api-examples/spoken-language-identification-test-wavs.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=SpokenLanguageIdentificationWhisper
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=SpokenLanguageIdentificationWhisper
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=SpokenLanguageIdentificationWhisper
```

### StreamingAsrFromMicTransducer

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2 -C java-api-examples

cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/itn_zh_number.fst https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/itn_zh_number.fst
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=StreamingAsrFromMicTransducer
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=StreamingAsrFromMicTransducer
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=StreamingAsrFromMicTransducer
```

### StreamingDecodeFileCtc

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-streaming-zipformer-ctc-small-2024-03-18.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-ctc-small-2024-03-18.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-streaming-zipformer-ctc-small-2024-03-18.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=StreamingDecodeFileCtc
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=StreamingDecodeFileCtc
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=StreamingDecodeFileCtc
```

### StreamingDecodeFileCtcHLG

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-streaming-zipformer-ctc-small-2024-03-18.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-ctc-small-2024-03-18.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-streaming-zipformer-ctc-small-2024-03-18.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=StreamingDecodeFileCtcHLG
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=StreamingDecodeFileCtcHLG
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=StreamingDecodeFileCtcHLG
```

### StreamingDecodeFileParaformer

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-streaming-paraformer-bilingual-zh-en.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-paraformer-bilingual-zh-en.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-streaming-paraformer-bilingual-zh-en.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=StreamingDecodeFileParaformer
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=StreamingDecodeFileParaformer
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=StreamingDecodeFileParaformer
```

### StreamingDecodeFileToneCtc

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-streaming-t-one-russian-2025-09-08.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-t-one-russian-2025-09-08.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-streaming-t-one-russian-2025-09-08.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=StreamingDecodeFileToneCtc
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=StreamingDecodeFileToneCtc
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=StreamingDecodeFileToneCtc
```

### StreamingDecodeFileTransducer

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=StreamingDecodeFileTransducer
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=StreamingDecodeFileTransducer
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=StreamingDecodeFileTransducer
```

### StreamingDecodeFileVosk

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/vosk-model-small-en-us-0.15-onnx-int8.zip https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
unzip -o java-api-examples/vosk-model-small-en-us-0.15-onnx-int8.zip -d java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=StreamingDecodeFileVosk
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=StreamingDecodeFileVosk
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=StreamingDecodeFileVosk
```

### StreamingSpeechEnhancementDpdfNet

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/dpdfnet_baseline.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/dpdfnet_baseline.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/inp_16k.wav https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/inp_16k.wav
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=StreamingSpeechEnhancementDpdfNet
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=StreamingSpeechEnhancementDpdfNet
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=StreamingSpeechEnhancementDpdfNet
```

### StreamingSpeechEnhancementGtcrn

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/gtcrn_simple.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/inp_16k.wav https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/inp_16k.wav
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=StreamingSpeechEnhancementGtcrn
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=StreamingSpeechEnhancementGtcrn
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=StreamingSpeechEnhancementGtcrn
```

### StreamingSpeechEnhancementVoxLock

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-voxlock-int8.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/sherpa-onnx-voxlock-int8.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-voxlock-int8.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=StreamingSpeechEnhancementVoxLock
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=StreamingSpeechEnhancementVoxLock
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=StreamingSpeechEnhancementVoxLock
```

### StreamingSpeechEnhancementVoxLockWithVoiceSample

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-voxlock-int8.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/sherpa-onnx-voxlock-int8.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-voxlock-int8.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=StreamingSpeechEnhancementVoxLockWithVoiceSample
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=StreamingSpeechEnhancementVoxLockWithVoiceSample
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=StreamingSpeechEnhancementVoxLockWithVoiceSample
```

### SupertonicTts

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=SupertonicTts
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=SupertonicTts
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=SupertonicTts
```

### VadAsr

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/silero_vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/ten-vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/fire_red_vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/Obama.wav https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/Obama.wav

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/lei-jun-test.wav https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/lei-jun-test.wav

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/sherpa-onnx-whisper-tiny.en.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-whisper-tiny.en.tar.bz2 -C java-api-examples

cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=VadAsr -Dexec.args="silero whisper"
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=VadAsr --args="silero whisper"
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=VadAsr --args="silero whisper"
```

### VadFromMic

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/silero_vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/ten-vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/fire_red_vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=VadFromMic -Dexec.args="silero"
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=VadFromMic --args="silero"
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=VadFromMic --args="silero"
```

### VadFromMicWithNonStreamingMoonshine

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/silero_vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/ten-vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/fire_red_vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/sherpa-onnx-moonshine-tiny-en-int8.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-moonshine-tiny-en-int8.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-moonshine-tiny-en-int8.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=VadFromMicWithNonStreamingMoonshine -Dexec.args="silero"
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=VadFromMicWithNonStreamingMoonshine --args="silero"
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=VadFromMicWithNonStreamingMoonshine --args="silero"
```

### VadFromMicWithNonStreamingParaformer

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/silero_vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/ten-vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/fire_red_vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2 -C java-api-examples

cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/itn_zh_number.fst https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/itn_zh_number.fst
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=VadFromMicWithNonStreamingParaformer -Dexec.args="silero"
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=VadFromMicWithNonStreamingParaformer --args="silero"
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=VadFromMicWithNonStreamingParaformer --args="silero"
```

### VadFromMicWithNonStreamingSenseVoice

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/silero_vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/ten-vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/fire_red_vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=VadFromMicWithNonStreamingSenseVoice -Dexec.args="silero"
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=VadFromMicWithNonStreamingSenseVoice --args="silero"
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=VadFromMicWithNonStreamingSenseVoice --args="silero"
```

### VadFromMicWithNonStreamingWhisper

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/silero_vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/ten-vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/fire_red_vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/sherpa-onnx-whisper-tiny.en.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-whisper-tiny.en.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=VadFromMicWithNonStreamingWhisper -Dexec.args="silero"
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=VadFromMicWithNonStreamingWhisper --args="silero"
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=VadFromMicWithNonStreamingWhisper --args="silero"
```

### VadMicStream

This is a helper class and has no standalone model files or `main` method. It is used by microphone VAD examples.

Build all examples with any of the three projects:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples && mvn package
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples && ./gradlew build
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples && ./gradlew build
```

### VadRemoveSilence

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/silero_vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/ten-vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/fire_red_vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/Obama.wav https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/Obama.wav

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/lei-jun-test.wav https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/lei-jun-test.wav

cd "$(git rev-parse --show-toplevel)"

wget -O java-api-examples/sherpa-onnx-whisper-tiny.en.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-whisper-tiny.en.tar.bz2 -C java-api-examples

cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2 -C java-api-examples
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=VadRemoveSilence -Dexec.args="silero"
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=VadRemoveSilence --args="silero"
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=VadRemoveSilence --args="silero"
```

### VersionTest

No external model or input files are required.

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=VersionTest
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=VersionTest
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=VersionTest
```

### ZipVoiceTtsLexicon

From the repository root, download and extract the required files:

```bash
cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/sherpa-onnx-zipvoice-distill-int8-zh-en-emilia.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-zipvoice-distill-int8-zh-en-emilia.tar.bz2
tar -xjf java-api-examples/sherpa-onnx-zipvoice-distill-int8-zh-en-emilia.tar.bz2 -C java-api-examples

cd "$(git rev-parse --show-toplevel)"
wget -O java-api-examples/vocos_24khz.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/vocoder-models/vocos_24khz.onnx
```

1. Maven:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/maven-examples
mvn compile exec:java -Dexample.mainClass=ZipVoiceTtsLexicon
```

2. Gradle:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-examples
./gradlew run -PexampleMainClass=ZipVoiceTtsLexicon
```

3. Gradle Kotlin DSL:

```bash
cd "$(git rev-parse --show-toplevel)"
cd java-api-examples/gradle-kts-examples
./gradlew run -PexampleMainClass=ZipVoiceTtsLexicon
```
