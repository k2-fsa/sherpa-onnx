// Copyright 2024 Xiaomi Corporation
/*
 * Example: SpokenLanguageIdentificationWhisper.
 *
 * Starting from the sherpa-onnx repository root, download the required
 * model/input files with these commands:
 *   cd "$(git rev-parse --show-toplevel)"
 *   wget -O java-api-examples/sherpa-onnx-whisper-tiny.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.tar.bz2
 *   tar -xjf java-api-examples/sherpa-onnx-whisper-tiny.tar.bz2 -C java-api-examples
 *   cd "$(git rev-parse --show-toplevel)"
 *   wget -O java-api-examples/spoken-language-identification-test-wavs.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/spoken-language-identification-test-wavs.tar.bz2
 *   tar -xjf java-api-examples/spoken-language-identification-test-wavs.tar.bz2 -C java-api-examples
 *
 * The Maven, Gradle, and Gradle Kotlin DSL run tasks set the working directory
 * to java-api-examples, where the relative model and input paths resolve.
 * Run from the repository root using one of these three approaches:
 *
 * 1. Maven:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/maven-examples
 *   mvn compile exec:java -Dexample.mainClass=SpokenLanguageIdentificationWhisper
 *
 * 2. Gradle:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-examples
 *   ./gradlew run -PexampleMainClass=SpokenLanguageIdentificationWhisper
 *
 * 3. Gradle Kotlin DSL:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-kts-examples
 *   ./gradlew run -PexampleMainClass=SpokenLanguageIdentificationWhisper */

// This file shows how to use a multilingual whisper model for
// spoken language identification.
//
// Note that it needs a multilingual whisper model. For instance,
// tiny works, but tiny.en doesn't.
import com.k2fsa.sherpa.onnx.*;

public class SpokenLanguageIdentificationWhisper {
  public static void main(String[] args) {
    // please download model and test files from
    // https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
    String encoder = "./sherpa-onnx-whisper-tiny/tiny-encoder.int8.onnx";
    String decoder = "./sherpa-onnx-whisper-tiny/tiny-decoder.int8.onnx";

    String[] testFiles =
        new String[] {
          "./spoken-language-identification-test-wavs/en-english.wav",
          "./spoken-language-identification-test-wavs/de-german.wav",
          "./spoken-language-identification-test-wavs/zh-chinese.wav",
          "./spoken-language-identification-test-wavs/es-spanish.wav",
          "./spoken-language-identification-test-wavs/fa-persian.wav",
          "./spoken-language-identification-test-wavs/ko-korean.wav",
          "./spoken-language-identification-test-wavs/ja-japanese.wav",
          "./spoken-language-identification-test-wavs/ru-russian.wav",
          "./spoken-language-identification-test-wavs/uk-ukrainian.wav",
        };

    SpokenLanguageIdentificationWhisperConfig whisper =
        SpokenLanguageIdentificationWhisperConfig.builder()
            .setEncoder(encoder)
            .setDecoder(decoder)
            .build();

    SpokenLanguageIdentificationConfig config =
        SpokenLanguageIdentificationConfig.builder()
            .setWhisper(whisper)
            .setNumThreads(1)
            .setDebug(true)
            .build();

    SpokenLanguageIdentification slid = new SpokenLanguageIdentification(config);
    for (String filename : testFiles) {
      WaveReader reader = new WaveReader(filename);

      OfflineStream stream = slid.createStream();
      stream.acceptWaveform(reader.getSamples(), reader.getSampleRate());

      String lang = slid.compute(stream);
      System.out.println("---");
      System.out.printf("filename: %s\n", filename);
      System.out.printf("lang: %s\n", lang);

      stream.release();
    }
    System.out.println("---");

    slid.release();
  }
}
