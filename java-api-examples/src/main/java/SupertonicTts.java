// Copyright 2026 Xiaomi Corporation
/*
 * Example: SupertonicTts.
 *
 * Starting from the sherpa-onnx repository root, download the required
 * model/input files with these commands:
 *   cd "$(git rev-parse --show-toplevel)"
 *   wget -O java-api-examples/sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2
 *   tar -xjf java-api-examples/sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2 -C java-api-examples
 *
 * The Maven, Gradle, and Gradle Kotlin DSL run tasks set the working directory
 * to java-api-examples, where the relative model and input paths resolve.
 * Run from the repository root using one of these three approaches:
 *
 * 1. Maven:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/maven-examples
 *   mvn compile exec:java -Dexample.mainClass=SupertonicTts
 *
 * 2. Gradle:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-examples
 *   ./gradlew run -PexampleMainClass=SupertonicTts
 *
 * 3. Gradle Kotlin DSL:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-kts-examples
 *   ./gradlew run -PexampleMainClass=SupertonicTts */

// This file shows how to use a Supertonic TTS English model.
import com.k2fsa.sherpa.onnx.*;
import java.util.HashMap;
import java.util.Map;

public class SupertonicTts {
  public static void main(String[] args) {
    LibraryUtils.enableDebug();
    // please visit
    // https://k2-fsa.github.io/sherpa/onnx/tts/supertonic.html
    // to download model files
    String modelDir = "./sherpa-onnx-supertonic-3-tts-int8-2026-05-11";
    String durationPredictor = modelDir + "/duration_predictor.int8.onnx";
    String textEncoder = modelDir + "/text_encoder.int8.onnx";
    String vectorEstimator = modelDir + "/vector_estimator.int8.onnx";
    String vocoder = modelDir + "/vocoder.int8.onnx";
    String ttsJson = modelDir + "/tts.json";
    String unicodeIndexer = modelDir + "/unicode_indexer.bin";
    String voiceStyle = modelDir + "/voice.bin";

    String text =
        "Today as always, men fall into two groups: slaves and free men. Whoever does not have"
            + " two-thirds of his day for himself, is a slave, whatever he may be: a statesman, a"
            + " businessman, an official, or a scholar.";

    OfflineTtsSupertonicModelConfig supertonicModelConfig =
        OfflineTtsSupertonicModelConfig.builder()
            .setDurationPredictor(durationPredictor)
            .setTextEncoder(textEncoder)
            .setVectorEstimator(vectorEstimator)
            .setVocoder(vocoder)
            .setTtsJson(ttsJson)
            .setUnicodeIndexer(unicodeIndexer)
            .setVoiceStyle(voiceStyle)
            .build();

    OfflineTtsModelConfig modelConfig =
        OfflineTtsModelConfig.builder()
            .setSupertonic(supertonicModelConfig)
            .setNumThreads(2)
            .setDebug(true)
            .build();

    OfflineTtsConfig config = OfflineTtsConfig.builder().setModel(modelConfig).build();
    OfflineTts tts = new OfflineTts(config);

    GenerationConfig genConfig = new GenerationConfig();
    genConfig.setSid(6);
    genConfig.setSpeed(1.25f);
    genConfig.setNumSteps(8);

    Map<String, String> extra = new HashMap<>();
    extra.put("lang", "en");

    genConfig.setExtra(extra);

    long start = System.currentTimeMillis();
    GeneratedAudio audio =
        tts.generateWithConfigAndCallback(
            text,
            genConfig,
            new OfflineTtsCallback() {
              @Override
              public Integer invoke(float[] samples) {
                System.out.println("callback got called with " + samples.length + " samples");
                return 1;
              }
            });

    long stop = System.currentTimeMillis();

    float timeElapsedSeconds = (stop - start) / 1000.0f;

    float audioDuration = audio.getSamples().length / (float) audio.getSampleRate();
    float realTimeFactor = timeElapsedSeconds / audioDuration;

    String waveFilename = "supertonic-tts-en.wav";
    audio.save(waveFilename);
    System.out.printf("-- elapsed : %.3f seconds\n", timeElapsedSeconds);
    System.out.printf("-- audio duration: %.3f seconds\n", audioDuration);
    System.out.printf("-- real-time factor (RTF): %.3f\n", realTimeFactor);
    System.out.printf("-- text: %s\n", text);
    System.out.printf("-- Saved to %s\n", waveFilename);

    tts.release();
  }
}
