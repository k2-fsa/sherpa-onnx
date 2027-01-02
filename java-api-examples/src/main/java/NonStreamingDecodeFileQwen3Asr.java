// Copyright 2026 Xiaomi Corporation
/*
 * Example: NonStreamingDecodeFileQwen3Asr.
 *
 * Starting from the sherpa-onnx repository root, download the required
 * model/input files with these commands:
 *   cd "$(git rev-parse --show-toplevel)"
 *   wget -O java-api-examples/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2
 *   tar -xjf java-api-examples/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2 -C java-api-examples
 *
 * The Maven, Gradle, and Gradle Kotlin DSL run tasks set the working directory
 * to java-api-examples, where the relative model and input paths resolve.
 * Run from the repository root using one of these three approaches:
 *
 * 1. Maven:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/maven-examples
 *   mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileQwen3Asr
 *
 * 2. Gradle:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-examples
 *   ./gradlew run -PexampleMainClass=NonStreamingDecodeFileQwen3Asr
 *
 * 3. Gradle Kotlin DSL:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-kts-examples
 *   ./gradlew run -PexampleMainClass=NonStreamingDecodeFileQwen3Asr */

// This file shows how to use an offline Qwen3 ASR model,
// i.e., non-streaming Qwen3 ASR model,
// to decode files.
import com.k2fsa.sherpa.onnx.*;

public class NonStreamingDecodeFileQwen3Asr {
  public static void main(String[] args) {
    String modelDir = "./sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25";
    String convFrontend = modelDir + "/conv_frontend.onnx";
    String encoder = modelDir + "/encoder.int8.onnx";
    String decoder = modelDir + "/decoder.int8.onnx";
    String tokenizer = modelDir + "/tokenizer";

    String tokens = "";

    String waveFilename = modelDir + "/test_wavs/raokouling.wav";

    WaveReader reader = new WaveReader(waveFilename);

    OfflineQwen3AsrModelConfig qwen3Asr =
        OfflineQwen3AsrModelConfig.builder()
            .setConvFrontend(convFrontend)
            .setEncoder(encoder)
            .setDecoder(decoder)
            .setTokenizer(tokenizer)
            .setHotwords("")
            .build();

    OfflineModelConfig modelConfig =
        OfflineModelConfig.builder()
            .setQwen3Asr(qwen3Asr)
            .setTokens(tokens)
            .setNumThreads(3)
            .setDebug(true)
            .build();

    OfflineRecognizerConfig config =
        OfflineRecognizerConfig.builder()
            .setOfflineModelConfig(modelConfig)
            .setDecodingMethod("greedy_search")
            .build();

    OfflineRecognizer recognizer = new OfflineRecognizer(config);
    OfflineStream stream = recognizer.createStream();
    stream.acceptWaveform(reader.getSamples(), reader.getSampleRate());

    long start = System.currentTimeMillis();
    recognizer.decode(stream);
    long stop = System.currentTimeMillis();

    String text = recognizer.getResult(stream).getText();

    float timeElapsedSeconds = (stop - start) / 1000.0f;
    float audioDuration = reader.getSamples().length / (float) reader.getSampleRate();
    float realTimeFactor = timeElapsedSeconds / audioDuration;

    System.out.printf("filename:%s\nresult:%s\n", waveFilename, text);
    System.out.printf("-- elapsed : %.3f seconds\n", timeElapsedSeconds);
    System.out.printf("-- audio duration: %.3f seconds\n", audioDuration);
    System.out.printf("-- real-time factor (RTF): %.3f\n", realTimeFactor);

    stream.release();
    recognizer.release();
  }
}
