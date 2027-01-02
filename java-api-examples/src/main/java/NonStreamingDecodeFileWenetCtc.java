// Copyright 2025 Xiaomi Corporation
/*
 * Example: NonStreamingDecodeFileWenetCtc.
 *
 * Starting from the sherpa-onnx repository root, download the required
 * model/input files with these commands:
 *   cd "$(git rev-parse --show-toplevel)"
 *   wget -O java-api-examples/sherpa-onnx-wenetspeech-yue-u2pp-conformer-ctc-zh-en-cantonese-int8-2025-09-10.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-wenetspeech-yue-u2pp-conformer-ctc-zh-en-cantonese-int8-2025-09-10.tar.bz2
 *   tar -xjf java-api-examples/sherpa-onnx-wenetspeech-yue-u2pp-conformer-ctc-zh-en-cantonese-int8-2025-09-10.tar.bz2 -C java-api-examples
 *
 * The Maven, Gradle, and Gradle Kotlin DSL run tasks set the working directory
 * to java-api-examples, where the relative model and input paths resolve.
 * Run from the repository root using one of these three approaches:
 *
 * 1. Maven:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/maven-examples
 *   mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileWenetCtc
 *
 * 2. Gradle:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-examples
 *   ./gradlew run -PexampleMainClass=NonStreamingDecodeFileWenetCtc
 *
 * 3. Gradle Kotlin DSL:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-kts-examples
 *   ./gradlew run -PexampleMainClass=NonStreamingDecodeFileWenetCtc */

// This file shows how to use an offline Wenet CTC model,
// i.e., non-streaming Wenet CTC model,
// to decode files.
import com.k2fsa.sherpa.onnx.*;

public class NonStreamingDecodeFileWenetCtc {
  public static void main(String[] args) {
    // please refer to
    // https://k2-fsa.github.io/sherpa/onnx/sense-voice/index.html
    // to download model files
    String model =
        "sherpa-onnx-wenetspeech-yue-u2pp-conformer-ctc-zh-en-cantonese-int8-2025-09-10/model.int8.onnx";

    String tokens =
        "sherpa-onnx-wenetspeech-yue-u2pp-conformer-ctc-zh-en-cantonese-int8-2025-09-10/tokens.txt";

    String waveFilename =
        "sherpa-onnx-wenetspeech-yue-u2pp-conformer-ctc-zh-en-cantonese-int8-2025-09-10/test_wavs/yue-0.wav";

    WaveReader reader = new WaveReader(waveFilename);

    OfflineWenetCtcModelConfig wenetCtc =
        OfflineWenetCtcModelConfig.builder().setModel(model).build();

    OfflineModelConfig modelConfig =
        OfflineModelConfig.builder()
            .setWenetCtc(wenetCtc)
            .setTokens(tokens)
            .setNumThreads(1)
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

    recognizer.decode(stream);

    String text = recognizer.getResult(stream).getText();

    System.out.printf("filename:%s\nresult:%s\n", waveFilename, text);

    stream.release();
    recognizer.release();
  }
}
