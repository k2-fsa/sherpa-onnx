// Copyright 2024 Xiaomi Corporation
/*
 * Example: StreamingDecodeFileToneCtc.
 *
 * Starting from the sherpa-onnx repository root, download the required
 * model/input files with these commands:
 *   cd "$(git rev-parse --show-toplevel)"
 *   wget -O java-api-examples/sherpa-onnx-streaming-t-one-russian-2025-09-08.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-t-one-russian-2025-09-08.tar.bz2
 *   tar -xjf java-api-examples/sherpa-onnx-streaming-t-one-russian-2025-09-08.tar.bz2 -C java-api-examples
 *
 * The Maven, Gradle, and Gradle Kotlin DSL run tasks set the working directory
 * to java-api-examples, where the relative model and input paths resolve.
 * Run from the repository root using one of these three approaches:
 *
 * 1. Maven:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/maven-examples
 *   mvn compile exec:java -Dexample.mainClass=StreamingDecodeFileToneCtc
 *
 * 2. Gradle:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-examples
 *   ./gradlew run -PexampleMainClass=StreamingDecodeFileToneCtc
 *
 * 3. Gradle Kotlin DSL:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-kts-examples
 *   ./gradlew run -PexampleMainClass=StreamingDecodeFileToneCtc */

// This file shows how to use an online T-one CTC model, i.e.,
// streaming T-one CTC model, to decode files.
import com.k2fsa.sherpa.onnx.*;

public class StreamingDecodeFileToneCtc {
  public static void main(String[] args) {
    String model = "./sherpa-onnx-streaming-t-one-russian-2025-09-08/model.onnx";
    String tokens = "./sherpa-onnx-streaming-t-one-russian-2025-09-08/tokens.txt";
    String waveFilename = "./sherpa-onnx-streaming-t-one-russian-2025-09-08/0.wav";

    WaveReader reader = new WaveReader(waveFilename);

    OnlineToneCtcModelConfig ctc = OnlineToneCtcModelConfig.builder().setModel(model).build();

    OnlineModelConfig modelConfig =
        OnlineModelConfig.builder()
            .setToneCtc(ctc)
            .setTokens(tokens)
            .setNumThreads(1)
            .setDebug(true)
            .build();

    OnlineRecognizerConfig config =
        OnlineRecognizerConfig.builder()
            .setOnlineModelConfig(modelConfig)
            .setDecodingMethod("greedy_search")
            .build();

    OnlineRecognizer recognizer = new OnlineRecognizer(config);
    OnlineStream stream = recognizer.createStream();

    float[] leftPaddings = new float[(int) (0.3 * reader.getSampleRate())];
    stream.acceptWaveform(leftPaddings, reader.getSampleRate());

    stream.acceptWaveform(reader.getSamples(), reader.getSampleRate());

    float[] tailPaddings = new float[(int) (0.6 * reader.getSampleRate())];
    stream.acceptWaveform(tailPaddings, reader.getSampleRate());

    while (recognizer.isReady(stream)) {
      recognizer.decode(stream);
    }

    String text = recognizer.getResult(stream).getText();

    System.out.printf("filename:%s\nresult:%s\n", waveFilename, text);

    stream.release();
    recognizer.release();
  }
}
