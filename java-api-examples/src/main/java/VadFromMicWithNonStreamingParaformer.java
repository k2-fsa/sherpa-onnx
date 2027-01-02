// Copyright 2024 Xiaomi Corporation
/*
 * Example: VadFromMicWithNonStreamingParaformer.
 *
 * Starting from the sherpa-onnx repository root, download the required
 * model/input files with these commands:
 *   cd "$(git rev-parse --show-toplevel)"
 *   wget -O java-api-examples/silero_vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
 *   cd "$(git rev-parse --show-toplevel)"
 *   wget -O java-api-examples/ten-vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx
 *   cd "$(git rev-parse --show-toplevel)"
 *   wget -O java-api-examples/fire_red_vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx
 *   cd "$(git rev-parse --show-toplevel)"
 *   wget -O java-api-examples/sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2
 *   tar -xjf java-api-examples/sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2 -C java-api-examples
 *   cd "$(git rev-parse --show-toplevel)"
 *   wget -O java-api-examples/itn_zh_number.fst https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/itn_zh_number.fst
 *
 * The Maven, Gradle, and Gradle Kotlin DSL run tasks set the working directory
 * to java-api-examples, where the relative model and input paths resolve.
 * Run from the repository root using one of these three approaches:
 *
 * 1. Maven:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/maven-examples
 *   mvn compile exec:java -Dexample.mainClass=VadFromMicWithNonStreamingParaformer -Dexec.args="silero"
 *
 * 2. Gradle:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-examples
 *   ./gradlew run -PexampleMainClass=VadFromMicWithNonStreamingParaformer --args="silero"
 *
 * 3. Gradle Kotlin DSL:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-kts-examples
 *   ./gradlew run -PexampleMainClass=VadFromMicWithNonStreamingParaformer --args="silero" */

// This example uses a VAD stream and a non-streaming Paraformer recognizer.

import com.k2fsa.sherpa.onnx.*;
import javax.sound.sampled.*;

public class VadFromMicWithNonStreamingParaformer {
  private static final int sampleRate = 16000;

  public static OfflineRecognizer createOfflineRecognizer() {
    // please refer to
    // https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-paraformer/paraformer-models.html#csukuangfj-sherpa-onnx-paraformer-zh-2023-09-14-chinese-english
    // to download model files
    String model = "./sherpa-onnx-paraformer-zh-2023-09-14/model.int8.onnx";
    String tokens = "./sherpa-onnx-paraformer-zh-2023-09-14/tokens.txt";

    // https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/itn_zh_number.fst
    String ruleFsts = "./itn_zh_number.fst";

    OfflineParaformerModelConfig paraformer =
        OfflineParaformerModelConfig.builder().setModel(model).build();

    OfflineModelConfig modelConfig =
        OfflineModelConfig.builder()
            .setParaformer(paraformer)
            .setTokens(tokens)
            .setNumThreads(1)
            .setDebug(true)
            .build();

    OfflineRecognizerConfig config =
        OfflineRecognizerConfig.builder()
            .setOfflineModelConfig(modelConfig)
            .setDecodingMethod("greedy_search")
            .setRuleFsts(ruleFsts)
            .build();

    return new OfflineRecognizer(config);
  }

  public static void main(String[] args) {
    Vad vad = VadRemoveSilence.createVad(args.length > 0 ? args[0] : "silero");
    OfflineRecognizer recognizer = createOfflineRecognizer();
    try {
      VadMicStream.run(vad, sampleRate, segment -> {
        double start = segment.getStart() / (double) vad.getSampleRate();
        double duration = segment.getSamples().length / (double) vad.getSampleRate();
        OfflineStream stream = recognizer.createStream();
        String text;
        try {
          stream.acceptWaveform(segment.getSamples(), vad.getSampleRate());
          recognizer.decode(stream);
          text = recognizer.getResult(stream).getText();
        } finally {
          stream.release();
        }
        if (!text.isEmpty()) {
          System.out.printf("%.3f -- %.3f: %s%n", start, start + duration, text);
        }
        return !text.contains("退出程序");
      });
    } catch (LineUnavailableException e) {
      System.err.println("Failed to open microphone: " + e.getMessage());
    } finally {
      vad.release();
      recognizer.release();
    }
  }
}
