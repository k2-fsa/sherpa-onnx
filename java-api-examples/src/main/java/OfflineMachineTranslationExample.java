// Copyright 2026 Xiaomi Corporation
/*
 * Example: OfflineMachineTranslationExample.
 *
 * Starting from the sherpa-onnx repository root, download the required
 * model/input files with these commands:
 *   cd "$(git rev-parse --show-toplevel)"
 *   wget -O java-api-examples/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
 *   tar -xjf java-api-examples/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2 -C java-api-examples
 *
 * The Maven, Gradle, and Gradle Kotlin DSL run tasks set the working directory
 * to java-api-examples, where the relative model and input paths resolve.
 * Run from the repository root using one of these three approaches:
 *
 * 1. Maven:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/maven-examples
 *   mvn compile exec:java -Dexample.mainClass=OfflineMachineTranslationExample
 *
 * 2. Gradle:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-examples
 *   ./gradlew run -PexampleMainClass=OfflineMachineTranslationExample
 *
 * 3. Gradle Kotlin DSL:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-kts-examples
 *   ./gradlew run -PexampleMainClass=OfflineMachineTranslationExample */

import com.k2fsa.sherpa.onnx.OfflineMachineTranslation;
import com.k2fsa.sherpa.onnx.OfflineMachineTranslationConfig;
import com.k2fsa.sherpa.onnx.OfflineMachineTranslationModelConfig;
import com.k2fsa.sherpa.onnx.OfflineMachineTranslationVoxNexusModelConfig;
import com.k2fsa.sherpa.onnx.OfflineTextStream;
import com.k2fsa.sherpa.onnx.OfflineTranslationCallback;
import com.k2fsa.sherpa.onnx.OfflineTranslationChunkResult;
import com.k2fsa.sherpa.onnx.OfflineTranslationResult;

public class OfflineMachineTranslationExample {
  public static void main(String[] args) {
    String modelDir = "./sherpa-onnx-voxnexus-mt-0.6b-int4";
    OfflineMachineTranslationVoxNexusModelConfig voxNexus =
        OfflineMachineTranslationVoxNexusModelConfig.builder()
            .setEncoder(modelDir + "/encoder.onnx")
            .setDecoder(modelDir + "/decoder.onnx")
            .setTokenizer(modelDir + "/tokenizer.json")
            .build();
    OfflineMachineTranslationModelConfig model =
        OfflineMachineTranslationModelConfig.builder().setVoxnexus(voxNexus).build();
    OfflineMachineTranslationConfig config =
        OfflineMachineTranslationConfig.builder()
            .setModel(model)
            .setSourceLanguage("en")
            .setTargetLanguage("zh")
            .build();

    OfflineMachineTranslation translator = new OfflineMachineTranslation(config);
    OfflineTextStream stream = translator.createStream();

    try {
      String sourceText =
          "Most of us take life for granted. We know that one day we must die, but "
              + "usually we picture that day as far in the future. When we are in buoyant "
              + "health, death is all but unimaginable. We seldom think of it. The days "
              + "stretch out in an endless vista. So we go about our petty tasks, hardly "
              + "aware of our listless attitude toward life.";
      stream.setSourceText(sourceText);

      // Callback forms include an anonymous class (shown below) or a lambda:
      // (chunk, progress) -> {
      //   System.out.printf("%3.0f%%: %s -> %s%n", progress * 100,
      //       chunk.getSourceText(), chunk.getText());
      //   return 1;  // Return 0 to stop before the next chunk.
      // }
      OfflineTranslationResult result =
          translator.translateStream(
              stream,
              new OfflineTranslationCallback() {
                @Override
                public int onChunk(OfflineTranslationChunkResult chunk, float progress) {
                  System.out.printf(
                      "%3.0f%%: %s -> %s%n",
                      progress * 100, chunk.getSourceText(), chunk.getText());
                  // Return 0 to stop before the next chunk; return nonzero to continue.
                  return 1;
                }
              });

      if (!result.isComplete() || result.getChunks().isEmpty()) {
        throw new IllegalStateException("Translation did not complete: " + result.getError());
      }
    } finally {
      stream.release();
      translator.release();
    }
  }
}
