// Copyright 2026 Matias Lin
/*
 * Example: OfflineAddDiacritics.
 *
 * Starting from the sherpa-onnx repository root, download the required
 * model/input files with these commands:
 *   cd "$(git rev-parse --show-toplevel)"
 *   wget -O java-api-examples/eo_model_onnx.zip https://github.com/abjadai/catt/releases/download/v2/eo_model_onnx.zip
 *   unzip -o java-api-examples/eo_model_onnx.zip -d java-api-examples
 *
 * The Maven, Gradle, and Gradle Kotlin DSL run tasks set the working directory
 * to java-api-examples, where the relative model and input paths resolve.
 * Run from the repository root using one of these three approaches:
 *
 * 1. Maven:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/maven-examples
 *   mvn compile exec:java -Dexample.mainClass=OfflineAddDiacritics
 *
 * 2. Gradle:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-examples
 *   ./gradlew run -PexampleMainClass=OfflineAddDiacritics
 *
 * 3. Gradle Kotlin DSL:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-kts-examples
 *   ./gradlew run -PexampleMainClass=OfflineAddDiacritics */

// This file shows how to use a CATT diacritization model to add diacritics to Arabic text.
import com.k2fsa.sherpa.onnx.*;

public class OfflineAddDiacritics {
  public static void main(String[] args) {
    // please download the model from
    // https://github.com/abjadai/catt/releases/download/v2/eo_model_onnx.zip
    String cattEncoder = "./catt_eo_model_onnx/encoder.onnx";
    String cattDecoder = "./catt_eo_model_onnx/decoder.onnx";
    OfflineDiacritizationModelConfig modelConfig =
        OfflineDiacritizationModelConfig.builder()
            .setCattEncoder(cattEncoder)
            .setCattDecoder(cattDecoder)
            .setNumThreads(1)
            .setDebug(true)
            .build();
    OfflineDiacritizationConfig config =
        OfflineDiacritizationConfig.builder().setModel(modelConfig).build();

    OfflineDiacritization diacrt = new OfflineDiacritization(config);

    String[] sentences =
        new String[] {
          "وقالت مجلة نيوزويك الأمريكية التحديث الجديد ل إنستجرام يمكن أن يساهم في إيقاف وكشف الحسابات المزورة بسهولة شديدة",
          "اللغة العربية من أقدم اللغات السامية",
        };

    System.out.println("---");
    for (String text : sentences) {
      String out = diacrt.addDiacritics(text);
      System.out.printf("Input: %s\n", text);
      System.out.printf("Output: %s\n", out);
      System.out.println("---");
    }
  }
}
