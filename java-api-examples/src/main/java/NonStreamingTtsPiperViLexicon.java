// Copyright 2026 TranHoaiPhu
/*
 * Example: NonStreamingTtsPiperViLexicon.
 *
 * Starting from the sherpa-onnx repository root, download the required
 * model/input files with these commands:
 *   cd "$(git rev-parse --show-toplevel)"
 *   wget -O java-api-examples/vits-piper-vi_VN-vais1000-medium.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-vi_VN-vais1000-medium.tar.bz2
 *   tar -xjf java-api-examples/vits-piper-vi_VN-vais1000-medium.tar.bz2 -C java-api-examples
 *   cd "$(git rev-parse --show-toplevel)"
 *   wget -O java-api-examples/lexicon-vi.txt https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-vi.txt
 *   cd "$(git rev-parse --show-toplevel)"
 *   wget -O java-api-examples/vietnamese-tn.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vietnamese-tn.tar.bz2
 *   tar -xjf java-api-examples/vietnamese-tn.tar.bz2 -C java-api-examples
 *
 * The Maven, Gradle, and Gradle Kotlin DSL run tasks set the working directory
 * to java-api-examples, where the relative model and input paths resolve.
 * Run from the repository root using one of these three approaches:
 *
 * 1. Maven:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/maven-examples
 *   mvn compile exec:java -Dexample.mainClass=NonStreamingTtsPiperViLexicon
 *
 * 2. Gradle:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-examples
 *   ./gradlew run -PexampleMainClass=NonStreamingTtsPiperViLexicon
 *
 * 3. Gradle Kotlin DSL:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-kts-examples
 *   ./gradlew run -PexampleMainClass=NonStreamingTtsPiperViLexicon */

// This file shows how to use a piper VITS Vietnamese TTS model
// with lexicon-based phonemization and Vietnamese text normalization FST.
import com.k2fsa.sherpa.onnx.*;

public class NonStreamingTtsPiperViLexicon {
  public static void main(String[] args) {
    // please visit
    // https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models
    // to download model, lexicon, and text normalization files
    String model = "./vits-piper-vi_VN-vais1000-medium/vi_VN-vais1000-medium.onnx";
    String tokens = "./vits-piper-vi_VN-vais1000-medium/tokens.txt";
    String lexicon = "./lexicon-vi.txt";
    String ruleFsts = "./vietnamese-tn/vietnamese_tn.fst";
    String text =
        "Xin chào các bạn. Hôm nay là ngày 20/11/2026, cuộc họp bắt đầu lúc 9h30 tại Hà Nội."
            + " Giá vé là 150.000đ, giảm 15% so với năm ngoái.";

    OfflineTtsVitsModelConfig vitsModelConfig =
        OfflineTtsVitsModelConfig.builder()
            .setModel(model)
            .setTokens(tokens)
            .setLexicon(lexicon)
            .build();

    OfflineTtsModelConfig modelConfig =
        OfflineTtsModelConfig.builder()
            .setVits(vitsModelConfig)
            .setNumThreads(1)
            .setDebug(true)
            .build();

    OfflineTtsConfig config =
        OfflineTtsConfig.builder().setModel(modelConfig).setRuleFsts(ruleFsts).build();

    OfflineTts tts = new OfflineTts(config);
    try {
      int sid = 0;
      float speed = 1.0f;
      GenerationConfig genConfig = new GenerationConfig();
      genConfig.setSid(sid);
      genConfig.setSpeed(speed);
      genConfig.setSilenceScale(config.getSilenceScale());
      long start = System.currentTimeMillis();
      GeneratedAudio audio =
          tts.generateWithConfigAndCallback(text, genConfig, (float[] samples) -> 1);
      long stop = System.currentTimeMillis();

      if (audio == null || audio.getSamples() == null || audio.getSamples().length == 0
          || audio.getSampleRate() <= 0) {
        throw new RuntimeException("Failed to generate audio");
      }

      float timeElapsedSeconds = (stop - start) / 1000.0f;
      float audioDuration = audio.getSamples().length / (float) audio.getSampleRate();
      float realTimeFactor = timeElapsedSeconds / audioDuration;

      String waveFilename = "tts-piper-vi-lexicon.wav";
      if (!audio.save(waveFilename)) {
        throw new RuntimeException("Failed to save " + waveFilename);
      }

      System.out.printf("-- elapsed : %.3f seconds\n", timeElapsedSeconds);
      System.out.printf("-- audio duration: %.3f seconds\n", audioDuration);
      System.out.printf("-- real-time factor (RTF): %.3f\n", realTimeFactor);
      System.out.printf("-- text: %s\n", text);
      System.out.printf("-- Saved to %s\n", waveFilename);
    } finally {
      tts.release();
    }
  }
}
