// Copyright 2026 Xiaomi Corporation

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
