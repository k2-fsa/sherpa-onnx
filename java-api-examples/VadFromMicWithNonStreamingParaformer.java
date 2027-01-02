// Copyright 2024 Xiaomi Corporation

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
