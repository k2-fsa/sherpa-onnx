// Copyright 2024 Xiaomi Corporation

// This example uses a VAD stream and a non-streaming SenseVoice recognizer.

import com.k2fsa.sherpa.onnx.*;
import javax.sound.sampled.*;

public class VadFromMicWithNonStreamingSenseVoice {
  private static final int sampleRate = 16000;

  public static OfflineRecognizer createOfflineRecognizer() {
    // please refer to
    // https://k2-fsa.github.io/sherpa/onnx/sense-voice/index.html
    // to download model files
    String model = "./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/model.int8.onnx";
    String tokens = "./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/tokens.txt";

    OfflineSenseVoiceModelConfig senseVoice =
        OfflineSenseVoiceModelConfig.builder().setModel(model).build();

    OfflineModelConfig modelConfig =
        OfflineModelConfig.builder()
            .setSenseVoice(senseVoice)
            .setTokens(tokens)
            .setNumThreads(1)
            .setDebug(true)
            .build();

    OfflineRecognizerConfig config =
        OfflineRecognizerConfig.builder()
            .setOfflineModelConfig(modelConfig)
            .setDecodingMethod("greedy_search")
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
