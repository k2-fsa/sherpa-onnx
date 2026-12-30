// Run ./run-vad-stream.sh. Each recognizer is reused across the VAD models.
import com.k2fsa.sherpa.onnx.*;

public class VadStreamAsr {
  static OfflineRecognizer createRecognizer(String name) {
    OfflineModelConfig.Builder model = OfflineModelConfig.builder().setNumThreads(1).setDebug(false);
    if (name.equals("whisper")) {
      model.setWhisper(OfflineWhisperModelConfig.builder()
          .setEncoder("./sherpa-onnx-whisper-tiny.en/tiny.en-encoder.int8.onnx")
          .setDecoder("./sherpa-onnx-whisper-tiny.en/tiny.en-decoder.int8.onnx")
          .build());
      model.setTokens("./sherpa-onnx-whisper-tiny.en/tiny.en-tokens.txt");
    } else {
      model.setSenseVoice(OfflineSenseVoiceModelConfig.builder()
          .setModel("./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/model.int8.onnx")
          .build());
      model.setTokens("./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/tokens.txt");
    }
    return new OfflineRecognizer(
        OfflineRecognizerConfig.builder().setOfflineModelConfig(model.build()).build());
  }

  static void run(String name, String filename) {
    WaveReader wave = new WaveReader(filename);
    OfflineRecognizer recognizer = createRecognizer(name);
    try {
      for (String detector : new String[] {"silero", "ten"}) {
        Vad vad = VadStream.createVad(detector);
        try {
          int rate = vad.getSampleRate();
          VadStream.detect(vad, wave, segment -> {
            OfflineStream stream = recognizer.createStream();
            try {
              if (name.equals("whisper")) {
                // Short segments can exceed Whisper's default six tokens per second.
                stream.setOption("max_tokens_per_second", "12");
              }
              stream.acceptWaveform(segment.getSamples(), rate);
              recognizer.decode(stream);
              String text = recognizer.getResult(stream).getText().trim();
              if (!text.isEmpty()) {
                System.out.printf("%s %s %.3f: %s%n",
                    detector, name, (double) segment.getStart() / rate, text);
              }
            } finally {
              stream.release();
            }
          });
        } finally {
          vad.release();
        }
      }
    } finally {
      recognizer.release();
    }
  }

  public static void main(String[] args) {
    run("whisper", "./Obama.wav");
    run("sense-voice", "./lei-jun-test.wav");
  }
}
