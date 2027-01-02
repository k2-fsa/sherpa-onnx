// Run ./run-vad.sh to test VAD with Whisper and SenseVoice.
import com.k2fsa.sherpa.onnx.*;

public class VadAsr {
  static OfflineRecognizer createRecognizer(String name) {
    OfflineModelConfig.Builder model = OfflineModelConfig.builder().setNumThreads(1).setDebug(false);
    if (name.equals("whisper")) {
      model.setWhisper(OfflineWhisperModelConfig.builder()
          .setEncoder("./sherpa-onnx-whisper-tiny.en/tiny.en-encoder.int8.onnx")
          .setDecoder("./sherpa-onnx-whisper-tiny.en/tiny.en-decoder.int8.onnx")
          .build());
      model.setTokens("./sherpa-onnx-whisper-tiny.en/tiny.en-tokens.txt");
    } else if (name.equals("sense-voice")) {
      model.setSenseVoice(OfflineSenseVoiceModelConfig.builder()
          .setModel("./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/model.int8.onnx")
          .build());
      model.setTokens("./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/tokens.txt");
    } else {
      throw new IllegalArgumentException("ASR must be whisper or sense-voice: " + name);
    }
    return new OfflineRecognizer(
        OfflineRecognizerConfig.builder().setOfflineModelConfig(model.build()).build());
  }

  static void run(String detector, Vad vad, String name, String filename) {
    WaveReader wave = new WaveReader(filename);
    OfflineRecognizer recognizer = createRecognizer(name);
    try {
      int rate = vad.getSampleRate();
      VadRemoveSilence.process(vad, wave, segment -> {
        OfflineStream stream = recognizer.createStream();
        try {
          stream.acceptWaveform(segment.getSamples(), rate);
          recognizer.decode(stream);
          String text = recognizer.getResult(stream).getText().trim();
          if (!text.isEmpty()) {
            double start = segment.getStart() / (double) rate;
            double duration = segment.getSamples().length / (double) rate;
            System.out.printf("%s %s %.3f -- %.3f: %s%n",
                detector, name, start, start + duration, text);
          }
        } finally {
          stream.release();
        }
      });
    } finally {
      recognizer.release();
    }
  }

  public static void main(String[] args) {
    if (args.length < 2 || args.length > 3) {
      throw new IllegalArgumentException(
          "Usage: VadAsr <silero|ten|fire-red> <whisper|sense-voice> [wave-file]");
    }
    String detector = args[0];
    String asr = args[1];
    String filename = args.length == 3
        ? args[2]
        : (asr.equals("whisper") ? "./Obama.wav" : "./lei-jun-test.wav");
    Vad vad = VadRemoveSilence.createVad(detector);
    try {
      run(detector, vad, asr, filename);
    } finally {
      vad.release();
    }
  }
}
