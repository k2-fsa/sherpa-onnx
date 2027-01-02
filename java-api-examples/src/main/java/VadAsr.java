/*
 * Example: VadAsr.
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
 *   wget -O java-api-examples/Obama.wav https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/Obama.wav
 *   cd "$(git rev-parse --show-toplevel)"
 *   wget -O java-api-examples/lei-jun-test.wav https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/lei-jun-test.wav
 *   cd "$(git rev-parse --show-toplevel)"
 *   wget -O java-api-examples/sherpa-onnx-whisper-tiny.en.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2
 *   tar -xjf java-api-examples/sherpa-onnx-whisper-tiny.en.tar.bz2 -C java-api-examples
 *   cd "$(git rev-parse --show-toplevel)"
 *   wget -O java-api-examples/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
 *   tar -xjf java-api-examples/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2 -C java-api-examples
 *
 * The Maven, Gradle, and Gradle Kotlin DSL run tasks set the working directory
 * to java-api-examples, where the relative model and input paths resolve.
 * Run from the repository root using one of these three approaches:
 *
 * 1. Maven:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/maven-examples
 *   mvn compile exec:java -Dexample.mainClass=VadAsr -Dexec.args="silero whisper"
 *
 * 2. Gradle:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-examples
 *   ./gradlew run -PexampleMainClass=VadAsr --args="silero whisper"
 *
 * 3. Gradle Kotlin DSL:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-kts-examples
 *   ./gradlew run -PexampleMainClass=VadAsr --args="silero whisper" */
// Required models and Maven/Gradle commands are documented in README.md.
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
