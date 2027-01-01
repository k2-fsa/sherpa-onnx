// Run ./run-vad-stream.sh to download models and test audio from
// https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
import com.k2fsa.sherpa.onnx.*;
import java.util.Arrays;
import java.util.function.Consumer;

public class VadStream {
  static Vad createVad(String name) {
    VadModelConfig.Builder config = VadModelConfig.builder().setDebug(false);
    switch (name) {
      case "silero":
        config.setSileroVadModelConfig(
            SileroVadModelConfig.builder().setModel("./silero_vad.onnx").build());
        break;
      case "ten":
        config.setTenVadModelConfig(TenVadModelConfig.builder().setModel("./ten-vad.onnx").build());
        break;
      default:
        throw new IllegalArgumentException("Unknown VAD: " + name);
    }
    return new Vad(config.build());
  }

  static void drain(Vad vad, OnlineStream stream, Consumer<SpeechSegment> onSegment) {
    while (!vad.empty(stream)) {
      onSegment.accept(vad.front(stream));
      vad.pop(stream);
    }
  }

  static void detect(Vad vad, WaveReader wave, Consumer<SpeechSegment> onSegment) {
    OnlineStream stream = vad.createStream();
    try {
      float[] audio = wave.getSamples();
      int rate = wave.getSampleRate();
      int chunk = Math.max(1, rate / 10); // 100 ms at the input rate
      for (int i = 0; i < audio.length; i += chunk) {
        stream.acceptWaveform(Arrays.copyOfRange(audio, i, Math.min(i + chunk, audio.length)), rate);
        while (vad.isReady(stream)) {
          vad.process(stream);
          drain(vad, stream, onSegment);
        }
      }
      vad.flush(stream);
      drain(vad, stream, onSegment);
    } finally {
      stream.release();
    }
  }

  public static void main(String[] args) {
    Vad vad = createVad("silero");
    try {
      int rate = vad.getSampleRate();
      detect(vad, new WaveReader("./Obama.wav"), segment -> {
        double start = (double) segment.getStart() / rate;
        double duration = (double) segment.getSamples().length / rate;
        System.out.printf("Speech %.3f -- %.3f%n", start, start + duration);
      });
    } finally {
      vad.release();
    }
  }
}
