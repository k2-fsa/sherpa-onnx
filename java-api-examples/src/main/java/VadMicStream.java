// Copyright 2027 Xiaomi Corporation
/*
 * Example: VadMicStream.
 *
 * This is a helper class with no main method or standalone model files.
 * It is used by the microphone VAD examples.
 *
 * Build the shared sources with any of these approaches:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/maven-examples && mvn package
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-examples && ./gradlew build
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-kts-examples && ./gradlew build */
// No standalone assets; this is a helper used by microphone VAD examples.
// No standalone assets; this is a helper used by microphone VAD examples.

import com.k2fsa.sherpa.onnx.*;
import javax.sound.sampled.*;

public class VadMicStream {
  @FunctionalInterface
  public interface SegmentHandler {
    boolean onSegment(SpeechSegment segment);
  }

  public static void run(Vad vad, int sampleRate, SegmentHandler handler)
      throws LineUnavailableException {
    AudioFormat format = new AudioFormat(sampleRate, 16, 1, true, false);
    DataLine.Info info = new DataLine.Info(TargetDataLine.class, format);
    TargetDataLine line = (TargetDataLine) AudioSystem.getLine(info);
    line.open(format);
    line.start();

    OnlineStream stream = vad.createStream();
    byte[] buffer = new byte[sampleRate / 10 * 2];
    boolean running = true;
    try {
      System.out.println("Started. Please speak");
      while (line.isOpen() && running) {
        int n = line.read(buffer, 0, buffer.length);
        if (n < 2) {
          continue;
        }

        float[] samples = new float[n / 2];
        for (int i = 0; i < samples.length; ++i) {
          int low = buffer[2 * i] & 0xff;
          int high = buffer[2 * i + 1];
          samples[i] = (short) ((high << 8) | low) / 32768.0f;
        }

        stream.acceptWaveform(samples, sampleRate);
        while (vad.isReady(stream) || !vad.empty(stream)) {
          if (vad.isReady(stream)) {
            vad.process(stream);
          }
          while (!vad.empty(stream)) {
            SpeechSegment segment = vad.front(stream);
            vad.pop(stream);
            if (segment != null && !handler.onSegment(segment)) {
              running = false;
              break;
            }
          }
        }
      }

      vad.flush(stream);
      while (vad.isReady(stream) || !vad.empty(stream)) {
        if (vad.isReady(stream)) {
          vad.process(stream);
        }
        while (!vad.empty(stream)) {
          SpeechSegment segment = vad.front(stream);
          vad.pop(stream);
          if (segment != null) {
            handler.onSegment(segment);
          }
        }
      }
    } finally {
      stream.release();
      line.stop();
      line.close();
    }
  }
}
