// Copyright 2027 Xiaomi Corporation

// This example saves completed microphone speech segments with Silero or TEN.

import com.k2fsa.sherpa.onnx.*;
import javax.sound.sampled.LineUnavailableException;

public class VadFromMic {
  public static void main(String[] args) {
    int sampleRate = 16000;
    Vad vad = VadRemoveSilence.createVad(args.length > 0 ? args[0] : "silero");
    int[] index = {0};
    try {
      VadMicStream.run(vad, sampleRate, segment -> {
        float[] samples = segment.getSamples();
        double duration = samples.length / (double) vad.getSampleRate();
        String filename = String.format("seg-%d-%.3fs.wav", index[0]++, duration);
        WaveWriter.write(filename, samples, vad.getSampleRate());
        System.out.printf("Saved to %s%n", filename);
        return true;
      });
    } catch (LineUnavailableException e) {
      System.err.println("Failed to open microphone: " + e.getMessage());
    } finally {
      vad.release();
    }
  }
}
