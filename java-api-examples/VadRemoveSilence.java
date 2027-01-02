// Copyright 2027 Xiaomi Corporation

// This example removes silence with a stream-based VAD. Select Silero or TEN
// with the first argument.

import com.k2fsa.sherpa.onnx.*;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.function.Consumer;

public class VadRemoveSilence {
  static Vad createVad(String type) {
    VadModelConfig.Builder config = VadModelConfig.builder().setDebug(false);
    switch (type) {
      case "silero":
        config.setSileroVadModelConfig(
            SileroVadModelConfig.builder().setModel("./silero_vad.onnx").build());
        break;
      case "ten":
        config.setTenVadModelConfig(TenVadModelConfig.builder().setModel("./ten-vad.onnx").build());
        break;
      case "fire-red":
        config.setFireRedVadModelConfig(
            FireRedVadModelConfig.builder().setModel("./fire_red_vad.onnx").build());
        break;
      default:
        throw new IllegalArgumentException("VAD must be silero, ten, or fire-red: " + type);
    }
    return new Vad(config.build());
  }

  static void process(Vad vad, WaveReader wave, Consumer<SpeechSegment> onSegment) {
    OnlineStream stream = vad.createStream();
    try {
      float[] audio = wave.getSamples();
      int sampleRate = wave.getSampleRate();
      int chunkSize = Math.max(1, sampleRate / 10);
      for (int offset = 0; offset < audio.length; offset += chunkSize) {
        stream.acceptWaveform(
            Arrays.copyOfRange(audio, offset, Math.min(offset + chunkSize, audio.length)), sampleRate);
        processReadySegments(vad, stream, onSegment);
      }
      vad.flush(stream);
      processReadySegments(vad, stream, onSegment);
    } finally {
      stream.release();
    }
  }

  static void processReadySegments(Vad vad, OnlineStream stream, Consumer<SpeechSegment> onSegment) {
    while (vad.isReady(stream) || !vad.empty(stream)) {
      if (vad.isReady(stream)) {
        vad.process(stream);
      }
      while (!vad.empty(stream)) {
        SpeechSegment segment = vad.front(stream);
        vad.pop(stream);
        if (segment != null) {
          onSegment.accept(segment);
        }
      }
    }
  }

  public static void main(String[] args) {
    String type = args.length > 0 ? args[0] : "silero";
    String input = args.length > 1 ? args[1] : "./lei-jun-test.wav";
    String output = args.length > 2 ? args[2] : "./lei-jun-test-no-silence.wav";
    Vad vad = createVad(type);
    try {
      WaveReader wave = new WaveReader(input);
      int modelSampleRate = vad.getSampleRate();
      List<float[]> segments = new ArrayList<>();
      process(vad, wave, segment -> {
        double start = segment.getStart() / (double) modelSampleRate;
        double duration = segment.getSamples().length / (double) modelSampleRate;
        System.out.printf("%.3f -- %.3f%n", start, start + duration);
        segments.add(segment.getSamples());
      });

      int numSamples = 0;
      for (float[] segment : segments) {
        numSamples += segment.length;
      }
      float[] samples = new float[numSamples];
      int offset = 0;
      for (float[] segment : segments) {
        System.arraycopy(segment, 0, samples, offset, segment.length);
        offset += segment.length;
      }
      if (!WaveWriter.write(output, samples, modelSampleRate)) {
        throw new RuntimeException("Failed to write " + output);
      }
      System.out.printf("Saved to %s%n", output);
    } finally {
      vad.release();
    }
  }
}
