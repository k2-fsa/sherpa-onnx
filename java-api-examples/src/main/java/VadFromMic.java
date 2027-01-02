// Copyright 2027 Xiaomi Corporation
/*
 * Example: VadFromMic.
 *
 * Starting from the sherpa-onnx repository root, download the required
 * model/input files with these commands:
 *   cd "$(git rev-parse --show-toplevel)"
 *   wget -O java-api-examples/silero_vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
 *   cd "$(git rev-parse --show-toplevel)"
 *   wget -O java-api-examples/ten-vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx
 *   cd "$(git rev-parse --show-toplevel)"
 *   wget -O java-api-examples/fire_red_vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx
 *
 * The Maven, Gradle, and Gradle Kotlin DSL run tasks set the working directory
 * to java-api-examples, where the relative model and input paths resolve.
 * Run from the repository root using one of these three approaches:
 *
 * 1. Maven:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/maven-examples
 *   mvn compile exec:java -Dexample.mainClass=VadFromMic -Dexec.args="silero"
 *
 * 2. Gradle:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-examples
 *   ./gradlew run -PexampleMainClass=VadFromMic --args="silero"
 *
 * 3. Gradle Kotlin DSL:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-kts-examples
 *   ./gradlew run -PexampleMainClass=VadFromMic --args="silero" */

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
