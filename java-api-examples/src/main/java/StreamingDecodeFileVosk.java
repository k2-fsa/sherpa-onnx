// Copyright 2026 Xiaomi Corporation
/*
 * Example: StreamingDecodeFileVosk.
 *
 * Starting from the sherpa-onnx repository root, download the required
 * model/input files with these commands:
 *   cd "$(git rev-parse --show-toplevel)"
 *   wget -O java-api-examples/vosk-model-small-en-us-0.15-onnx-int8.zip https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
 *   unzip -o java-api-examples/vosk-model-small-en-us-0.15-onnx-int8.zip -d java-api-examples
 *
 * The Maven, Gradle, and Gradle Kotlin DSL run tasks set the working directory
 * to java-api-examples, where the relative model and input paths resolve.
 * Run from the repository root using one of these three approaches:
 *
 * 1. Maven:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/maven-examples
 *   mvn compile exec:java -Dexample.mainClass=StreamingDecodeFileVosk
 *
 * 2. Gradle:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-examples
 *   ./gradlew run -PexampleMainClass=StreamingDecodeFileVosk
 *
 * 3. Gradle Kotlin DSL:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-kts-examples
 *   ./gradlew run -PexampleMainClass=StreamingDecodeFileVosk */

// Download and extract the exported Vosk ONNX model:
// https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
import com.k2fsa.sherpa.onnx.*;
import java.util.Arrays;

public class StreamingDecodeFileVosk {
  public static void main(String[] args) {
    String modelDir = "./vosk-model-small-en-us-0.15-onnx-int8";
    String waveFilename = modelDir + "/test_wavs/en.wav";

    KaldiModelConfig kaldi = KaldiModelConfig.builder().setModelDir(modelDir).build();
    OnlineModelConfig modelConfig =
        OnlineModelConfig.builder().setKaldi(kaldi).setNumThreads(1).setDebug(false).build();
    OnlineRecognizerConfig config =
        OnlineRecognizerConfig.builder()
            .setOnlineModelConfig(modelConfig)
            .build();

    OnlineRecognizer recognizer = new OnlineRecognizer(config);
    // Exclude model loading; time one pass including audio loading and decoding.
    long startTime = System.nanoTime();
    WaveReader reader = new WaveReader(waveFilename);
    OnlineStream stream = recognizer.createStream();
    float[] samples = reader.getSamples();
    // Simulate streaming with 0.2-second chunks at the input sample rate.
    int chunkSize = Math.max(1, (int) (reader.getSampleRate() * 0.2));
    for (int offset = 0; offset < samples.length; offset += chunkSize) {
      float[] chunk =
          Arrays.copyOfRange(samples, offset, Math.min(offset + chunkSize, samples.length));
      stream.acceptWaveform(chunk, reader.getSampleRate());
      while (recognizer.isReady(stream)) {
        recognizer.decode(stream);
      }
      System.out.println(recognizer.getResult(stream).getText());
    }

    // Flush the final chunk without artificial silence padding.
    stream.inputFinished();
    while (recognizer.isReady(stream)) {
      recognizer.decode(stream);
    }

    double elapsedSeconds = (System.nanoTime() - startTime) / 1e9;
    double audioDuration = reader.getSamples().length / (double) reader.getSampleRate();
    double rtf = elapsedSeconds / audioDuration;

    System.out.printf(
        "filename:%s\nresult:%s\n", waveFilename, recognizer.getResult(stream).getText());
    System.out.printf("Audio duration: %.3f s\n", audioDuration);
    System.out.printf("Elapsed seconds: %.3f s\n", elapsedSeconds);
    System.out.printf("Real time factor (RTF): %.3f / %.3f = %.3f\n",
        elapsedSeconds, audioDuration, rtf);
    stream.release();
    recognizer.release();
  }
}
