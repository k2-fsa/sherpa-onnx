// Copyright 2026 Xiaomi Corporation
/*
 * Example: NonStreamingDecodeFileCohereTranscribe.
 *
 * Starting from the sherpa-onnx repository root, download the required
 * model/input files with these commands:
 *   cd "$(git rev-parse --show-toplevel)"
 *   wget -O java-api-examples/sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
 *   tar -xjf java-api-examples/sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2 -C java-api-examples
 *
 * The Maven, Gradle, and Gradle Kotlin DSL run tasks set the working directory
 * to java-api-examples, where the relative model and input paths resolve.
 * Run from the repository root using one of these three approaches:
 *
 * 1. Maven:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/maven-examples
 *   mvn compile exec:java -Dexample.mainClass=NonStreamingDecodeFileCohereTranscribe
 *
 * 2. Gradle:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-examples
 *   ./gradlew run -PexampleMainClass=NonStreamingDecodeFileCohereTranscribe
 *
 * 3. Gradle Kotlin DSL:
 *   cd "$(git rev-parse --show-toplevel)"
 *   cd java-api-examples/gradle-kts-examples
 *   ./gradlew run -PexampleMainClass=NonStreamingDecodeFileCohereTranscribe */

// This example decodes an audio file with Cohere Transcribe v2 Nano.
// Required model files and Maven/Gradle commands are documented in README.md.
// Model documentation:
// https://k2-fsa.github.io/sherpa/onnx/cohere_transcribe/index.html
//
// v2 supports explicit language codes or "auto" for language detection, and
// transcript modes "verbatim" (default) and "clean". v1 requires an explicit
// language code and does not support transcript modes. usePunct and useItn
// are supported only by v1; do not set them for v2.
import com.k2fsa.sherpa.onnx.*;

public class NonStreamingDecodeFileCohereTranscribe {
  public static void main(String[] args) {
    String modelDir = "./sherpa-onnx-cohere-transcribe-2.0-nano-int8";
    String encoder = modelDir + "/cohere-encoder.int8.onnx";
    String decoder = modelDir + "/cohere-decoder.int8.onnx";
    String tokens = modelDir + "/tokens.txt";

    String waveFilename = modelDir + "/test_wavs/en_us-1671__row_000110.wav";

    WaveReader reader = new WaveReader(waveFilename);

    OfflineCohereTranscribeModelConfig cohereTranscribe =
        OfflineCohereTranscribeModelConfig.builder()
            .setEncoder(encoder)
            .setDecoder(decoder)
            .build();

    OfflineModelConfig modelConfig =
        OfflineModelConfig.builder()
            .setCohereTranscribe(cohereTranscribe)
            .setTokens(tokens)
            .setNumThreads(2)
            .setDebug(true)
            .build();

    OfflineRecognizerConfig config =
        OfflineRecognizerConfig.builder()
            .setOfflineModelConfig(modelConfig)
            .setDecodingMethod("greedy_search")
            .build();

    OfflineRecognizer recognizer = new OfflineRecognizer(config);
    OfflineStream stream = recognizer.createStream();
    stream.setOption("language", "en");
    // For v2, replace "en" above with "auto" to detect the spoken language:
    // stream.setOption("language", "auto");
    // v1 requires an explicit language code such as "en" or "zh".

    // For v2, uncomment this line to remove fillers and repetitions.
    // The default mode is "verbatim", preserving fillers and repetitions.
    // stream.setOption("transcript_mode", "clean");

    stream.acceptWaveform(reader.getSamples(), reader.getSampleRate());

    long start = System.currentTimeMillis();
    recognizer.decode(stream);
    long stop = System.currentTimeMillis();

    String text = recognizer.getResult(stream).getText();

    float timeElapsedSeconds = (stop - start) / 1000.0f;
    float audioDuration = reader.getSamples().length / (float) reader.getSampleRate();
    float realTimeFactor = timeElapsedSeconds / audioDuration;

    System.out.printf("filename:%s\nresult:%s\n", waveFilename, text);
    System.out.printf("-- elapsed : %.3f seconds\n", timeElapsedSeconds);
    System.out.printf("-- audio duration: %.3f seconds\n", audioDuration);
    System.out.printf("-- real-time factor (RTF): %.3f\n", realTimeFactor);

    stream.release();
    recognizer.release();
  }
}
