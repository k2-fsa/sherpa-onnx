// Copyright 2026 Xiaomi Corporation

// Download and extract the exported Vosk ONNX model:
// https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
import com.k2fsa.sherpa.onnx.*;

public class NonStreamingDecodeFileVosk {
  public static void main(String[] args) {
    String modelDir = "./vosk-model-small-en-us-0.15-onnx-int8";
    String waveFilename = modelDir + "/test_wavs/en.wav";

    KaldiModelConfig kaldi = KaldiModelConfig.builder().setModelDir(modelDir).build();
    OfflineModelConfig modelConfig =
        OfflineModelConfig.builder().setKaldi(kaldi).setNumThreads(1).setDebug(false).build();
    OfflineRecognizerConfig config =
        OfflineRecognizerConfig.builder()
            .setOfflineModelConfig(modelConfig)
            .build();

    OfflineRecognizer recognizer = new OfflineRecognizer(config);
    // Exclude model loading; time one pass including audio loading and decoding.
    long startTime = System.nanoTime();
    WaveReader reader = new WaveReader(waveFilename);
    OfflineStream stream = recognizer.createStream();
    stream.acceptWaveform(reader.getSamples(), reader.getSampleRate());
    recognizer.decode(stream);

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
