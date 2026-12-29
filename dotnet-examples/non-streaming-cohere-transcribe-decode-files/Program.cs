// Copyright (c)  2026  Xiaomi Corporation
//
// This file shows how to use Cohere Transcribe v2 Nano for speech recognition.
// Run ./run.sh to download the model and run this example.
// Model documentation:
// https://k2-fsa.github.io/sherpa/onnx/cohere_transcribe/index.html
//
// v2 supports explicit language codes or "auto" for language detection, and
// transcript modes "verbatim" (default) and "clean". v1 requires an explicit
// language code and does not support transcript modes. UsePunct and UseItn are
// supported only by v1; do not set them for v2.
using SherpaOnnx;

class NonStreamingCohereTranscribe
{
  static void Main(string[] args)
  {
    var config = new OfflineRecognizerConfig();
    config.ModelConfig.CohereTranscribe.Encoder = "./sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-encoder.int8.onnx";
    config.ModelConfig.CohereTranscribe.Decoder = "./sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-decoder.int8.onnx";
    config.ModelConfig.Tokens = "./sherpa-onnx-cohere-transcribe-2.0-nano-int8/tokens.txt";
    config.ModelConfig.Debug = 1;
    var recognizer = new OfflineRecognizer(config);

    var testWaveFilename = "./sherpa-onnx-cohere-transcribe-2.0-nano-int8/test_wavs/en_us-1671__row_000110.wav";
    var reader = new WaveReader(testWaveFilename);
    var stream = recognizer.CreateStream();
    stream.SetOption("language", "en");
    // For v2, replace "en" above with "auto" to detect the spoken language:
    // stream.SetOption("language", "auto");
    // v1 requires an explicit language code such as "en" or "zh".

    // For v2, uncomment this line to remove fillers and repetitions.
    // The default mode is "verbatim", preserving fillers and repetitions.
    // stream.SetOption("transcript_mode", "clean");

    stream.AcceptWaveform(reader.SampleRate, reader.Samples);
    recognizer.Decode(stream);
    var text = stream.Result.Text;
    Console.WriteLine("Text: {0}", text);
  }
}
