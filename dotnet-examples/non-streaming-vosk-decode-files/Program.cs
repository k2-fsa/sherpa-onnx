// Copyright (c)  2026  Xiaomi Corporation
//
// Download and extract:
// https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
using System.Diagnostics;
using SherpaOnnx;

class NonStreamingVosk
{
  static void Main(string[] args)
  {
    var config = new OfflineRecognizerConfig();
    config.ModelConfig.Kaldi.ModelDir = "./vosk-model-small-en-us-0.15-onnx-int8";
    config.ModelConfig.NumThreads = 1;
    using var recognizer = new OfflineRecognizer(config);

    var stopwatch = Stopwatch.StartNew();
    var waveFilename = "./vosk-model-small-en-us-0.15-onnx-int8/test_wavs/en.wav";
    var reader = new WaveReader(waveFilename);
    using var stream = recognizer.CreateStream();
    stream.AcceptWaveform(reader.SampleRate, reader.Samples);
    recognizer.Decode(stream);
    stopwatch.Stop();

    double audioDuration = reader.Samples.Length / (double)reader.SampleRate;
    double elapsedSeconds = stopwatch.Elapsed.TotalSeconds;
    double rtf = elapsedSeconds / audioDuration;
    Console.WriteLine($"Filename: {waveFilename}");
    Console.WriteLine("Text: {0}", stream.Result.Text);
    Console.WriteLine($"Audio duration: {audioDuration:F3} s");
    Console.WriteLine($"Elapsed seconds: {elapsedSeconds:F3} s");
    Console.WriteLine($"Real time factor (RTF): {elapsedSeconds:F3} / {audioDuration:F3} = {rtf:F3}");
  }
}
