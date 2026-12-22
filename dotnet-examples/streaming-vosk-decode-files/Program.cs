// Copyright (c)  2026  Xiaomi Corporation
//
// Download and extract:
// https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
using System.Diagnostics;
using SherpaOnnx;

class StreamingVosk
{
  static void Main(string[] args)
  {
    var config = new OnlineRecognizerConfig();
    config.ModelConfig.Kaldi.ModelDir = "./vosk-model-small-en-us-0.15-onnx-int8";
    config.ModelConfig.NumThreads = 1;
    using var recognizer = new OnlineRecognizer(config);

    var stopwatch = Stopwatch.StartNew();
    var waveFilename = "./vosk-model-small-en-us-0.15-onnx-int8/test_wavs/en.wav";
    var reader = new WaveReader(waveFilename);
    using var stream = recognizer.CreateStream();
    // Simulate streaming with 0.2-second chunks at the input sample rate.
    int chunkSize = Math.Max(1, (int)(reader.SampleRate * 0.2));
    for (int offset = 0; offset < reader.Samples.Length; offset += chunkSize)
    {
      int n = Math.Min(chunkSize, reader.Samples.Length - offset);
      var chunk = new float[n];
      Array.Copy(reader.Samples, offset, chunk, 0, n);
      stream.AcceptWaveform(reader.SampleRate, chunk);
      while (recognizer.IsReady(stream))
      {
        recognizer.Decode(stream);
      }
      Console.WriteLine(recognizer.GetResult(stream).Text);
    }

    // Flush the final chunk without artificial silence padding.
    stream.InputFinished();
    while (recognizer.IsReady(stream))
    {
      recognizer.Decode(stream);
    }
    stopwatch.Stop();

    double audioDuration = reader.Samples.Length / (double)reader.SampleRate;
    double elapsedSeconds = stopwatch.Elapsed.TotalSeconds;
    double rtf = elapsedSeconds / audioDuration;
    Console.WriteLine($"Filename: {waveFilename}");
    Console.WriteLine("Text: {0}", recognizer.GetResult(stream).Text);
    Console.WriteLine($"Audio duration: {audioDuration:F3} s");
    Console.WriteLine($"Elapsed seconds: {elapsedSeconds:F3} s");
    Console.WriteLine($"Real time factor (RTF): {elapsedSeconds:F3} / {audioDuration:F3} = {rtf:F3}");
  }
}
