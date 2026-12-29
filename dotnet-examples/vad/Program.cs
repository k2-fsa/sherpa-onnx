// Copyright (c)  2026  Xiaomi Corporation
// This example runs stream-based Silero, TEN, or FireRed VAD on a WAV file.
using Common;
using SherpaOnnx;

class VadExample
{
  static void Main()
  {
    using var vad = new VoiceActivityDetector(VadModelConfigFactory.FromDownloadedModel(), 60);
    var wave = new WaveReader("./lei-jun-test.wav");
    int sampleRate = vad.SampleRate;

    VadStreamProcessor.Process(vad, wave, segment =>
    {
      double start = segment.Start / (double)sampleRate;
      double duration = segment.Samples.Length / (double)sampleRate;
      Console.WriteLine($"{start:0.00}--{start + duration:0.00}");
    });
  }
}
