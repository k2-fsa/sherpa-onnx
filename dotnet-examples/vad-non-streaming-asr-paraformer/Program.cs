// Copyright (c)  2026  Xiaomi Corporation
// This example uses stream-based Silero, TEN, or FireRed VAD with Paraformer ASR.
using Common;
using SherpaOnnx;

class VadNonStreamingAsrParaformer
{
  static void Main(string[] args)
  {
    var config = new OfflineRecognizerConfig();
    config.ModelConfig.Paraformer.Model = "./sherpa-onnx-paraformer-zh-2023-09-14/model.int8.onnx";
    config.ModelConfig.Tokens = "./sherpa-onnx-paraformer-zh-2023-09-14/tokens.txt";
    config.ModelConfig.Debug = 0;

    using var recognizer = new OfflineRecognizer(config);
    using var vad = new VoiceActivityDetector(VadModelConfigFactory.FromDownloadedModel(), 60);
    var wave = new WaveReader("./lei-jun-test.wav");
    int sampleRate = vad.SampleRate;

    VadStreamProcessor.Process(vad, wave, segment =>
    {
      double start = segment.Start / (double)sampleRate;
      double duration = segment.Samples.Length / (double)sampleRate;
      using var stream = recognizer.CreateStream();
      stream.AcceptWaveform(sampleRate, segment.Samples);
      recognizer.Decode(stream);
      string text = stream.Result.Text;
      if (!string.IsNullOrEmpty(text))
      {
        Console.WriteLine($"{start:0.00}--{start + duration:0.00}: {text}");
      }
    });
  }
}
