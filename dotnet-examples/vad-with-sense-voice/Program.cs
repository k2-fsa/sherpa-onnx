// Copyright (c)  2026  Xiaomi Corporation
// This example runs stream-based Silero, TEN, or FireRed VAD with SenseVoice.
using Common;
using SherpaOnnx;

class VadWithSenseVoice
{
  static void Main()
  {
    var config = new OfflineRecognizerConfig();
    config.ModelConfig.SenseVoice.Model = "./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/model.int8.onnx";
    config.ModelConfig.SenseVoice.Language = "auto";
    config.ModelConfig.SenseVoice.UseInverseTextNormalization = 1;
    config.ModelConfig.Tokens = "./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/tokens.txt";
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
