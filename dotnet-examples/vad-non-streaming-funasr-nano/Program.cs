// Copyright (c)  2026  Xiaomi Corporation
// This example uses stream-based Silero, TEN, or FireRed VAD with FunASR Nano.
using Common;
using SherpaOnnx;

class VadNonStreamingFunAsrNano
{
  static void Main(string[] args)
  {
    var config = new OfflineRecognizerConfig();
    config.ModelConfig.FunAsrNano.EncoderAdaptor = "./sherpa-onnx-funasr-nano-int8-2025-12-30/encoder_adaptor.int8.onnx";
    config.ModelConfig.FunAsrNano.LLM = "./sherpa-onnx-funasr-nano-int8-2025-12-30/llm.int8.onnx";
    config.ModelConfig.FunAsrNano.Embedding = "./sherpa-onnx-funasr-nano-int8-2025-12-30/embedding.int8.onnx";
    config.ModelConfig.FunAsrNano.Tokenizer = "./sherpa-onnx-funasr-nano-int8-2025-12-30/Qwen3-0.6B";
    config.ModelConfig.Tokens = "";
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
