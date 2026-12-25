// Copyright (c)  2026  Xiaomi Corporation
// This example uses stream-based Silero, TEN, or FireRed VAD with Qwen3 ASR.
using Common;
using SherpaOnnx;

class VadNonStreamingQwen3Asr
{
  static void Main(string[] args)
  {
    var config = new OfflineRecognizerConfig();
    config.ModelConfig.Qwen3Asr.ConvFrontend = "./sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/conv_frontend.onnx";
    config.ModelConfig.Qwen3Asr.Encoder = "./sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/encoder.int8.onnx";
    config.ModelConfig.Qwen3Asr.Decoder = "./sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/decoder.int8.onnx";
    config.ModelConfig.Qwen3Asr.Tokenizer = "./sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/tokenizer";
    config.ModelConfig.Qwen3Asr.Hotwords = "";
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
