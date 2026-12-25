// Copyright (c)  2026  Xiaomi Corporation
//
// Shared VAD configuration used by the file-based .NET examples. Download one
// of the model files named below into the example's working directory before
// running an example.
using System;
using System.IO;
using SherpaOnnx;

namespace Common;

public static class VadModelConfigFactory
{
  /// <summary>
  /// Creates a configuration for the first downloaded VAD model found.
  /// </summary>
  /// <remarks>
  /// The selection order is Silero, TEN, then FireRed. The examples use the
  /// same binding defaults for all three models: threshold 0.5, minimum silence
  /// duration 0.5 seconds, minimum speech duration 0.25 seconds, and maximum
  /// speech duration 5 seconds. The VAD model's loaded sample rate is not set
  /// here; it is obtained from <see cref="VoiceActivityDetector.SampleRate" />
  /// after the detector is created. Model window sizes are also left at their
  /// binding defaults because stream processing handles model windows.
  /// </remarks>
  /// <returns>A configuration for the selected downloaded model.</returns>
  /// <exception cref="FileNotFoundException">
  /// Thrown when none of the supported model files is present.
  /// </exception>
  public static VadModelConfig FromDownloadedModel()
  {
    var config = new VadModelConfig();
    config.Debug = 0;

    if (File.Exists("./silero_vad.onnx"))
    {
      Console.WriteLine("Use Silero VAD");
      config.SileroVad.Model = "./silero_vad.onnx";
    }
    else if (File.Exists("./ten-vad.onnx"))
    {
      Console.WriteLine("Use TEN VAD");
      config.TenVad.Model = "./ten-vad.onnx";
    }
    else if (File.Exists("./fire_red_vad.onnx"))
    {
      Console.WriteLine("Use FireRed VAD");
      config.FireRedVad.Model = "./fire_red_vad.onnx";
    }
    else
    {
      throw new FileNotFoundException(
          "Download silero_vad.onnx, ten-vad.onnx, or fire_red_vad.onnx first.");
    }

    return config;
  }
}
