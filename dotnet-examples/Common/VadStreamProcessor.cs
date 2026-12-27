// Copyright (c)  2026  Xiaomi Corporation
//
// Shared stream-processing loop for the file-based .NET VAD examples.
using System;
using SherpaOnnx;

namespace Common;

public static class VadStreamProcessor
{
  /// <summary>
  /// Feeds a WAV file to a VAD stream and invokes a callback for each segment.
  /// </summary>
  /// <remarks>
  /// Audio is sent in 0.2-second chunks based on the WAV file sample rate. The
  /// loop also sends the final shorter chunk when the file length is not an
  /// exact multiple of the chunk size. After every input chunk, all ready VAD
  /// windows are processed and the completed segment queue is drained before
  /// the next chunk is accepted. Flushing finalizes the remaining input, and
  /// the queue is drained once more afterward. Each <see cref="SpeechSegment"/>
  /// passed to <paramref name="onSegment"/> is an independent copy and may be
  /// consumed after this method returns.
  /// </remarks>
  /// <param name="vad">The detector that owns the created stream.</param>
  /// <param name="wave">The mono, 16-bit WAV file to process.</param>
  /// <param name="onSegment">Callback invoked once for every completed segment.</param>
  /// <exception cref="ArgumentNullException">
  /// Thrown by the runtime when a required argument is null.
  /// </exception>
  public static void Process(
      VoiceActivityDetector vad, WaveReader wave, Action<SpeechSegment> onSegment)
  {
    using var stream = vad.CreateStream();
    int chunkSize = Math.Max(1, (int)(wave.SampleRate * 0.2));

    for (int start = 0; start < wave.Samples.Length; start += chunkSize)
    {
      int count = Math.Min(chunkSize, wave.Samples.Length - start);
      var samples = new float[count];
      Array.Copy(wave.Samples, start, samples, 0, count);
      stream.AcceptWaveform(wave.SampleRate, samples);

      while (vad.IsReady(stream))
      {
        vad.Process(stream);

        while (!vad.IsEmpty(stream))
        {
          onSegment(vad.Front(stream));
          vad.Pop(stream);
        }
      }
    }

    vad.Flush(stream);

    while (!vad.IsEmpty(stream))
    {
      onSegment(vad.Front(stream));
      vad.Pop(stream);
    }
  }
}
