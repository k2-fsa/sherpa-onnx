// Copyright (c)  2026  Nirbhay Sirsikar
package com.k2fsa.sherpa.onnx

// This example shows the stream-based VAD API: one detector creates as many
// streams as there are recordings, and each stream keeps its own VAD state.
// Feed a stream with the sample rate of the wave file; the stream resamples
// it to the rate of the model.
//
// It works with silero_vad, ten-vad and fire_red_vad. Please download the
// models and the test wave files from
// https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
//
// Usage:
//   java -jar test_vad_stream.jar <vad-type> <wave-file>
//
// vad-type: 0 = silero_vad, 1 = ten-vad, 2 = fire_red_vad

fun main(args: Array<String>) {
  require(args.size >= 2) {
    "Usage: test_vad_stream <0|1|2> <wave-file>"
  }

  val vadType = args[0].toInt()
  val waveFilename = args[1]

  val vad = Vad(config = getVadModelConfig(vadType)!!)
  val wave = WaveReader.readWaveFromFile(filename = waveFilename)
  val sampleRate = vad.getSampleRate()

  println("wave: $waveFilename, sample rate: ${wave.sampleRate}, " +
      "samples: ${wave.samples.size}, model rate: $sampleRate")

  val stream = vad.createStream()

  var numSegments = 0
  var numSpeechWindows = 0

  // Feed the wave file in 0.1-second chunks at the rate of the file. The
  // chunk size is unrelated to the model window size, which the detector
  // handles for us.
  val chunkSize = (wave.sampleRate / 10).coerceAtLeast(1)
  var start = 0
  while (start < wave.samples.size) {
    val end = minOf(start + chunkSize, wave.samples.size)
    stream.acceptWaveform(wave.samples.copyOfRange(start, end), wave.sampleRate)

    while (vad.isReady(stream)) {
      vad.process(stream)
      if (vad.isSpeechDetected(stream)) {
        numSpeechWindows += 1
      }
      numSegments += drain(vad, stream, sampleRate)
    }
    start = end
  }

  vad.flush(stream)
  numSegments += drain(vad, stream, sampleRate)

  stream.release()
  vad.release()

  println("vad-type: $vadType, speech windows: $numSpeechWindows, " +
      "segments: $numSegments")

  check(numSegments > 0) { "No speech segment was detected" }
}

// Print and count every finished segment of one stream.
private fun drain(vad: Vad, stream: OnlineStream, sampleRate: Int): Int {
  var count = 0
  while (!vad.empty(stream)) {
    val segment = vad.front(stream)
    if (segment != null) {
      count += 1
      val start = segment.start.toFloat() / sampleRate
      val duration = segment.samples.size.toFloat() / sampleRate
      println("%.3f--%.3f: %d samples".format(start, start + duration, segment.samples.size))
    }
    vad.pop(stream)
  }
  return count
}
