// Copyright (c)  2027  Xiaomi Corporation
package com.k2fsa.sherpa.onnx

// This example removes silence from a wave file with a stream-based VAD.
// Select Silero, TEN, or FireRed VAD with the first argument.
// Download the models and wave file from
// https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
//
// Usage:
//   java -jar test_vad.jar <0|1|2> [wave-file] [output-file]
//
// VAD type: 0 = silero_vad, 1 = ten-vad, 2 = fire_red_vad

fun main(args: Array<String>) {
  require(args.size in 1..3) {
    "Usage: test_vad <0|1|2> [wave-file] [output-file]"
  }

  val vadType = args[0].toIntOrNull()
  require(vadType != null && vadType in 0..2) { "VAD type must be 0, 1, or 2" }

  val waveFilename = args.getOrElse(1) { "./lei-jun-test.wav" }
  val outputFilename = args.getOrElse(2) { "./lei-jun-test-no-silence.wav" }
  val config = getVadModelConfig(vadType) ?: error("Unsupported VAD type: $vadType")
  val vad = Vad(config = config)
  val wave = WaveReader.readWaveFromFile(filename = waveFilename)
  val stream = vad.createStream()
  val sampleRate = vad.getSampleRate()

  println("wave: $waveFilename, sample rate: ${wave.sampleRate}, " +
      "samples: ${wave.samples.size}, model rate: $sampleRate")

  val samplesWithoutSilence = mutableListOf<Float>()
  // The stream accepts arbitrary chunks; here, feed 100 ms chunks.
  val chunkSize = (wave.sampleRate / 10).coerceAtLeast(1)
  var offset = 0
  while (offset < wave.samples.size) {
    val end = minOf(offset + chunkSize, wave.samples.size)
    stream.acceptWaveform(wave.samples.copyOfRange(offset, end), wave.sampleRate)
    offset = end

    processReadySegments(vad, stream) { segment ->
      val start = segment.start.toFloat() / sampleRate
      val duration = segment.samples.size.toFloat() / sampleRate
      println("%.3f -- %.3f".format(start, start + duration))
      samplesWithoutSilence.addAll(segment.samples.toList())
    }
  }

  vad.flush(stream)
  processReadySegments(vad, stream) { segment ->
    samplesWithoutSilence.addAll(segment.samples.toList())
  }

  stream.release()
  vad.release()

  check(samplesWithoutSilence.isNotEmpty()) { "No speech was detected" }
  check(DenoisedAudio(samplesWithoutSilence.toFloatArray(), sampleRate).save(outputFilename)) {
    "Failed to write $outputFilename"
  }
  println("Saved to $outputFilename")
}

private fun processReadySegments(
    vad: Vad,
    stream: OnlineStream,
    onSegment: (SpeechSegment) -> Unit,
) {
  // Flush can queue segments even when no model window is ready.
  while (vad.isReady(stream) || !vad.empty(stream)) {
    if (vad.isReady(stream)) {
      vad.process(stream)
    }
    while (!vad.empty(stream)) {
      val segment = vad.front(stream)
      vad.pop(stream)
      if (segment != null) {
        onSegment(segment)
      }
    }
  }
}
