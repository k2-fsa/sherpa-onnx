// Copyright (c)  2026  Xiaomi Corporation
package com.k2fsa.sherpa.onnx

// This example shows how to use the FireRed VAD model to split a wave file
// into speech segments. It does not use any ASR model.
//
// Please download ./fire_red_vad.onnx and a test wave file from
// https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
//
// Usage:
//   java -jar test_vad_fire_red.jar [fire_red_vad.onnx] [Obama.wav]

fun main(args: Array<String>) {
  val model = if (args.isNotEmpty()) args[0] else "./fire_red_vad.onnx"
  val waveFilename = if (args.size > 1) args[1] else "./Obama.wav"

  // FireRed VAD has no configurable window size. The detector splits the
  // incoming waveform into model windows internally.
  val config = VadModelConfig(
      fireRedVadModelConfig = FireRedVadModelConfig(
          model = model,
          threshold = 0.5F,
          minSilenceDuration = 0.25F,
          minSpeechDuration = 0.25F,
          maxSpeechDuration = 20.0F,
      ),
      sampleRate = 16000,
      numThreads = 1,
      provider = "cpu",
      debug = true,
  )

  val vad = Vad(config = config)

  val wave = WaveReader.readWaveFromFile(filename = waveFilename)

  // The samples-only VAD API has no sample rate argument, so the detector
  // assumes the model rate. Resample anything else before feeding it here.
  require(wave.sampleRate == 16000) {
    "Expected a 16 kHz wave file, got ${wave.sampleRate} Hz"
  }
  println("wave: $waveFilename, sample rate: ${wave.sampleRate}, " +
      "samples: ${wave.samples.size}")

  // Feed the wave file in 0.2-second chunks. The chunk size is unrelated to
  // the model window size, which the detector handles for us.
  val chunkSize = (wave.sampleRate / 5).coerceAtLeast(1)
  var start = 0
  while (start < wave.samples.size) {
    val end = minOf(start + chunkSize, wave.samples.size)
    vad.acceptWaveform(wave.samples.copyOfRange(start, end))
    while (!vad.empty()) {
      printSegment(vad.front(), wave.sampleRate)
      vad.pop()
    }
    start = end
  }

  vad.flush()
  while (!vad.empty()) {
    printSegment(vad.front(), wave.sampleRate)
    vad.pop()
  }

  vad.release()
}

private fun printSegment(segment: SpeechSegment, sampleRate: Int) {
  val startTime = segment.start.toFloat() / sampleRate
  val duration = segment.samples.size.toFloat() / sampleRate
  println("%.3f--%.3f: %d samples".format(startTime, startTime + duration, segment.samples.size))
}
