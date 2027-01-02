// Copyright (c)  2026  Nirbhay Sirsikar
package com.k2fsa.sherpa.onnx

// This example shows the stream-based VAD API together with a non-streaming
// ASR model: every stream is fed with the rate of its wave file, and each
// detected segment is decoded by the ASR model.
//
// It works with silero_vad, ten-vad and fire_red_vad. Please download the
// models and the test wave files from
// https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
//
// Usage:
//   java -jar test_vad_asr.jar <vad-type> <asr-type> <wave-file>
//
// vad-type: 0 = silero_vad, 1 = ten-vad, 2 = fire_red_vad
// asr-type: whisper (tiny.en) or sensevoice

fun main(args: Array<String>) {
  require(args.size >= 3) {
    "Usage: test_vad_asr <0|1|2> <whisper|sensevoice> <wave-file>"
  }

  val vadType = args[0].toInt()
  val asrType = args[1]
  val waveFilename = args[2]

  val vad = Vad(config = getVadModelConfig(vadType)!!)
  val recognizer = createOfflineRecognizer(asrType)
  val wave = WaveReader.readWaveFromFile(filename = waveFilename)
  val sampleRate = vad.getSampleRate()

  println("wave: $waveFilename, sample rate: ${wave.sampleRate}, " +
      "samples: ${wave.samples.size}, model rate: $sampleRate")

  val stream = vad.createStream()

  var numSegments = 0
  var numDecoded = 0

  fun decode(segment: SpeechSegment) {
    numSegments += 1
    val start = segment.start.toFloat() / sampleRate
    val duration = segment.samples.size.toFloat() / sampleRate

    val asrStream = recognizer.createStream()
    val text = try {
      asrStream.acceptWaveform(segment.samples, sampleRate = sampleRate)
      recognizer.decode(asrStream)
      recognizer.getResult(asrStream).text
    } finally {
      asrStream.release()
    }

    if (text.isNotEmpty()) {
      numDecoded += 1
      println("%.3f -- %.3f: %s".format(start, start + duration, text))
    }
  }

  // The stream accepts arbitrary chunks; here, feed 100 ms chunks.
  val chunkSize = (wave.sampleRate / 10).coerceAtLeast(1)
  var start = 0
  while (start < wave.samples.size) {
    val end = minOf(start + chunkSize, wave.samples.size)
    stream.acceptWaveform(wave.samples.copyOfRange(start, end), wave.sampleRate)

    processReadySegments(vad, stream, ::decode)
    start = end
  }

  vad.flush(stream)
  processReadySegments(vad, stream, ::decode)

  stream.release()
  vad.release()
  recognizer.release()

  println("vad-type: $vadType, asr-type: $asrType, " +
      "segments: $numSegments, decoded: $numDecoded")

  check(numSegments > 0) { "No speech segment was detected" }
  check(numDecoded > 0) { "No speech segment was recognized" }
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

private fun createOfflineRecognizer(type: String): OfflineRecognizer {
  val modelConfig = when (type) {
    "whisper" -> OfflineModelConfig(
        whisper = OfflineWhisperModelConfig(
            encoder = "./sherpa-onnx-whisper-tiny.en/tiny.en-encoder.int8.onnx",
            decoder = "./sherpa-onnx-whisper-tiny.en/tiny.en-decoder.int8.onnx",
            language = "en",
            task = "transcribe",
        ),
        tokens = "./sherpa-onnx-whisper-tiny.en/tiny.en-tokens.txt",
        numThreads = 1,
        debug = true,
        provider = "cpu",
    )

    "sensevoice" -> OfflineModelConfig(
        senseVoice = OfflineSenseVoiceModelConfig(
            model = "./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/model.int8.onnx",
        ),
        tokens = "./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/tokens.txt",
        numThreads = 1,
        debug = true,
        provider = "cpu",
    )

    else -> error("Unsupported asr type: $type")
  }

  val config = OfflineRecognizerConfig(
      featConfig = getFeatureConfig(sampleRate = 16000, featureDim = 80),
      modelConfig = modelConfig,
      decodingMethod = "greedy_search",
  )

  return OfflineRecognizer(config = config)
}
