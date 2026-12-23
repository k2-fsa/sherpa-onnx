// Copyright (c)  2026  TranHoaiPhu
//
// This file shows how to use a piper VITS Vietnamese TTS model
// with lexicon-based phonemization and Vietnamese text normalization FST.
package com.k2fsa.sherpa.onnx

fun main() {
  testVitsPiperViLexicon()
}

fun testVitsPiperViLexicon() {
  // Please visit
  // https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models
  // to download model, lexicon, and text normalization files.
  val config = OfflineTtsConfig(
    model = OfflineTtsModelConfig(
      vits = OfflineTtsVitsModelConfig(
        model = "./vits-piper-vi_VN-vais1000-medium/vi_VN-vais1000-medium.onnx",
        tokens = "./vits-piper-vi_VN-vais1000-medium/tokens.txt",
        lexicon = "./lexicon-vi.txt",
      ),
      numThreads = 1,
      debug = true,
    ),
    ruleFsts = "./vietnamese-tn/vietnamese_tn.fst",
  )
  val tts = OfflineTts(config = config)
  try {
    val text =
      "Xin chào các bạn. Hôm nay là ngày 20/11/2026, cuộc họp bắt đầu lúc 9h30 tại Hà Nội." +
        " Giá vé là 150.000đ, giảm 15% so với năm ngoái."
    val genConfig = GenerationConfig(
      sid = 0,
      speed = 1.0f,
      silenceScale = config.silenceScale,
    )
    val audio = tts.generateWithConfigAndCallback(
      text = text,
      config = genConfig,
      callback = ::callback,
    )
    if (audio.samples.isEmpty() || audio.sampleRate <= 0) {
      throw RuntimeException("Failed to generate audio")
    }
    val waveFilename = "test-piper-vi-lexicon.wav"
    if (!audio.save(filename = waveFilename)) {
      throw RuntimeException("Failed to save $waveFilename")
    }
    println("Saved to $waveFilename")
  } finally {
    tts.release()
  }
}

fun callback(samples: FloatArray): Int {
  println("callback got called with ${samples.size} samples")

  // 1 means to continue
  // 0 means to stop
  return 1
}
