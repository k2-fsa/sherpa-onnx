import Foundation

func run() {
  let encoder = "./sherpa-onnx-whisper-tiny/tiny-encoder.int8.onnx"
  let decoder = "./sherpa-onnx-whisper-tiny/tiny-decoder.int8.onnx"

  let whisperConfig = sherpaOnnxSpokenLanguageIdentificationWhisperConfig(
    encoder: encoder,
    decoder: decoder
  )

  var config = sherpaOnnxSpokenLanguageIdentificationConfig(
    whisper: whisperConfig,
    numThreads: 1,
    debug: 1,
    provider: "cpu"
  )
  let filePath = "./sherpa-onnx-whisper-tiny/test_wavs/0.wav"

  let slid = SherpaOnnxSpokenLanguageIdentificationWrapper(config: &config)

  let wave = SherpaOnnxWaveWrapper.readWave(filename: filePath)

  assert(wave.sampleRate == 16000)

  let samples = wave.samples
  let result = slid.decode(samples: samples)

  print("\nDetectedllanguage is:\n\(result.lang)")
}

@main
struct App {
  static func main() {
    run()
  }
}
