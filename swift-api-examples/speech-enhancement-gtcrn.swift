import Foundation

func run() {
  let model = "./gtcrn_simple.onnx"
  // Please refer to
  // https://github.com/k2-fsa/sherpa-onnx/releases/tag/speech-enhancement-models
  // to download files used in this script
  var config = sherpaOnnxOfflineSpeechDenoiserConfig(
    model: sherpaOnnxOfflineSpeechDenoiserModelConfig(
      gtcrn: sherpaOnnxOfflineSpeechDenoiserGtcrnModelConfig(model: model))
  )

  let sd = SherpaOnnxOfflineSpeechDenoiserWrapper(config: &config)

  let wave = SherpaOnnxWaveWrapper.readWave(filename: "./inp_16k.wav")

  assert(wave.sampleRate == 16000)

  let samples = wave.samples
  let audio = sd.run(samples: samples, sampleRate: wave.sampleRate)

  let filename = "enhanced.wav"
  let ok = audio.save(filename: filename)
  if ok == 1 {
    print("\nSaved to:\(filename)")
  } else {
    print("Failed to save to \(filename)")
  }
}

@main
struct App {
  static func main() {
    run()
  }
}
