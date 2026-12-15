import Foundation

func run() {
  let model = "./dpdfnet_baseline.onnx"
  // Please refer to
  // https://github.com/k2-fsa/sherpa-onnx/releases/tag/speech-enhancement-models
  // to download files used in this script
  var config = sherpaOnnxOnlineSpeechDenoiserConfig(
    model: sherpaOnnxOfflineSpeechDenoiserModelConfig(
      dpdfnet: sherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig(model: model))
  )

  let sd = SherpaOnnxOnlineSpeechDenoiserWrapper(config: &config)

  let wave = SherpaOnnxWaveWrapper.readWave(filename: "./inp_16k.wav")

  assert(wave.sampleRate == 16000)

  let samples = wave.samples

  var enhanced: [Float] = []
  let frameShift = sd.frameShiftInSamples

  var start = 0
  while start < samples.count {
    let end = min(start + frameShift, samples.count)
    let audio = sd.run(samples: Array(samples[start..<end]), sampleRate: wave.sampleRate)
    enhanced.append(contentsOf: audio.samples)
    start = end
  }

  enhanced.append(contentsOf: sd.flush().samples)

  let filename = "enhanced-online-dpdfnet.wav"
  _ = enhanced.withUnsafeBufferPointer { p in
    SherpaOnnxWriteWave(
      p.baseAddress,
      Int32(enhanced.count),
      Int32(sd.sampleRate),
      toCPointer(filename))
  }
  print("\nSaved to:\(filename)")
}

@main
struct App {
  static func main() {
    run()
  }
}
