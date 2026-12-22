import Foundation

func run() {
  let model = "./dpdfnet_baseline.onnx"
  // Please refer to
  // https://github.com/k2-fsa/sherpa-onnx/releases/tag/speech-enhancement-models
  // to download files used in this script
  // Use dpdfnet_baseline.onnx, dpdfnet2.onnx, dpdfnet4.onnx, or dpdfnet8.onnx
  // for 16 kHz downstream ASR or speech recognition.
  // Use dpdfnet2_48khz_hr.onnx for 48 kHz enhancement output.
  var config = sherpaOnnxOfflineSpeechDenoiserConfig(
    model: sherpaOnnxOfflineSpeechDenoiserModelConfig(
      dpdfnet: sherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig(
        model: model,
        attenuationLimitDb: 12.0))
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
