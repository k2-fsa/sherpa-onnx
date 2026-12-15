import Foundation

func run() {
  var recognizer: SherpaOnnxOfflineRecognizer
  let model = "./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/model.int8.onnx"
  let tokens = "./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/tokens.txt"
  let senseVoiceConfig = sherpaOnnxOfflineSenseVoiceModelConfig(
    model: model,
    useInverseTextNormalization: true
  )

  let modelConfig = sherpaOnnxOfflineModelConfig(
    tokens: tokens,
    debug: 0,
    senseVoice: senseVoiceConfig
  )

  let featConfig = sherpaOnnxFeatureConfig(
    sampleRate: 16000,
    featureDim: 80
  )

  let hrConfig = sherpaOnnxHomophoneReplacerConfig(
    lexicon: "./lexicon.txt",
    ruleFsts: "./replace.fst"
  )
  var config = sherpaOnnxOfflineRecognizerConfig(
    featConfig: featConfig,
    modelConfig: modelConfig,
    hr: hrConfig
  )

  recognizer = SherpaOnnxOfflineRecognizer(config: &config)

  let filePath = "./test-hr.wav"
  let wave = SherpaOnnxWaveWrapper.readWave(filename: filePath)

  let samples = wave.samples
  let result = recognizer.decode(samples: samples, sampleRate: wave.sampleRate)
  print("\nresult is:\n\(result.text)")
  if result.timestamps.count != 0 {
    print("\ntimestamps is:\n\(result.timestamps)")
  }

}

@main
struct App {
  static func main() {
    run()
  }
}
