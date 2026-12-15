import Foundation

func run() {
  let modelDir = "./vosk-model-small-en-us-0.15-onnx-int8"
  let kaldi = sherpaOnnxKaldiModelConfig(modelDir: modelDir)
  let modelConfig = sherpaOnnxOfflineModelConfig(tokens: "", kaldi: kaldi)
  var config = sherpaOnnxOfflineRecognizerConfig(
    featConfig: sherpaOnnxFeatureConfig(),
    modelConfig: modelConfig
  )
  let recognizer = SherpaOnnxOfflineRecognizer(config: &config)

  let filePath = "\(modelDir)/test_wavs/en.wav"
  let wave = SherpaOnnxWaveWrapper.readWave(filename: filePath)

  let samples = wave.samples
  let result = recognizer.decode(samples: samples, sampleRate: wave.sampleRate)
  print("text: \(result.text)")
}

@main
struct App {
  static func main() {
    run()
  }
}
