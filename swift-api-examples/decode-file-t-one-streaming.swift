import Foundation

func run() {
  let filePath = "./sherpa-onnx-streaming-t-one-russian-2025-09-08/0.wav"
  let model =
    "./sherpa-onnx-streaming-t-one-russian-2025-09-08/model.onnx"
  let tokens = "./sherpa-onnx-streaming-t-one-russian-2025-09-08/tokens.txt"

  let toneCtcConfig = sherpaOnnxOnlineToneCtcModelConfig(
    model: model)

  let modelConfig = sherpaOnnxOnlineModelConfig(
    tokens: tokens,
    toneCtc: toneCtcConfig
  )

  let featConfig = sherpaOnnxFeatureConfig(
    sampleRate: 8000,
    featureDim: 80
  )
  var config = sherpaOnnxOnlineRecognizerConfig(
    featConfig: featConfig,  // not used
    modelConfig: modelConfig
  )

  let recognizer = SherpaOnnxRecognizer(config: &config)

  let wave = SherpaOnnxWaveWrapper.readWave(filename: filePath)

  assert(Double(wave.sampleRate) == 8000)

  let samples = wave.samples

  let leftPadding = [Float](repeating: 0.0, count: 2400)
  recognizer.acceptWaveform(samples: leftPadding, sampleRate: wave.sampleRate)

  recognizer.acceptWaveform(samples: samples, sampleRate: wave.sampleRate)

  let tailPadding = [Float](repeating: 0.0, count: 4800)
  recognizer.acceptWaveform(samples: tailPadding, sampleRate: wave.sampleRate)

  recognizer.inputFinished()
  while recognizer.isReady() {
    recognizer.decode()
  }

  let result = recognizer.getResult()
  print("\nresult is:\n\(result.text)")
  print("\nresult is:\n\(result.timestamps)")
}

@main
struct App {
  static func main() {
    run()
  }
}
