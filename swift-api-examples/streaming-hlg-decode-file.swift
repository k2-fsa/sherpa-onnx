import Foundation

func run() {
  let filePath =
    "./sherpa-onnx-streaming-zipformer-ctc-small-2024-03-18/test_wavs/8k.wav"
  let model =
    "./sherpa-onnx-streaming-zipformer-ctc-small-2024-03-18/ctc-epoch-30-avg-3-chunk-16-left-128.int8.onnx"
  let tokens = "./sherpa-onnx-streaming-zipformer-ctc-small-2024-03-18/tokens.txt"
  let zipfomer2CtcModelConfig = sherpaOnnxOnlineZipformer2CtcModelConfig(
    model: model
  )

  let modelConfig = sherpaOnnxOnlineModelConfig(
    tokens: tokens,
    zipformer2Ctc: zipfomer2CtcModelConfig
  )

  let featConfig = sherpaOnnxFeatureConfig(
    sampleRate: 16000,
    featureDim: 80
  )

  let ctcFstDecoderConfig = sherpaOnnxOnlineCtcFstDecoderConfig(
    graph: "./sherpa-onnx-streaming-zipformer-ctc-small-2024-03-18/HLG.fst",
    maxActive: 3000
  )

  var config = sherpaOnnxOnlineRecognizerConfig(
    featConfig: featConfig,
    modelConfig: modelConfig,
    ctcFstDecoderConfig: ctcFstDecoderConfig
  )

  let recognizer = SherpaOnnxRecognizer(config: &config)

  let wave = SherpaOnnxWaveWrapper.readWave(filename: filePath)

  let samples = wave.samples
  recognizer.acceptWaveform(samples: samples, sampleRate: wave.sampleRate)

  let tailPadding = [Float](repeating: 0.0, count: 10560)
  recognizer.acceptWaveform(samples: tailPadding, sampleRate: wave.sampleRate)

  recognizer.inputFinished()
  while recognizer.isReady() {
    recognizer.decode()
  }

  let result = recognizer.getResult()
  print("\nresult is:\n\(result.text)")
}

@main
struct App {
  static func main() {
    run()
  }
}
