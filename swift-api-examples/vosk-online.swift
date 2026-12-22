import Foundation

func run() {
  let modelDir = "./vosk-model-small-en-us-0.15-onnx-int8"
  let kaldi = sherpaOnnxKaldiModelConfig(modelDir: modelDir)
  let modelConfig = sherpaOnnxOnlineModelConfig(tokens: "", kaldi: kaldi)
  var config = sherpaOnnxOnlineRecognizerConfig(
    featConfig: sherpaOnnxFeatureConfig(),
    modelConfig: modelConfig
  )
  let recognizer = SherpaOnnxRecognizer(config: &config)

  let filePath = "\(modelDir)/test_wavs/en.wav"
  let wave = SherpaOnnxWaveWrapper.readWave(filename: filePath)

  let samples = wave.samples

  let sampleRate = wave.sampleRate
  let samplesPerChunk = sampleRate / 5
  var start = 0
  while start < samples.count {
    let end = min(start + samplesPerChunk, samples.count)
    recognizer.acceptWaveform(samples: Array(samples[start..<end]), sampleRate: sampleRate)
    while recognizer.isReady() {
      recognizer.decode()
    }
    start = end
  }

  recognizer.inputFinished()
  while recognizer.isReady() {
    recognizer.decode()
  }
  print("text: \(recognizer.getResult().text)")
}

@main
struct App {
  static func main() {
    run()
  }
}
