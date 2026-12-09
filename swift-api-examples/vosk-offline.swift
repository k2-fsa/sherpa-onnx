import AVFoundation

extension AudioBuffer {
  func array() -> [Float] {
    return Array(UnsafeBufferPointer(self))
  }
}

extension AVAudioPCMBuffer {
  func array() -> [Float] {
    return self.audioBufferList.pointee.mBuffers.array()
  }
}

func run() {
  let modelDir = "./vosk-model-small-en-us-0.15-onnx-int8"
  let kaldi = sherpaOnnxKaldiModelConfig(modelDir: modelDir)
  let modelConfig = sherpaOnnxOfflineModelConfig(tokens: "", kaldi: kaldi)
  let featConfig = sherpaOnnxFeatureConfig(sampleRate: 16000, featureDim: 80)
  var config = sherpaOnnxOfflineRecognizerConfig(
    featConfig: featConfig,
    modelConfig: modelConfig
  )
  let recognizer = SherpaOnnxOfflineRecognizer(config: &config)

  let filePath = "\(modelDir)/test_wavs/en.wav"
  let audioFile = try! AVAudioFile(forReading: URL(fileURLWithPath: filePath))
  let audioFormat = audioFile.processingFormat
  assert(audioFormat.sampleRate == 16000)
  assert(audioFormat.channelCount == 1)
  assert(audioFormat.commonFormat == AVAudioCommonFormat.pcmFormatFloat32)

  let audioFrameCount = UInt32(audioFile.length)
  let audioBuffer = AVAudioPCMBuffer(
    pcmFormat: audioFormat,
    frameCapacity: audioFrameCount
  )
  try! audioFile.read(into: audioBuffer!)
  let samples = audioBuffer!.array()
  let result = recognizer.decode(samples: samples, sampleRate: Int(audioFormat.sampleRate))
  print("text: \(result.text)")
}

@main
struct App {
  static func main() {
    run()
  }
}
