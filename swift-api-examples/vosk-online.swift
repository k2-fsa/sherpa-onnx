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
  let modelConfig = sherpaOnnxOnlineModelConfig(tokens: "", kaldi: kaldi)
  let featConfig = sherpaOnnxFeatureConfig(sampleRate: 16000, featureDim: 80)
  var config = sherpaOnnxOnlineRecognizerConfig(
    featConfig: featConfig,
    modelConfig: modelConfig,
    enableEndpoint: true
  )
  let recognizer = SherpaOnnxRecognizer(config: &config)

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

  let samplesPerChunk = 3200
  var start = 0
  while start < samples.count {
    let end = min(start + samplesPerChunk, samples.count)
    recognizer.acceptWaveform(samples: Array(samples[start..<end]), sampleRate: 16000)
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
