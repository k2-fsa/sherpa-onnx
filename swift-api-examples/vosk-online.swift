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
  var config = sherpaOnnxOnlineRecognizerConfig(
    featConfig: sherpaOnnxFeatureConfig(),
    modelConfig: modelConfig
  )
  let recognizer = SherpaOnnxRecognizer(config: &config)

  let filePath = "\(modelDir)/test_wavs/en.wav"
  let audioFile = try! AVAudioFile(forReading: URL(fileURLWithPath: filePath))
  let audioFormat = audioFile.processingFormat
  assert(audioFormat.channelCount == 1)
  assert(audioFormat.commonFormat == AVAudioCommonFormat.pcmFormatFloat32)

  let audioFrameCount = UInt32(audioFile.length)
  let audioBuffer = AVAudioPCMBuffer(
    pcmFormat: audioFormat,
    frameCapacity: audioFrameCount
  )
  try! audioFile.read(into: audioBuffer!)
  let samples = audioBuffer!.array()

  let sampleRate = Int(audioFormat.sampleRate)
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
