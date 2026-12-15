/*
This file shows how to use Swift API to generate subtitles.

You can use the files from
https://huggingface.co/csukuangfj/vad/tree/main
for testing.

For instance, to generate subtitles for Obama.mov, please first
use

ffmpeg -i ./Obama.mov -acodec pcm_s16le -ac 1 -ar 16000 Obama.wav

to extract the audio part from the video.

This file supports only processing WAV sound files, so you have to first
extract audios from videos.

Please see
./run-generate-subtitles.sh
for usages.
*/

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

extension TimeInterval {
  var hourMinuteSecondMS: String {
    String(format: "%d:%02d:%02d,%03d", hour, minute, second, millisecond)
  }

  var hour: Int {
    Int((self / 3600).truncatingRemainder(dividingBy: 3600))
  }
  var minute: Int {
    Int((self / 60).truncatingRemainder(dividingBy: 60))
  }
  var second: Int {
    Int(truncatingRemainder(dividingBy: 60))
  }
  var millisecond: Int {
    Int((self * 1000).truncatingRemainder(dividingBy: 1000))
  }
}

extension String {
  var fileURL: URL {
    return URL(fileURLWithPath: self)
  }
  var pathExtension: String {
    return fileURL.pathExtension
  }
  var lastPathComponent: String {
    return fileURL.lastPathComponent
  }
  var stringByDeletingPathExtension: String {
    return fileURL.deletingPathExtension().path
  }
}

class SpeechSegment: CustomStringConvertible {

  let start: Double
  let end: Double
  let text: String

  init(start: Double, duration: Double, text: String) {
    self.start = start
    self.end = start + duration
    self.text = text
  }
  public var description: String {
    var s: String
    s = TimeInterval(self.start).hourMinuteSecondMS
    s += " --> "
    s += TimeInterval(self.end).hourMinuteSecondMS
    s += "\n"
    s += self.text

    return s
  }
}

func run() {
  guard CommandLine.arguments.count > 2 else {
    print("Usage: generate-subtitles <model-type> <audio.wav>")
    print("Supported model types: whisper, paraformer, sense_voice")
    return
  }

  var recognizer: SherpaOnnxOfflineRecognizer
  var modelConfig: SherpaOnnxOfflineModelConfig
  let modelType = CommandLine.arguments[1]
  let filePath = CommandLine.arguments[2]
  // please go to https://huggingface.co/csukuangfj/vad
  // to download the above two files

  if modelType == "whisper" {
    // for English
    let encoder = "./sherpa-onnx-whisper-tiny.en/tiny.en-encoder.int8.onnx"
    let decoder = "./sherpa-onnx-whisper-tiny.en/tiny.en-decoder.int8.onnx"
    let tokens = "./sherpa-onnx-whisper-tiny.en/tiny.en-tokens.txt"

    let whisperConfig = sherpaOnnxOfflineWhisperModelConfig(
      encoder: encoder,
      decoder: decoder
    )

    modelConfig = sherpaOnnxOfflineModelConfig(
      tokens: tokens,
      whisper: whisperConfig,
      debug: 0,
      modelType: "whisper"
    )
  } else if modelType == "paraformer" {
    // for Chinese
    let model = "./sherpa-onnx-paraformer-zh-2023-09-14/model.int8.onnx"
    let tokens = "./sherpa-onnx-paraformer-zh-2023-09-14/tokens.txt"
    let paraformerConfig = sherpaOnnxOfflineParaformerModelConfig(
      model: model
    )

    modelConfig = sherpaOnnxOfflineModelConfig(
      tokens: tokens,
      paraformer: paraformerConfig,
      debug: 0,
      modelType: "paraformer"
    )
  } else if modelType == "sense_voice" {
    let model = "./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/model.int8.onnx"
    let tokens = "./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/tokens.txt"
    let senseVoiceConfig = sherpaOnnxOfflineSenseVoiceModelConfig(
      model: model,
      useInverseTextNormalization: true
    )

    modelConfig = sherpaOnnxOfflineModelConfig(
      tokens: tokens,
      debug: 0,
      senseVoice: senseVoiceConfig
    )
  } else {
    print("Unsupported model type: \(modelType)")
    print("Supported model types: whisper, paraformer, sense_voice")
    return
  }

  let sampleRate = 16000
  let featConfig = sherpaOnnxFeatureConfig(
    sampleRate: sampleRate,
    featureDim: 80
  )
  var config = sherpaOnnxOfflineRecognizerConfig(
    featConfig: featConfig,
    modelConfig: modelConfig
  )

  recognizer = SherpaOnnxOfflineRecognizer(config: &config)

  let audioFile = try! AVAudioFile(forReading: filePath.fileURL)

  let audioFormat = audioFile.processingFormat
  assert(audioFormat.sampleRate == Double(sampleRate))
  assert(audioFormat.channelCount == 1)
  assert(audioFormat.commonFormat == AVAudioCommonFormat.pcmFormatFloat32)

  var sileroVadConfig = sherpaOnnxSileroVadModelConfig()
  var tenVadConfig = sherpaOnnxTenVadModelConfig()
  var fireRedVadConfig = sherpaOnnxFireRedVadModelConfig()

  if FileManager.default.fileExists(atPath: "./silero_vad.onnx") {
    sileroVadConfig = sherpaOnnxSileroVadModelConfig(
      model: "./silero_vad.onnx",
      threshold: 0.25
    )
    print("Use silero-vad")
  } else if FileManager.default.fileExists(atPath: "./ten-vad.onnx") {
    tenVadConfig = sherpaOnnxTenVadModelConfig(
      model: "./ten-vad.onnx",
      threshold: 0.25
    )
    print("Use ten-vad")
  } else if FileManager.default.fileExists(atPath: "./fire_red_vad.onnx") {
    fireRedVadConfig = sherpaOnnxFireRedVadModelConfig(
      model: "./fire_red_vad.onnx",
      threshold: 0.25
    )
    print("Use fire-red-vad")
  } else {
    print("Please provide ./silero_vad.onnx, ./ten-vad.onnx, or ./fire_red_vad.onnx")
    return
  }

  var vadModelConfig = sherpaOnnxVadModelConfig(
    sileroVad: sileroVadConfig, tenVad: tenVadConfig, fireRedVad: fireRedVadConfig)

  let vad = SherpaOnnxVoiceActivityDetectorWrapper(
    config: &vadModelConfig, buffer_size_in_seconds: 120)

  let audioFrameCount = UInt32(audioFile.length)
  let audioFileBuffer = AVAudioPCMBuffer(pcmFormat: audioFormat, frameCapacity: audioFrameCount)

  try! audioFile.read(into: audioFileBuffer!)
  let array: [Float]! = audioFileBuffer?.array()
  let vadStream = vad.createStream()
  let inputSampleRate = Int(audioFormat.sampleRate)
  let chunkSize = max(1, Int(audioFormat.sampleRate * 0.2))

  var segments: [SpeechSegment] = []

  func drainSegments() {
    while !vad.isEmpty(stream: vadStream) {
      let s = vad.front(stream: vadStream)
      vad.pop(stream: vadStream)
      let result = recognizer.decode(samples: s.samples, sampleRate: vad.sampleRate())

      segments.append(
        SpeechSegment(
          start: Double(s.start) / Double(vad.sampleRate()),
          duration: Double(s.samples.count) / Double(vad.sampleRate()),
          text: result.text))

      print(segments.last!)
    }
  }

  for offset in stride(from: 0, to: array.count, by: chunkSize) {
    let end = min(offset + chunkSize, array.count)
    vadStream.acceptWaveform(
      samples: [Float](array[offset..<end]), sampleRate: inputSampleRate)
    while vad.isReady(stream: vadStream) {
      vad.process(stream: vadStream)
      if vad.isSpeechDetected(stream: vadStream) {
        print("Speech is detected")
      }
      drainSegments()
    }
  }

  vad.flush(stream: vadStream)
  while vad.isReady(stream: vadStream) {
    vad.process(stream: vadStream)
    if vad.isSpeechDetected(stream: vadStream) {
      print("Speech is detected")
    }
    drainSegments()
  }
  drainSegments()

  let srt: String = zip(segments.indices, segments).map { (index, element) in
    return "\(index+1)\n\(element)"
  }.joined(separator: "\n\n")

  let srtFilename: String = filePath.stringByDeletingPathExtension + ".srt"
  do {
    try srt.write(to: srtFilename.fileURL, atomically: true, encoding: .utf8)
  } catch {
    print("Error writing: \(error.localizedDescription)")
  }

  print("Saved to \(srtFilename)")
}

@main
struct App {
  static func main() {
    run()
  }
}
