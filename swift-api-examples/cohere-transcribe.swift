// This example decodes an audio file with Cohere Transcribe v2 Nano.
// From swift-api-examples, run ./run-cohere-transcribe.sh to download the model,
// build, and run this example.
// Model documentation:
// https://k2-fsa.github.io/sherpa/onnx/cohere_transcribe/index.html
//
// v2 supports explicit language codes or "auto" for language detection, and
// transcript modes "verbatim" (default) and "clean". v1 requires an explicit
// language code and does not support transcript modes. usePunct and
// useInverseTextNormalization are supported only by v1; omit them for v2.
import Foundation

func run() {
  let encoder =
    "./sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-encoder.int8.onnx"
  let decoder =
    "./sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-decoder.int8.onnx"
  let tokens =
    "./sherpa-onnx-cohere-transcribe-2.0-nano-int8/tokens.txt"

  let cohereTranscribe = sherpaOnnxOfflineCohereTranscribeModelConfig(
    encoder: encoder,
    decoder: decoder
  )

  let modelConfig = sherpaOnnxOfflineModelConfig(
    tokens: tokens,
    numThreads: 1,
    provider: "cpu",
    debug: 0,
    cohereTranscribe: cohereTranscribe
  )

  let featConfig = sherpaOnnxFeatureConfig()
  var config = sherpaOnnxOfflineRecognizerConfig(
    featConfig: featConfig,
    modelConfig: modelConfig
  )

  let recognizer = SherpaOnnxOfflineRecognizer(config: &config)

  let filePath =
    "./sherpa-onnx-cohere-transcribe-2.0-nano-int8/test_wavs/en_us-1671__row_000110.wav"
  let audio = SherpaOnnxWaveWrapper.readWave(filename: filePath)

  let stream = recognizer.createStream()
  stream.setOption(key: "language", value: "en")
  // For v2, replace "en" above with "auto" to detect the spoken language:
  // stream.setOption(key: "language", value: "auto")
  // v1 requires an explicit language code such as "en" or "zh".

  // For v2, uncomment this line to remove fillers and repetitions.
  // The default mode is "verbatim", preserving fillers and repetitions.
  // stream.setOption(key: "transcript_mode", value: "clean")

  stream.acceptWaveform(samples: audio.samples, sampleRate: audio.sampleRate)

  recognizer.decode(stream: stream)

  let result = recognizer.getResult(stream: stream)
  print("decode done")

  print("\nresult is:\n\(result.text)")
}

@main
struct App {
  static func main() {
    run()
  }
}
