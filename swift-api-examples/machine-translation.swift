// This example translates one English text into several target languages with
// a single VoxNexus MT translator and a single reused stream. It prints every
// decoded source chunk from the progress callback, then the combined
// translation, the completion status, and token and timing information.
//
// From swift-api-examples, run ./run-machine-translation.sh to download the
// model, build, and run this example.
//
// Model packages: https://github.com/k2-fsa/sherpa-onnx/releases/tag/mt-models
//
// License: the model weights are not covered by sherpa-onnx's Apache-2.0
// license. They are governed by the VoxNexus MT Community License 1.0
// (https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B/blob/main/LICENSE) and
// Google's Gemma Terms of Use (https://ai.google.dev/gemma/terms). Read the
// LICENSE, GEMMA_TERMS, and NOTICE files included in the model package before
// you use or redistribute the model. Keep the extracted files together,
// because the encoder and decoder read shared_weights.data from the directory
// that holds them.
import Foundation

func run() {
  let modelDir = "./sherpa-onnx-voxnexus-mt-0.6b-int4"

  var config = MachineTranslationConfig()
  config.model.voxnexus.encoder = modelDir + "/encoder.onnx"
  config.model.voxnexus.decoder = modelDir + "/decoder.onnx"
  config.model.voxnexus.tokenizer = modelDir + "/tokenizer.json"
  config.model.numThreads = 1
  config.model.provider = "cpu"
  config.sourceLanguage = "en"
  config.targetLanguage = "zh"

  print("Loading the machine translation model...")
  let loadStart = Date()
  guard let translator = OfflineMachineTranslation(config: config) else {
    print("Failed to create the translator. Check the model paths and the language pair.")
    return
  }
  print("Model loaded in \(String(format: "%.3f", Date().timeIntervalSince(loadStart))) s")

  guard let stream = translator.createStream() else {
    print("Failed to create a machine translation stream")
    return
  }

  let text =
    "Most of us take life for granted. We know that one day we must die, but usually " +
    "we picture that day as far in the future. When we are in buoyant health, death is " +
    "all but unimaginable. We seldom think of it. The days stretch out in an endless " +
    "vista. So we go about our petty tasks, hardly aware of our listless attitude " +
    "toward life."

  // One stream is reused for both target languages. The per-request options
  // override the language pair from the config.
  for targetLanguage in ["zh", "de"] {
    print("\n===== en -> \(targetLanguage) =====")

    stream.setSourceText(text)
    stream.setOption(key: "source_language", value: "en")
    stream.setOption(key: "target_language", value: targetLanguage)
    if !stream.hasOption(key: "target_language") {
      print("Failed to set the target_language stream option")
      return
    }

    let start = Date()
    translator.translate(stream: stream) { chunk, progress in
      let percent = String(format: "%.0f", progress * 100)
      print("Chunk \(percent)% [\(chunk.sourceBegin):\(chunk.sourceEnd)]")
      print("Source: \(chunk.sourceText)")
      print("Target: \(chunk.text)")
      print("Finish reason: \(chunk.finishReason), token IDs: \(chunk.tokenIds.count)")
      return true
    }
    let elapsed = Date().timeIntervalSince(start)

    guard let result = translator.getResult(stream: stream) else {
      print("Failed to get the translation result")
      return
    }

    print("Source language: \(result.sourceLanguage)")
    print("Target language: \(result.targetLanguage)")
    print("Translation: \(result.text)")
    print("Complete: \(result.complete)")
    print("Cancelled: \(result.cancelled)")
    print("Input tokens: \(result.inputTokens)")
    print("Generated tokens: \(result.generatedTokens)")
    print("Translation time: \(String(format: "%.3f", elapsed)) s")
    if elapsed > 0 {
      let inputRate = String(format: "%.2f", Double(result.inputTokens) / elapsed)
      let outputRate = String(format: "%.2f", Double(result.generatedTokens) / elapsed)
      print("Input/output tokens per second: \(inputRate) / \(outputRate)")
    }
    if !result.error.isEmpty {
      print("Error: \(result.error)")
    }
  }
}

@main
struct App {
  static func main() {
    run()
  }
}
