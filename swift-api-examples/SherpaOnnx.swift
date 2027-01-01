/// swift-api-examples/SherpaOnnx.swift
/// Copyright (c)  2023  Xiaomi Corporation

import Foundation  // For NSString

#if SWIFT_PACKAGE
  import SherpaOnnxC
#endif

/// Convert a String from swift to a `const char*` so that we can pass it to
/// the C language.
///
/// - Parameters:
///   - s: The String to convert.
/// - Returns: A pointer that can be passed to C as `const char*`

public func toCPointer(_ s: String) -> UnsafePointer<Int8>! {
  let cs = (s as NSString).utf8String
  return UnsafePointer<Int8>(cs)
}

/// Return an instance of SherpaOnnxOnlineTransducerModelConfig.
///
/// Please refer to
/// https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/index.html
/// to download the required `.onnx` files.
///
/// - Parameters:
///   - encoder: Path to encoder.onnx
///   - decoder: Path to decoder.onnx
///   - joiner: Path to joiner.onnx
///
/// - Returns: Return an instance of SherpaOnnxOnlineTransducerModelConfig
public func sherpaOnnxOnlineTransducerModelConfig(
  encoder: String = "",
  decoder: String = "",
  joiner: String = ""
) -> SherpaOnnxOnlineTransducerModelConfig {
  return SherpaOnnxOnlineTransducerModelConfig(
    encoder: toCPointer(encoder),
    decoder: toCPointer(decoder),
    joiner: toCPointer(joiner)
  )
}

/// Return an instance of SherpaOnnxOnlineParaformerModelConfig.
///
/// Please refer to
/// https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-paraformer/index.html
/// to download the required `.onnx` files.
///
/// - Parameters:
///   - encoder: Path to encoder.onnx
///   - decoder: Path to decoder.onnx
///
/// - Returns: Return an instance of SherpaOnnxOnlineParaformerModelConfig
public func sherpaOnnxOnlineParaformerModelConfig(
  encoder: String = "",
  decoder: String = ""
) -> SherpaOnnxOnlineParaformerModelConfig {
  return SherpaOnnxOnlineParaformerModelConfig(
    encoder: toCPointer(encoder),
    decoder: toCPointer(decoder)
  )
}

public func sherpaOnnxOnlineZipformer2CtcModelConfig(
  model: String = ""
) -> SherpaOnnxOnlineZipformer2CtcModelConfig {
  return SherpaOnnxOnlineZipformer2CtcModelConfig(
    model: toCPointer(model)
  )
}

public func sherpaOnnxOnlineNemoCtcModelConfig(
  model: String = ""
) -> SherpaOnnxOnlineNemoCtcModelConfig {
  return SherpaOnnxOnlineNemoCtcModelConfig(
    model: toCPointer(model)
  )
}

public func sherpaOnnxOnlineToneCtcModelConfig(
  model: String = ""
) -> SherpaOnnxOnlineToneCtcModelConfig {
  return SherpaOnnxOnlineToneCtcModelConfig(
    model: toCPointer(model)
  )
}

public func sherpaOnnxKaldiModelConfig(
  modelDir: String = ""
) -> SherpaOnnxKaldiModelConfig {
  return SherpaOnnxKaldiModelConfig(
    model_dir: toCPointer(modelDir)
  )
}

/// Return an instance of SherpaOnnxOnlineModelConfig.
///
/// Please refer to
/// https://k2-fsa.github.io/sherpa/onnx/pretrained_models/index.html
/// to download the required `.onnx` files.
///
/// - Parameters:
///   - tokens: Path to tokens.txt
///   - numThreads:  Number of threads to use for neural network computation.
///
/// - Returns: Return an instance of SherpaOnnxOnlineTransducerModelConfig
public func sherpaOnnxOnlineModelConfig(
  tokens: String,
  transducer: SherpaOnnxOnlineTransducerModelConfig = sherpaOnnxOnlineTransducerModelConfig(),
  paraformer: SherpaOnnxOnlineParaformerModelConfig = sherpaOnnxOnlineParaformerModelConfig(),
  zipformer2Ctc: SherpaOnnxOnlineZipformer2CtcModelConfig =
    sherpaOnnxOnlineZipformer2CtcModelConfig(),
  numThreads: Int = 1,
  provider: String = "cpu",
  debug: Int = 0,
  modelType: String = "",
  modelingUnit: String = "cjkchar",
  bpeVocab: String = "",
  tokensBuf: String = "",
  tokensBufSize: Int = 0,
  nemoCtc: SherpaOnnxOnlineNemoCtcModelConfig = sherpaOnnxOnlineNemoCtcModelConfig(),
  toneCtc: SherpaOnnxOnlineToneCtcModelConfig = sherpaOnnxOnlineToneCtcModelConfig(),
  kaldi: SherpaOnnxKaldiModelConfig = sherpaOnnxKaldiModelConfig()
) -> SherpaOnnxOnlineModelConfig {
  return SherpaOnnxOnlineModelConfig(
    transducer: transducer,
    paraformer: paraformer,
    zipformer2_ctc: zipformer2Ctc,
    tokens: toCPointer(tokens),
    num_threads: Int32(numThreads),
    provider: toCPointer(provider),
    debug: Int32(debug),
    model_type: toCPointer(modelType),
    modeling_unit: toCPointer(modelingUnit),
    bpe_vocab: toCPointer(bpeVocab),
    tokens_buf: toCPointer(tokensBuf),
    tokens_buf_size: Int32(tokensBufSize),
    nemo_ctc: nemoCtc,
    t_one_ctc: toneCtc,
    kaldi: kaldi
  )
}

public func sherpaOnnxFeatureConfig(
  sampleRate: Int = 16000,
  featureDim: Int = 80
) -> SherpaOnnxFeatureConfig {
  return SherpaOnnxFeatureConfig(
    sample_rate: Int32(sampleRate),
    feature_dim: Int32(featureDim))
}

public func sherpaOnnxOnlineCtcFstDecoderConfig(
  graph: String = "",
  maxActive: Int = 3000
) -> SherpaOnnxOnlineCtcFstDecoderConfig {
  return SherpaOnnxOnlineCtcFstDecoderConfig(
    graph: toCPointer(graph),
    max_active: Int32(maxActive))
}

public func sherpaOnnxOfflineCtcFstDecoderConfig(
  graph: String = "",
  maxActive: Int = 3000
) -> SherpaOnnxOfflineCtcFstDecoderConfig {
  return SherpaOnnxOfflineCtcFstDecoderConfig(
    graph: toCPointer(graph),
    max_active: Int32(maxActive))
}

public func sherpaOnnxHomophoneReplacerConfig(
  dictDir: String = "",
  lexicon: String = "",
  ruleFsts: String = ""
) -> SherpaOnnxHomophoneReplacerConfig {
  return SherpaOnnxHomophoneReplacerConfig(
    dict_dir: toCPointer(dictDir),
    lexicon: toCPointer(lexicon),
    rule_fsts: toCPointer(ruleFsts))
}

public func sherpaOnnxOnlineRecognizerConfig(
  featConfig: SherpaOnnxFeatureConfig,
  modelConfig: SherpaOnnxOnlineModelConfig,
  enableEndpoint: Bool = false,
  rule1MinTrailingSilence: Float = 2.4,
  rule2MinTrailingSilence: Float = 1.2,
  rule3MinUtteranceLength: Float = 30,
  decodingMethod: String = "greedy_search",
  maxActivePaths: Int = 4,
  hotwordsFile: String = "",
  hotwordsScore: Float = 1.5,
  ctcFstDecoderConfig: SherpaOnnxOnlineCtcFstDecoderConfig = sherpaOnnxOnlineCtcFstDecoderConfig(),
  ruleFsts: String = "",
  ruleFars: String = "",
  blankPenalty: Float = 0.0,
  hotwordsBuf: String = "",
  hotwordsBufSize: Int = 0,
  hr: SherpaOnnxHomophoneReplacerConfig = sherpaOnnxHomophoneReplacerConfig()
) -> SherpaOnnxOnlineRecognizerConfig {
  return SherpaOnnxOnlineRecognizerConfig(
    feat_config: featConfig,
    model_config: modelConfig,
    decoding_method: toCPointer(decodingMethod),
    max_active_paths: Int32(maxActivePaths),
    enable_endpoint: enableEndpoint ? 1 : 0,
    rule1_min_trailing_silence: rule1MinTrailingSilence,
    rule2_min_trailing_silence: rule2MinTrailingSilence,
    rule3_min_utterance_length: rule3MinUtteranceLength,
    hotwords_file: toCPointer(hotwordsFile),
    hotwords_score: hotwordsScore,
    ctc_fst_decoder_config: ctcFstDecoderConfig,
    rule_fsts: toCPointer(ruleFsts),
    rule_fars: toCPointer(ruleFars),
    blank_penalty: blankPenalty,
    hotwords_buf: toCPointer(hotwordsBuf),
    hotwords_buf_size: Int32(hotwordsBufSize),
    hr: hr
  )
}

/// Wrapper for recognition result.
///
/// Usage:
///
///  let result = recognizer.getResult()
///  print("text: \(result.text)")
///
public class SherpaOnnxOnlineRecognitionResult {
  /// A pointer to the underlying counterpart in C
  private let result: UnsafePointer<SherpaOnnxOnlineRecognizerResult>

  private lazy var _text: String = {
    guard let cstr = result.pointee.text else { return "" }
    return String(cString: cstr)
  }()

  private lazy var _tokens: [String] = {
    guard let tokensPointer = result.pointee.tokens_arr else { return [] }
    return (0..<count).compactMap { index in
      guard let ptr = tokensPointer[index] else { return nil }
      return String(cString: ptr)
    }
  }()

  private lazy var _timestamps: [Float] = {
    guard let timestampsPointer = result.pointee.timestamps else { return [] }
    return (0..<count).map { index in timestampsPointer[index] }
  }()

  public init(result: UnsafePointer<SherpaOnnxOnlineRecognizerResult>) {
    self.result = result
  }

  deinit {
    SherpaOnnxDestroyOnlineRecognizerResult(result)
  }

  /// Return the actual recognition result.
  /// For English models, it contains words separated by spaces.
  /// For Chinese models, it contains Chinese words.
  public var text: String { _text }

  public var count: Int { Int(result.pointee.count) }

  public var tokens: [String] { _tokens }

  public var timestamps: [Float] { _timestamps }
}

public class SherpaOnnxRecognizer {
  /// A pointer to the underlying counterpart in C
  private let recognizer: OpaquePointer
  private var stream: OpaquePointer
  private let lock = NSLock()  // for thread-safe stream replacement

  /// Constructor taking a model config
  public init(
    config: UnsafePointer<SherpaOnnxOnlineRecognizerConfig>
  ) {
    self.recognizer = SherpaOnnxCreateOnlineRecognizer(config)
    self.stream = SherpaOnnxCreateOnlineStream(recognizer)
  }

  deinit {
    SherpaOnnxDestroyOnlineStream(stream)
    SherpaOnnxDestroyOnlineRecognizer(recognizer)
  }

  /// Decode wave samples.
  ///
  /// - Parameters:
  ///   - samples: Audio samples normalized to the range [-1, 1]
  ///   - sampleRate: Sample rate of the input audio samples. Must match
  ///                 the one expected by the model.
  public func acceptWaveform(samples: [Float], sampleRate: Int = 16_000) {
    SherpaOnnxOnlineStreamAcceptWaveform(stream, Int32(sampleRate), samples, Int32(samples.count))
  }

  public func isReady() -> Bool {
    return SherpaOnnxIsOnlineStreamReady(recognizer, stream) != 0
  }

  /// If there are enough number of feature frames, it invokes the neural
  /// network computation and decoding. Otherwise, it is a no-op.
  public func decode() {
    SherpaOnnxDecodeOnlineStream(recognizer, stream)
  }

  /// Get the decoding results so far
  public func getResult() -> SherpaOnnxOnlineRecognitionResult {
    guard let result = SherpaOnnxGetOnlineStreamResult(recognizer, stream) else {
      fatalError("SherpaOnnxGetOnlineStreamResult returned nil")
    }
    return SherpaOnnxOnlineRecognitionResult(result: result)
  }

  /// Reset the recognizer, which clears the neural network model state
  /// and the state for decoding.
  /// If hotwords is an empty string, it just recreates the decoding stream
  /// If hotwords is not empty, it will create a new decoding stream with
  /// the given hotWords appended to the default hotwords.
  public func reset(hotwords: String? = nil) {
    guard let words = hotwords, !words.isEmpty else {
      SherpaOnnxOnlineStreamReset(recognizer, stream)
      return
    }

    words.withCString { cString in
      guard let newStream = SherpaOnnxCreateOnlineStreamWithHotwords(recognizer, cString) else {
        fatalError("SherpaOnnxCreateOnlineStreamWithHotwords returned nil")
      }
      lock.lock()
      // lock while release and replace stream
      SherpaOnnxDestroyOnlineStream(stream)
      stream = newStream
      lock.unlock()
    }
  }

  /// Signal that no more audio samples would be available.
  /// After this call, you cannot call acceptWaveform() any more.
  public func inputFinished() {
    SherpaOnnxOnlineStreamInputFinished(stream)
  }

  /// Return true is an endpoint has been detected.
  public func isEndpoint() -> Bool {
    return SherpaOnnxOnlineStreamIsEndpoint(recognizer, stream) != 0
  }
}

// For offline APIs

public func sherpaOnnxOfflineTransducerModelConfig(
  encoder: String = "",
  decoder: String = "",
  joiner: String = ""
) -> SherpaOnnxOfflineTransducerModelConfig {
  return SherpaOnnxOfflineTransducerModelConfig(
    encoder: toCPointer(encoder),
    decoder: toCPointer(decoder),
    joiner: toCPointer(joiner)
  )
}

public func sherpaOnnxOfflineParaformerModelConfig(
  model: String = ""
) -> SherpaOnnxOfflineParaformerModelConfig {
  return SherpaOnnxOfflineParaformerModelConfig(
    model: toCPointer(model)
  )
}

public func sherpaOnnxOfflineZipformerCtcModelConfig(
  model: String = ""
) -> SherpaOnnxOfflineZipformerCtcModelConfig {
  return SherpaOnnxOfflineZipformerCtcModelConfig(
    model: toCPointer(model)
  )
}

public func sherpaOnnxOfflineWenetCtcModelConfig(
  model: String = ""
) -> SherpaOnnxOfflineWenetCtcModelConfig {
  return SherpaOnnxOfflineWenetCtcModelConfig(
    model: toCPointer(model)
  )
}

public func sherpaOnnxOfflineOmnilingualAsrCtcModelConfig(
  model: String = ""
) -> SherpaOnnxOfflineOmnilingualAsrCtcModelConfig {
  return SherpaOnnxOfflineOmnilingualAsrCtcModelConfig(
    model: toCPointer(model)
  )
}

public func sherpaOnnxOfflineMedAsrCtcModelConfig(
  model: String = ""
) -> SherpaOnnxOfflineMedAsrCtcModelConfig {
  return SherpaOnnxOfflineMedAsrCtcModelConfig(
    model: toCPointer(model)
  )
}

public func sherpaOnnxOfflineFireRedAsrCtcModelConfig(
  model: String = ""
) -> SherpaOnnxOfflineFireRedAsrCtcModelConfig {
  return SherpaOnnxOfflineFireRedAsrCtcModelConfig(
    model: toCPointer(model)
  )
}

public func sherpaOnnxOfflineW2vBertCtcModelConfig(
  model: String = ""
) -> SherpaOnnxOfflineW2vBertCtcModelConfig {
  return SherpaOnnxOfflineW2vBertCtcModelConfig(
    model: toCPointer(model)
  )
}

public func sherpaOnnxOfflineNemoEncDecCtcModelConfig(
  model: String = ""
) -> SherpaOnnxOfflineNemoEncDecCtcModelConfig {
  return SherpaOnnxOfflineNemoEncDecCtcModelConfig(
    model: toCPointer(model)
  )
}

public func sherpaOnnxOfflineDolphinModelConfig(
  model: String = ""
) -> SherpaOnnxOfflineDolphinModelConfig {
  return SherpaOnnxOfflineDolphinModelConfig(
    model: toCPointer(model)
  )
}

public func sherpaOnnxOfflineWhisperModelConfig(
  encoder: String = "",
  decoder: String = "",
  language: String = "",
  task: String = "transcribe",
  tailPaddings: Int = -1,
  enableTokenTimestamps: Bool = false,
  enableSegmentTimestamps: Bool = false
) -> SherpaOnnxOfflineWhisperModelConfig {
  return SherpaOnnxOfflineWhisperModelConfig(
    encoder: toCPointer(encoder),
    decoder: toCPointer(decoder),
    language: toCPointer(language),
    task: toCPointer(task),
    tail_paddings: Int32(tailPaddings),
    enable_token_timestamps: enableTokenTimestamps ? 1 : 0,
    enable_segment_timestamps: enableSegmentTimestamps ? 1 : 0
  )
}

public func sherpaOnnxOfflineCanaryModelConfig(
  encoder: String = "",
  decoder: String = "",
  srcLang: String = "en",
  tgtLang: String = "en",
  usePnc: Bool = true
) -> SherpaOnnxOfflineCanaryModelConfig {
  return SherpaOnnxOfflineCanaryModelConfig(
    encoder: toCPointer(encoder),
    decoder: toCPointer(decoder),
    src_lang: toCPointer(srcLang),
    tgt_lang: toCPointer(tgtLang),
    use_pnc: usePnc ? 1 : 0
  )
}

public func sherpaOnnxOfflineCohereTranscribeModelConfig(
  encoder: String = "",
  decoder: String = "",
  language: String = "",
  usePunct: Bool = true,
  useInverseTextNormalization: Bool = true
) -> SherpaOnnxOfflineCohereTranscribeModelConfig {
  return SherpaOnnxOfflineCohereTranscribeModelConfig(
    encoder: toCPointer(encoder),
    decoder: toCPointer(decoder),
    language: toCPointer(language),
    use_punct: usePunct ? 1 : 0,
    use_itn: useInverseTextNormalization ? 1 : 0
  )
}

public func sherpaOnnxOfflineFireRedAsrModelConfig(
  encoder: String = "",
  decoder: String = ""
) -> SherpaOnnxOfflineFireRedAsrModelConfig {
  return SherpaOnnxOfflineFireRedAsrModelConfig(
    encoder: toCPointer(encoder),
    decoder: toCPointer(decoder)
  )
}

// there are two versions of Moonshine
// For v1, you need four models: preprocessor, encoder, uncachedDecoder, cachedDecoder
// For v2, you need two models: encoder, mergedDecoder
public func sherpaOnnxOfflineMoonshineModelConfig(
  preprocessor: String = "",
  encoder: String = "",
  uncachedDecoder: String = "",
  cachedDecoder: String = "",
  mergedDecoder: String = ""
) -> SherpaOnnxOfflineMoonshineModelConfig {
  return SherpaOnnxOfflineMoonshineModelConfig(
    preprocessor: toCPointer(preprocessor),
    encoder: toCPointer(encoder),
    uncached_decoder: toCPointer(uncachedDecoder),
    cached_decoder: toCPointer(cachedDecoder),
    merged_decoder: toCPointer(mergedDecoder)
  )
}

public func sherpaOnnxOfflineQwen3ASRModelConfig(
  convFrontend: String = "",
  encoder: String = "",
  decoder: String = "",
  tokenizer: String = "",
  maxTotalLen: Int = 512,
  maxNewTokens: Int = 128,
  temperature: Float = 1e-6,
  topP: Float = 0.8,
  seed: Int = 42,
  hotwords: String = ""
) -> SherpaOnnxOfflineQwen3ASRModelConfig {
  return SherpaOnnxOfflineQwen3ASRModelConfig(
    conv_frontend: toCPointer(convFrontend),
    encoder: toCPointer(encoder),
    decoder: toCPointer(decoder),
    tokenizer: toCPointer(tokenizer),
    max_total_len: Int32(maxTotalLen),
    max_new_tokens: Int32(maxNewTokens),
    temperature: temperature,
    top_p: topP,
    seed: Int32(seed),
    hotwords: toCPointer(hotwords)
  )
}

public func sherpaOnnxOfflineTdnnModelConfig(
  model: String = ""
) -> SherpaOnnxOfflineTdnnModelConfig {
  return SherpaOnnxOfflineTdnnModelConfig(
    model: toCPointer(model)
  )
}

public func sherpaOnnxOfflineSenseVoiceModelConfig(
  model: String = "",
  language: String = "",
  useInverseTextNormalization: Bool = false
) -> SherpaOnnxOfflineSenseVoiceModelConfig {
  return SherpaOnnxOfflineSenseVoiceModelConfig(
    model: toCPointer(model),
    language: toCPointer(language),
    use_itn: useInverseTextNormalization ? 1 : 0
  )
}

public func sherpaOnnxOfflineLMConfig(
  model: String = "",
  scale: Float = 1.0
) -> SherpaOnnxOfflineLMConfig {
  return SherpaOnnxOfflineLMConfig(
    model: toCPointer(model),
    scale: scale
  )
}

public func sherpaOnnxOfflineFunASRNanoModelConfig(
  encoderAdaptor: String = "",
  llm: String = "",
  embedding: String = "",
  tokenizer: String = "",
  systemPrompt: String = "You are a helpful assistant.",
  userPrompt: String = "语音转写：",
  maxNewTokens: Int = 512,
  temperature: Float = 1e-6,
  topP: Float = 0.8,
  seed: Int = 42,
  language: String = "",
  itn: Bool = true,
  hotwords: String = ""
) -> SherpaOnnxOfflineFunASRNanoModelConfig {
  return SherpaOnnxOfflineFunASRNanoModelConfig(
    encoder_adaptor: toCPointer(encoderAdaptor),
    llm: toCPointer(llm),
    embedding: toCPointer(embedding),
    tokenizer: toCPointer(tokenizer),
    system_prompt: toCPointer(systemPrompt),
    user_prompt: toCPointer(userPrompt),
    max_new_tokens: Int32(maxNewTokens),
    temperature: temperature,
    top_p: topP,
    seed: Int32(seed),
    language: toCPointer(language),
    itn: itn ? 1 : 0,
    hotwords: toCPointer(hotwords)
  )
}

public func sherpaOnnxOfflineModelConfig(
  tokens: String,
  transducer: SherpaOnnxOfflineTransducerModelConfig = sherpaOnnxOfflineTransducerModelConfig(),
  paraformer: SherpaOnnxOfflineParaformerModelConfig = sherpaOnnxOfflineParaformerModelConfig(),
  nemoCtc: SherpaOnnxOfflineNemoEncDecCtcModelConfig = sherpaOnnxOfflineNemoEncDecCtcModelConfig(),
  whisper: SherpaOnnxOfflineWhisperModelConfig = sherpaOnnxOfflineWhisperModelConfig(),
  tdnn: SherpaOnnxOfflineTdnnModelConfig = sherpaOnnxOfflineTdnnModelConfig(),
  numThreads: Int = 1,
  provider: String = "cpu",
  debug: Int = 0,
  modelType: String = "",
  modelingUnit: String = "cjkchar",
  bpeVocab: String = "",
  teleSpeechCtc: String = "",
  senseVoice: SherpaOnnxOfflineSenseVoiceModelConfig = sherpaOnnxOfflineSenseVoiceModelConfig(),
  moonshine: SherpaOnnxOfflineMoonshineModelConfig = sherpaOnnxOfflineMoonshineModelConfig(),
  fireRedAsr: SherpaOnnxOfflineFireRedAsrModelConfig = sherpaOnnxOfflineFireRedAsrModelConfig(),
  dolphin: SherpaOnnxOfflineDolphinModelConfig = sherpaOnnxOfflineDolphinModelConfig(),
  zipformerCtc: SherpaOnnxOfflineZipformerCtcModelConfig =
    sherpaOnnxOfflineZipformerCtcModelConfig(),
  canary: SherpaOnnxOfflineCanaryModelConfig = sherpaOnnxOfflineCanaryModelConfig(),
  wenetCtc: SherpaOnnxOfflineWenetCtcModelConfig =
    sherpaOnnxOfflineWenetCtcModelConfig(),
  omnilingual: SherpaOnnxOfflineOmnilingualAsrCtcModelConfig =
    sherpaOnnxOfflineOmnilingualAsrCtcModelConfig(),
  medasr: SherpaOnnxOfflineMedAsrCtcModelConfig =
    sherpaOnnxOfflineMedAsrCtcModelConfig(),
  funasrNano: SherpaOnnxOfflineFunASRNanoModelConfig =
    sherpaOnnxOfflineFunASRNanoModelConfig(),
  fireRedAsrCtc: SherpaOnnxOfflineFireRedAsrCtcModelConfig =
    sherpaOnnxOfflineFireRedAsrCtcModelConfig(),
  qwen3Asr: SherpaOnnxOfflineQwen3ASRModelConfig =
    sherpaOnnxOfflineQwen3ASRModelConfig(),
  cohereTranscribe: SherpaOnnxOfflineCohereTranscribeModelConfig =
    sherpaOnnxOfflineCohereTranscribeModelConfig(),
  w2vBertCtc: SherpaOnnxOfflineW2vBertCtcModelConfig =
    sherpaOnnxOfflineW2vBertCtcModelConfig(),
  kaldi: SherpaOnnxKaldiModelConfig = sherpaOnnxKaldiModelConfig()
) -> SherpaOnnxOfflineModelConfig {
  return SherpaOnnxOfflineModelConfig(
    transducer: transducer,
    paraformer: paraformer,
    nemo_ctc: nemoCtc,
    whisper: whisper,
    tdnn: tdnn,
    tokens: toCPointer(tokens),
    num_threads: Int32(numThreads),
    debug: Int32(debug),
    provider: toCPointer(provider),
    model_type: toCPointer(modelType),
    modeling_unit: toCPointer(modelingUnit),
    bpe_vocab: toCPointer(bpeVocab),
    telespeech_ctc: toCPointer(teleSpeechCtc),
    sense_voice: senseVoice,
    moonshine: moonshine,
    fire_red_asr: fireRedAsr,
    dolphin: dolphin,
    zipformer_ctc: zipformerCtc,
    canary: canary,
    wenet_ctc: wenetCtc,
    omnilingual: omnilingual,
    medasr: medasr,
    funasr_nano: funasrNano,
    fire_red_asr_ctc: fireRedAsrCtc,
    qwen3_asr: qwen3Asr,
    cohere_transcribe: cohereTranscribe,
    w2v_bert_ctc: w2vBertCtc,
    kaldi: kaldi
  )
}

public func sherpaOnnxOfflineRecognizerConfig(
  featConfig: SherpaOnnxFeatureConfig,
  modelConfig: SherpaOnnxOfflineModelConfig,
  lmConfig: SherpaOnnxOfflineLMConfig = sherpaOnnxOfflineLMConfig(),
  decodingMethod: String = "greedy_search",
  maxActivePaths: Int = 4,
  hotwordsFile: String = "",
  hotwordsScore: Float = 1.5,
  ruleFsts: String = "",
  ruleFars: String = "",
  blankPenalty: Float = 0.0,
  hr: SherpaOnnxHomophoneReplacerConfig = sherpaOnnxHomophoneReplacerConfig(),
  ctcFstDecoderConfig: SherpaOnnxOfflineCtcFstDecoderConfig = sherpaOnnxOfflineCtcFstDecoderConfig()
) -> SherpaOnnxOfflineRecognizerConfig {
  return SherpaOnnxOfflineRecognizerConfig(
    feat_config: featConfig,
    model_config: modelConfig,
    lm_config: lmConfig,
    decoding_method: toCPointer(decodingMethod),
    max_active_paths: Int32(maxActivePaths),
    hotwords_file: toCPointer(hotwordsFile),
    hotwords_score: hotwordsScore,
    rule_fsts: toCPointer(ruleFsts),
    rule_fars: toCPointer(ruleFars),
    blank_penalty: blankPenalty,
    hr: hr,
    ctc_fst_decoder_config: ctcFstDecoderConfig
  )
}

public class SherpaOnnxOfflineRecognitionResult {
  /// A pointer to the underlying counterpart in C
  public let result: UnsafePointer<SherpaOnnxOfflineRecognizerResult>

  private lazy var _text: String = {
    guard let cstr = result.pointee.text else { return "" }
    return String(cString: cstr)
  }()

  private lazy var _timestamps: [Float] = {
    guard let p = result.pointee.timestamps else { return [] }
    return (0..<result.pointee.count).map { p[Int($0)] }
  }()

  private lazy var _durations: [Float] = {
    guard let p = result.pointee.durations else { return [] }
    return (0..<result.pointee.count).map { p[Int($0)] }
  }()

  private lazy var _lang: String = {
    guard let cstr = result.pointee.lang else { return "" }
    return String(cString: cstr)
  }()

  private lazy var _emotion: String = {
    guard let cstr = result.pointee.emotion else { return "" }
    return String(cString: cstr)
  }()

  private lazy var _event: String = {
    guard let cstr = result.pointee.event else { return "" }
    return String(cString: cstr)
  }()

  private lazy var _segmentTimestamps: [Float] = {
    guard let p = result.pointee.segment_timestamps else { return [] }
    return (0..<result.pointee.segment_count).map { p[Int($0)] }
  }()

  private lazy var _segmentDurations: [Float] = {
    guard let p = result.pointee.segment_durations else { return [] }
    return (0..<result.pointee.segment_count).map { p[Int($0)] }
  }()

  private lazy var _segmentTexts: [String] = {
    guard let arr = result.pointee.segment_texts_arr else { return [] }
    return (0..<result.pointee.segment_count).compactMap { idx -> String? in
      guard let ptr = arr[Int(idx)] else { return nil }
      return String(cString: ptr)
    }
  }()

  /// Return the actual recognition result.
  /// For English models, it contains words separated by spaces.
  /// For Chinese models, it contains Chinese words.
  public var text: String { _text }
  public var count: Int { Int(result.pointee.count) }
  public var timestamps: [Float] { _timestamps }

  // Non-empty for TDT models. Empty for all other non-TDT models
  public var durations: [Float] { _durations }

  // For SenseVoice models, it can be zh, en, ja, yue, ko
  // where zh is for Chinese
  // en is for English
  // ja is for Japanese
  // yue is for Cantonese
  // ko is for Korean
  public var lang: String { _lang }

  // for SenseVoice models
  public var emotion: String { _emotion }

  // for SenseVoice models
  public var event: String { _event }

  // Segment-level timestamps (for Whisper with segment timestamps enabled)
  public var segmentCount: Int { Int(result.pointee.segment_count) }
  public var segmentTimestamps: [Float] { _segmentTimestamps }
  public var segmentDurations: [Float] { _segmentDurations }
  public var segmentTexts: [String] { _segmentTexts }

  public init(result: UnsafePointer<SherpaOnnxOfflineRecognizerResult>) {
    self.result = result
  }

  deinit {
    SherpaOnnxDestroyOfflineRecognizerResult(result)
  }
}

public class SherpaOnnxOfflineRecognizer {
  /// A pointer to the underlying counterpart in C
  private let recognizer: OpaquePointer

  public init(
    config: UnsafePointer<SherpaOnnxOfflineRecognizerConfig>
  ) {
    guard let ptr = SherpaOnnxCreateOfflineRecognizer(config) else {
      fatalError("Failed to create SherpaOnnxOfflineRecognizer")
    }
    self.recognizer = ptr
  }

  deinit {
    SherpaOnnxDestroyOfflineRecognizer(recognizer)
  }

  /// Decode wave samples.
  ///
  /// - Parameters:
  ///   - samples: Audio samples normalized to the range [-1, 1]
  ///   - sampleRate: Sample rate of the input audio samples. Must match
  ///                 the one expected by the model.
  public func decode(samples: [Float], sampleRate: Int = 16_000)
    -> SherpaOnnxOfflineRecognitionResult
  {
    let stream = createStream()
    stream.acceptWaveform(samples: samples, sampleRate: sampleRate)
    decode(stream: stream)
    return getResult(stream: stream)
  }

  public func setConfig(config: UnsafePointer<SherpaOnnxOfflineRecognizerConfig>) {
    SherpaOnnxOfflineRecognizerSetConfig(recognizer, config)
  }

  public func createStream() -> SherpaOnnxOfflineStreamWrapper {
    guard let stream = SherpaOnnxCreateOfflineStream(recognizer) else {
      fatalError("Failed to create offline stream")
    }

    return SherpaOnnxOfflineStreamWrapper(stream: stream)
  }

  public func decode(stream: SherpaOnnxOfflineStreamWrapper) {
    SherpaOnnxDecodeOfflineStream(recognizer, stream.stream)
  }

  public func getResult(stream: SherpaOnnxOfflineStreamWrapper)
    -> SherpaOnnxOfflineRecognitionResult
  {
    guard let resultPtr = SherpaOnnxGetOfflineStreamResult(stream.stream) else {
      fatalError("Failed to get offline recognition result")
    }

    return SherpaOnnxOfflineRecognitionResult(result: resultPtr)
  }
}

public class SherpaOnnxOfflineStreamWrapper {
  public let stream: OpaquePointer

  public init(stream: OpaquePointer) {
    self.stream = stream
  }

  deinit {
    SherpaOnnxDestroyOfflineStream(stream)
  }

  public func setOption(key: String, value: String) {
    SherpaOnnxOfflineStreamSetOption(stream, toCPointer(key), toCPointer(value))
  }

  /// Get a string option of this stream. Returns an empty string if the
  /// option has not been set; use hasOption() to distinguish an unset
  /// option from an empty value.
  public func getOption(key: String) -> String {
    guard let p = SherpaOnnxOfflineStreamGetOption(stream, toCPointer(key)) else {
      return ""
    }
    return String(cString: p)
  }

  /// Check whether an option has been set on this stream.
  public func hasOption(key: String) -> Bool {
    return SherpaOnnxOfflineStreamHasOption(stream, toCPointer(key)) != 0
  }

  public func acceptWaveform(samples: [Float], sampleRate: Int = 16_000) {
    SherpaOnnxAcceptWaveformOffline(stream, Int32(sampleRate), samples, Int32(samples.count))
  }
}

public func sherpaOnnxSileroVadModelConfig(
  model: String = "",
  threshold: Float = 0.5,
  minSilenceDuration: Float = 0.25,
  minSpeechDuration: Float = 0.5,
  windowSize: Int = 512,
  maxSpeechDuration: Float = 5.0
) -> SherpaOnnxSileroVadModelConfig {
  return SherpaOnnxSileroVadModelConfig(
    model: toCPointer(model),
    threshold: threshold,
    min_silence_duration: minSilenceDuration,
    min_speech_duration: minSpeechDuration,
    window_size: Int32(windowSize),
    max_speech_duration: maxSpeechDuration
  )
}

public func sherpaOnnxTenVadModelConfig(
  model: String = "",
  threshold: Float = 0.5,
  minSilenceDuration: Float = 0.25,
  minSpeechDuration: Float = 0.5,
  windowSize: Int = 256,
  maxSpeechDuration: Float = 5.0
) -> SherpaOnnxTenVadModelConfig {
  return SherpaOnnxTenVadModelConfig(
    model: toCPointer(model),
    threshold: threshold,
    min_silence_duration: minSilenceDuration,
    min_speech_duration: minSpeechDuration,
    window_size: Int32(windowSize),
    max_speech_duration: maxSpeechDuration
  )
}

public func sherpaOnnxFireRedVadModelConfig(
  model: String = "",
  threshold: Float = 0.5,
  minSilenceDuration: Float = 0.25,
  minSpeechDuration: Float = 0.25,
  maxSpeechDuration: Float = 20
) -> SherpaOnnxFireRedVadModelConfig {
  return SherpaOnnxFireRedVadModelConfig(
    model: toCPointer(model),
    threshold: threshold,
    min_silence_duration: minSilenceDuration,
    min_speech_duration: minSpeechDuration,
    max_speech_duration: maxSpeechDuration
  )
}

public func sherpaOnnxVadModelConfig(
  sileroVad: SherpaOnnxSileroVadModelConfig = sherpaOnnxSileroVadModelConfig(),
  sampleRate: Int32 = 16000,
  numThreads: Int = 1,
  provider: String = "cpu",
  debug: Int = 0,
  tenVad: SherpaOnnxTenVadModelConfig = sherpaOnnxTenVadModelConfig(),
  fireRedVad: SherpaOnnxFireRedVadModelConfig = sherpaOnnxFireRedVadModelConfig()
) -> SherpaOnnxVadModelConfig {
  return SherpaOnnxVadModelConfig(
    silero_vad: sileroVad,
    sample_rate: sampleRate,
    num_threads: Int32(numThreads),
    provider: toCPointer(provider),
    debug: Int32(debug),
    ten_vad: tenVad,
    fire_red_vad: fireRedVad
  )
}

public class SherpaOnnxCircularBufferWrapper {
  private let buffer: OpaquePointer

  public init(capacity: Int) {
    guard let ptr = SherpaOnnxCreateCircularBuffer(Int32(capacity)) else {
      fatalError("Failed to create SherpaOnnxCircularBuffer")
    }
    self.buffer = ptr
  }

  deinit {
    SherpaOnnxDestroyCircularBuffer(buffer)
  }

  public func push(samples: [Float]) {
    guard !samples.isEmpty else { return }
    SherpaOnnxCircularBufferPush(buffer, samples, Int32(samples.count))
  }

  public func get(startIndex: Int, n: Int) -> [Float] {
    guard startIndex >= 0 else { return [] }
    guard n > 0 else { return [] }

    guard let ptr = SherpaOnnxCircularBufferGet(buffer, Int64(startIndex), Int32(n)) else {
      return []
    }
    defer { SherpaOnnxCircularBufferFree(ptr) }

    return Array(UnsafeBufferPointer(start: ptr, count: n))
  }

  public func pop(n: Int) {
    guard n > 0 else { return }
    SherpaOnnxCircularBufferPop(buffer, Int32(n))
  }

  public func size() -> Int {
    return Int(SherpaOnnxCircularBufferSize(buffer))
  }

  public func reset() {
    SherpaOnnxCircularBufferReset(buffer)
  }
}

public class SherpaOnnxSpeechSegmentWrapper {
  private let p: UnsafePointer<SherpaOnnxSpeechSegment>

  public init(p: UnsafePointer<SherpaOnnxSpeechSegment>) {
    self.p = p
  }

  deinit {
    SherpaOnnxDestroySpeechSegment(p)
  }

  public var start: Int {
    Int(p.pointee.start)
  }

  public var n: Int {
    Int(p.pointee.n)
  }

  public lazy var samples: [Float] = {
    Array(UnsafeBufferPointer(start: p.pointee.samples, count: n))
  }()
}

public class SherpaOnnxVoiceActivityDetectorWrapper {
  /// A pointer to the underlying counterpart in C
  private let vad: OpaquePointer
  private var compatibilityStream: OpaquePointer?

  public init(config: UnsafePointer<SherpaOnnxVadModelConfig>, buffer_size_in_seconds: Float) {
    guard let vad = SherpaOnnxCreateVoiceActivityDetector(config, buffer_size_in_seconds) else {
      fatalError("SherpaOnnxCreateVoiceActivityDetector returned nil")
    }
    self.vad = vad
  }

  deinit {
    if let compatibilityStream {
      SherpaOnnxDestroyOnlineStream(compatibilityStream)
    }
    SherpaOnnxDestroyVoiceActivityDetector(vad)
  }

  private func getCompatibilityStream() -> OpaquePointer {
    if let compatibilityStream {
      return compatibilityStream
    }
    guard let stream = SherpaOnnxVoiceActivityDetectorCreateStream(vad) else {
      fatalError("SherpaOnnxVoiceActivityDetectorCreateStream returned nil")
    }
    compatibilityStream = stream
    return stream
  }

  public func sampleRate() -> Int {
    return Int(SherpaOnnxVoiceActivityDetectorSampleRate(vad))
  }

  public func createStream() -> SherpaOnnxOnlineStreamWrapper {
    guard let stream = SherpaOnnxVoiceActivityDetectorCreateStream(vad) else {
      fatalError("SherpaOnnxVoiceActivityDetectorCreateStream returned nil")
    }
    return SherpaOnnxOnlineStreamWrapper(impl: stream)
  }

  public func isReady(stream: SherpaOnnxOnlineStreamWrapper) -> Bool {
    return SherpaOnnxVoiceActivityDetectorIsReady(vad, stream.impl) == 1
  }

  public func process(stream: SherpaOnnxOnlineStreamWrapper) {
    SherpaOnnxVoiceActivityDetectorProcess(vad, stream.impl)
  }

  public func isEmpty(stream: SherpaOnnxOnlineStreamWrapper) -> Bool {
    return SherpaOnnxVoiceActivityDetectorEmptyWithStream(vad, stream.impl) == 1
  }

  public func isSpeechDetected(stream: SherpaOnnxOnlineStreamWrapper) -> Bool {
    return SherpaOnnxVoiceActivityDetectorDetectedWithStream(vad, stream.impl) == 1
  }

  public func pop(stream: SherpaOnnxOnlineStreamWrapper) {
    SherpaOnnxVoiceActivityDetectorPopWithStream(vad, stream.impl)
  }

  public func front(stream: SherpaOnnxOnlineStreamWrapper) -> SherpaOnnxSpeechSegmentWrapper {
    guard let p = SherpaOnnxVoiceActivityDetectorFrontWithStream(vad, stream.impl) else {
      fatalError("SherpaOnnxVoiceActivityDetectorFrontWithStream returned nil")
    }
    return SherpaOnnxSpeechSegmentWrapper(p: p)
  }

  public func reset(stream: SherpaOnnxOnlineStreamWrapper) {
    SherpaOnnxVoiceActivityDetectorResetWithStream(vad, stream.impl)
  }

  public func flush(stream: SherpaOnnxOnlineStreamWrapper) {
    SherpaOnnxVoiceActivityDetectorFlushWithStream(vad, stream.impl)
  }

  // Keep the original detector-wide Swift interface source-compatible while
  // routing it through the stream-scoped C API.
  @available(
    *, deprecated, message: "Use acceptWaveform(samples:sampleRate:) on a VAD stream instead."
  )
  public func acceptWaveform(samples: [Float]) {
    let stream = getCompatibilityStream()
    SherpaOnnxOnlineStreamAcceptWaveform(
      stream, Int32(sampleRate()), samples, Int32(samples.count))
    while SherpaOnnxVoiceActivityDetectorIsReady(vad, stream) == 1 {
      SherpaOnnxVoiceActivityDetectorProcess(vad, stream)
    }
  }

  @available(*, deprecated, message: "Use isEmpty(stream:) instead.")
  public func isEmpty() -> Bool {
    let stream = getCompatibilityStream()
    return SherpaOnnxVoiceActivityDetectorEmptyWithStream(vad, stream) == 1
  }

  @available(*, deprecated, message: "Use isSpeechDetected(stream:) instead.")
  public func isSpeechDetected() -> Bool {
    let stream = getCompatibilityStream()
    return SherpaOnnxVoiceActivityDetectorDetectedWithStream(vad, stream) == 1
  }

  @available(*, deprecated, message: "Use pop(stream:) instead.")
  public func pop() {
    let stream = getCompatibilityStream()
    SherpaOnnxVoiceActivityDetectorPopWithStream(vad, stream)
  }

  @available(*, deprecated, message: "Use stream-scoped segment management instead.")
  public func clear() {
    let stream = getCompatibilityStream()
    SherpaOnnxVoiceActivityDetectorClearWithStream(vad, stream)
  }

  @available(*, deprecated, message: "Use front(stream:) instead.")
  public func front() -> SherpaOnnxSpeechSegmentWrapper {
    let stream = getCompatibilityStream()
    guard let p = SherpaOnnxVoiceActivityDetectorFrontWithStream(vad, stream) else {
      fatalError("SherpaOnnxVoiceActivityDetectorFrontWithStream returned nil")
    }
    return SherpaOnnxSpeechSegmentWrapper(p: p)
  }

  @available(*, deprecated, message: "Use reset(stream:) instead.")
  public func reset() {
    let stream = getCompatibilityStream()
    SherpaOnnxVoiceActivityDetectorResetWithStream(vad, stream)
  }

  @available(*, deprecated, message: "Use flush(stream:) instead.")
  public func flush() {
    let stream = getCompatibilityStream()
    SherpaOnnxVoiceActivityDetectorFlushWithStream(vad, stream)
  }

}

// offline tts
public func sherpaOnnxOfflineTtsVitsModelConfig(
  model: String = "",
  lexicon: String = "",
  tokens: String = "",
  /// Deprecated. Ignored since v2.0.0. Use lexicon or phonemeCodepoints instead.
  dataDir: String = "",
  noiseScale: Float = 0.667,
  noiseScaleW: Float = 0.8,
  lengthScale: Float = 1.0,
  dictDir: String = ""
) -> SherpaOnnxOfflineTtsVitsModelConfig {
  return SherpaOnnxOfflineTtsVitsModelConfig(
    model: toCPointer(model),
    lexicon: toCPointer(lexicon),
    tokens: toCPointer(tokens),
    data_dir: toCPointer(dataDir),
    noise_scale: noiseScale,
    noise_scale_w: noiseScaleW,
    length_scale: lengthScale,
    dict_dir: toCPointer(dictDir)
  )
}

public func sherpaOnnxOfflineTtsMatchaModelConfig(
  acousticModel: String = "",
  vocoder: String = "",
  lexicon: String = "",
  tokens: String = "",
  /// Deprecated. Ignored since v2.0.0. Use lexicon or phonemeCodepoints instead.
  dataDir: String = "",
  noiseScale: Float = 0.667,
  lengthScale: Float = 1.0,
  dictDir: String = ""
) -> SherpaOnnxOfflineTtsMatchaModelConfig {
  return SherpaOnnxOfflineTtsMatchaModelConfig(
    acoustic_model: toCPointer(acousticModel),
    vocoder: toCPointer(vocoder),
    lexicon: toCPointer(lexicon),
    tokens: toCPointer(tokens),
    data_dir: toCPointer(dataDir),
    noise_scale: noiseScale,
    length_scale: lengthScale,
    dict_dir: toCPointer(dictDir)
  )
}

public func sherpaOnnxOfflineTtsKokoroModelConfig(
  model: String = "",
  voices: String = "",
  tokens: String = "",
  /// Deprecated. Ignored since v2.0.0. Use lexicon or phonemeCodepoints instead.
  dataDir: String = "",
  lengthScale: Float = 1.0,
  dictDir: String = "",
  lexicon: String = "",
  lang: String = ""
) -> SherpaOnnxOfflineTtsKokoroModelConfig {
  return SherpaOnnxOfflineTtsKokoroModelConfig(
    model: toCPointer(model),
    voices: toCPointer(voices),
    tokens: toCPointer(tokens),
    data_dir: toCPointer(dataDir),
    length_scale: lengthScale,
    dict_dir: toCPointer(dictDir),
    lexicon: toCPointer(lexicon),
    lang: toCPointer(lang)
  )
}

public func sherpaOnnxOfflineTtsKittenModelConfig(
  model: String = "",
  voices: String = "",
  tokens: String = "",
  /// Deprecated. Ignored since v2.0.0. Use lexicon or phonemeCodepoints instead.
  dataDir: String = "",
  lengthScale: Float = 1.0,
  lexicon: String = ""
) -> SherpaOnnxOfflineTtsKittenModelConfig {
  return SherpaOnnxOfflineTtsKittenModelConfig(
    model: toCPointer(model),
    voices: toCPointer(voices),
    tokens: toCPointer(tokens),
    data_dir: toCPointer(dataDir),
    length_scale: lengthScale,
    lexicon: toCPointer(lexicon)
  )
}

public func sherpaOnnxOfflineTtsZipvoiceModelConfig(
  tokens: String = "",
  encoder: String = "",
  decoder: String = "",
  vocoder: String = "",
  /// Deprecated. Ignored since v2.0.0. Use lexicon or phonemeCodepoints instead.
  dataDir: String = "",
  lexicon: String = "",
  featScale: Float = 0.1,
  tShift: Float = 0.5,
  targetRms: Float = 0.1,
  guidanceScale: Float = 1.0
) -> SherpaOnnxOfflineTtsZipvoiceModelConfig {
  return SherpaOnnxOfflineTtsZipvoiceModelConfig(
    tokens: toCPointer(tokens),
    encoder: toCPointer(encoder),
    decoder: toCPointer(decoder),
    vocoder: toCPointer(vocoder),
    data_dir: toCPointer(dataDir),
    lexicon: toCPointer(lexicon),
    feat_scale: featScale,
    t_shift: tShift,
    target_rms: targetRms,
    guidance_scale: guidanceScale
  )
}

public func sherpaOnnxOfflineTtsPocketModelConfig(
  lmFlow: String = "",
  lmMain: String = "",
  encoder: String = "",
  decoder: String = "",
  textConditioner: String = "",
  vocabJson: String = "",
  tokenScoresJson: String = "",
  voiceEmbeddingCacheCapacity: Int = 50
) -> SherpaOnnxOfflineTtsPocketModelConfig {
  return SherpaOnnxOfflineTtsPocketModelConfig(
    lm_flow: toCPointer(lmFlow),
    lm_main: toCPointer(lmMain),
    encoder: toCPointer(encoder),
    decoder: toCPointer(decoder),
    text_conditioner: toCPointer(textConditioner),
    vocab_json: toCPointer(vocabJson),
    token_scores_json: toCPointer(tokenScoresJson),
    voice_embedding_cache_capacity: Int32(voiceEmbeddingCacheCapacity)
  )
}

public func sherpaOnnxOfflineTtsSupertonicModelConfig(
  durationPredictor: String = "",
  textEncoder: String = "",
  vectorEstimator: String = "",
  vocoder: String = "",
  ttsJson: String = "",
  unicodeIndexer: String = "",
  voiceStyle: String = ""
) -> SherpaOnnxOfflineTtsSupertonicModelConfig {
  return SherpaOnnxOfflineTtsSupertonicModelConfig(
    duration_predictor: toCPointer(durationPredictor),
    text_encoder: toCPointer(textEncoder),
    vector_estimator: toCPointer(vectorEstimator),
    vocoder: toCPointer(vocoder),
    tts_json: toCPointer(ttsJson),
    unicode_indexer: toCPointer(unicodeIndexer),
    voice_style: toCPointer(voiceStyle)
  )
}

public func sherpaOnnxOfflineTtsModelConfig(
  vits: SherpaOnnxOfflineTtsVitsModelConfig = sherpaOnnxOfflineTtsVitsModelConfig(),
  matcha: SherpaOnnxOfflineTtsMatchaModelConfig = sherpaOnnxOfflineTtsMatchaModelConfig(),
  kokoro: SherpaOnnxOfflineTtsKokoroModelConfig = sherpaOnnxOfflineTtsKokoroModelConfig(),
  numThreads: Int = 1,
  debug: Int = 0,
  provider: String = "cpu",
  kitten: SherpaOnnxOfflineTtsKittenModelConfig = sherpaOnnxOfflineTtsKittenModelConfig(),
  zipvoice: SherpaOnnxOfflineTtsZipvoiceModelConfig = sherpaOnnxOfflineTtsZipvoiceModelConfig(),
  pocket: SherpaOnnxOfflineTtsPocketModelConfig = sherpaOnnxOfflineTtsPocketModelConfig(),
  supertonic: SherpaOnnxOfflineTtsSupertonicModelConfig =
    sherpaOnnxOfflineTtsSupertonicModelConfig()
) -> SherpaOnnxOfflineTtsModelConfig {
  return SherpaOnnxOfflineTtsModelConfig(
    vits: vits,
    num_threads: Int32(numThreads),
    debug: Int32(debug),
    provider: toCPointer(provider),
    matcha: matcha,
    kokoro: kokoro,
    kitten: kitten,
    zipvoice: zipvoice,
    pocket: pocket,
    supertonic: supertonic
  )
}

public func sherpaOnnxOfflineTtsConfig(
  model: SherpaOnnxOfflineTtsModelConfig,
  ruleFsts: String = "",
  ruleFars: String = "",
  maxNumSentences: Int = 1,
  silenceScale: Float = 0.2
) -> SherpaOnnxOfflineTtsConfig {
  return SherpaOnnxOfflineTtsConfig(
    model: model,
    rule_fsts: toCPointer(ruleFsts),
    max_num_sentences: Int32(maxNumSentences),
    rule_fars: toCPointer(ruleFars),
    silence_scale: silenceScale
  )
}

public class SherpaOnnxWaveWrapper {
  public let wave: UnsafePointer<SherpaOnnxWave>!

  public class func readWave(filename: String) -> SherpaOnnxWaveWrapper {
    let wave = SherpaOnnxReadWave(toCPointer(filename))
    return SherpaOnnxWaveWrapper(wave: wave)
  }

  public init(wave: UnsafePointer<SherpaOnnxWave>!) {
    self.wave = wave
  }

  deinit {
    if let wave {
      SherpaOnnxFreeWave(wave)
    }
  }

  public var numSamples: Int {
    return Int(wave.pointee.num_samples)
  }

  public var sampleRate: Int {
    return Int(wave.pointee.sample_rate)
  }

  public var samples: [Float] {
    if numSamples == 0 {
      return []
    } else {
      return [Float](UnsafeBufferPointer(start: wave.pointee.samples, count: numSamples))
    }
  }
}

public class SherpaOnnxGeneratedAudioWrapper {
  /// A pointer to the underlying counterpart in C.
  ///
  /// nil when generation failed — for instance when both `phonemeCodepoints`
  /// and `tokens` were set, which the C API rejects with a warning. The
  /// accessors below then report empty audio instead of crashing.
  public let audio: UnsafePointer<SherpaOnnxGeneratedAudio>?

  public init(audio: UnsafePointer<SherpaOnnxGeneratedAudio>?) {
    self.audio = audio
  }

  deinit {
    if let audio {
      SherpaOnnxDestroyOfflineTtsGeneratedAudio(audio)
    }
  }

  public var n: Int32 {
    return audio?.pointee.n ?? 0
  }

  public var sampleRate: Int32 {
    return audio?.pointee.sample_rate ?? 0
  }

  public var samples: [Float] {
    guard let audio, let p = audio.pointee.samples else {
      return []
    }
    return [Float](UnsafeBufferPointer(start: p, count: Int(n)))
  }

  public func save(filename: String) -> Int32 {
    guard let audio else { return -1 }
    return SherpaOnnxWriteWave(audio.pointee.samples, n, sampleRate, toCPointer(filename))
  }
}

public typealias TtsCallbackWithArg = (
  @convention(c) (
    UnsafePointer<Float>?,  // const float* samples
    Int32,  // int32_t n
    UnsafeMutableRawPointer?  // void *arg
  ) -> Int32
)?

public class SherpaOnnxCallbackPair {
  public var cb: TtsCallbackWithArg
  public var arg: UnsafeMutableRawPointer?
  public init(cb: TtsCallbackWithArg, arg: UnsafeMutableRawPointer?) {
    self.cb = cb
    self.arg = arg
  }
}

public typealias TtsProgressCallbackWithArg =
  @convention(c) (
    UnsafePointer<Float>?, Int32, Float, UnsafeMutableRawPointer?
  ) -> Int32

public struct SherpaOnnxGenerationConfigSwift {
  public init(
    silenceScale: Float = 0.2, speed: Float = 1.0, sid: Int = 0, referenceAudio: [Float] = [],
    referenceSampleRate: Int = 0, referenceText: String = "", numSteps: Int = 5,
    extra: [String: Any] = [:], phonemeCodepoints: [[Int32]] = [], tokens: [[String]] = []
  ) {
    self.silenceScale = silenceScale
    self.speed = speed
    self.sid = sid
    self.referenceAudio = referenceAudio
    self.referenceSampleRate = referenceSampleRate
    self.referenceText = referenceText
    self.numSteps = numSteps
    self.extra = extra
    self.phonemeCodepoints = phonemeCodepoints
    self.tokens = tokens
  }

  public var silenceScale: Float = 0.2
  public var speed: Float = 1.0
  public var sid: Int = 0
  public var referenceAudio: [Float] = []
  public var referenceSampleRate: Int = 0
  public var referenceText: String = ""
  public var numSteps: Int = 5
  public var extra: [String: Any] = [:]  // Any can be String, Int, Float, Double

  /// Pre-phonemized input as Unicode codepoints. Each inner array is one
  /// sentence. When set, it is used in place of the text argument; leave
  /// empty to use text with a lexicon. Mutually exclusive with `tokens`.
  public var phonemeCodepoints: [[Int32]] = []

  /// Pre-tokenized input, e.g. Chinese pinyin like "zhong1". Each inner array
  /// is one sentence. Mutually exclusive with `phonemeCodepoints`.
  public var tokens: [[String]] = []

  /// Convert the extra dictionary into a JSON string
  public func extraJsonString() -> String {
    var jsonCompatible: [String: Any] = [:]

    for (key, value) in extra {
      switch value {
      case let v as String:
        jsonCompatible[key] = v
      case let v as Int:
        jsonCompatible[key] = v
      case let v as Float:
        jsonCompatible[key] = v
      case let v as Double:
        jsonCompatible[key] = v
      default:
        // ignore unsupported types
        print("Warning: unsupported type for key '\(key)' in extra")
      }
    }

    guard let data = try? JSONSerialization.data(withJSONObject: jsonCompatible, options: []),
      let json = String(data: data, encoding: .utf8)
    else {
      return "{}"
    }

    return json
  }
}
final class SherpaOnnxGenerationConfigC {
  /// The underlying C struct
  var cConfig: SherpaOnnxGenerationConfig

  /// Storage for reference audio so the pointer stays valid during the C call
  private let referenceAudioStorage: [Float]

  /// Extra JSON string for C API
  let extraJson: String

  /// Flattened phoneme codepoints and per-sentence lengths; the pointers in
  /// cConfig point into these buffers for the duration of the C call.
  private let codepointsStorage: [Int32]
  private let codepointsLensStorage: [Int32]

  /// C strings for the flattened token array and the char** array pointing at
  /// them; freed in deinit.
  private let tokenStrings: [UnsafeMutablePointer<Int8>?]
  private let tokenPtrsStorage: UnsafeMutablePointer<UnsafePointer<Int8>?>?
  private let tokenLensStorage: [Int32]

  init(_ swiftConfig: SherpaOnnxGenerationConfigSwift) {
    let referenceAudio = swiftConfig.referenceAudio

    let extraJson = swiftConfig.extraJsonString()
    self.extraJson = extraJson

    self.referenceAudioStorage = referenceAudio

    // Flatten phoneme codepoints; the C API takes a flat array plus the
    // length of each sentence.
    var flatCodepoints: [Int32] = []
    var codepointLens: [Int32] = []
    for sentence in swiftConfig.phonemeCodepoints {
      codepointLens.append(Int32(sentence.count))
      flatCodepoints.append(contentsOf: sentence)
    }
    self.codepointsStorage = flatCodepoints
    self.codepointsLensStorage = codepointLens

    // Flatten tokens the same way; each token becomes a C string and the
    // char** array points at them.
    var tokenStrings: [UnsafeMutablePointer<Int8>?] = []
    var tokenLens: [Int32] = []
    for sentence in swiftConfig.tokens {
      tokenLens.append(Int32(sentence.count))
      for token in sentence {
        tokenStrings.append(strdup(token))
      }
    }
    self.tokenStrings = tokenStrings
    self.tokenLensStorage = tokenLens

    var tokenPtrs: UnsafeMutablePointer<UnsafePointer<Int8>?>? = nil
    if !tokenStrings.isEmpty {
      tokenPtrs = .allocate(capacity: tokenStrings.count)
      for (i, p) in tokenStrings.enumerated() {
        tokenPtrs!.advanced(by: i).initialize(to: UnsafePointer(p))
      }
    }
    self.tokenPtrsStorage = tokenPtrs

    let hasCodepoints = !codepointLens.isEmpty && !flatCodepoints.isEmpty
    let hasTokens = !tokenLens.isEmpty && !tokenStrings.isEmpty

    self.cConfig = self.referenceAudioStorage.withUnsafeBufferPointer { buffer in
      flatCodepoints.withUnsafeBufferPointer { codepointsBuf in
        codepointLens.withUnsafeBufferPointer { codepointsLensBuf in
          tokenLens.withUnsafeBufferPointer { tokenLensBuf in
            SherpaOnnxGenerationConfig(
              silence_scale: swiftConfig.silenceScale,
              speed: swiftConfig.speed,
              sid: Int32(swiftConfig.sid),
              reference_audio: buffer.count > 0 ? buffer.baseAddress : nil,
              reference_audio_len: Int32(buffer.count),
              reference_sample_rate: Int32(swiftConfig.referenceSampleRate),
              reference_text: toCPointer(swiftConfig.referenceText),
              num_steps: Int32(swiftConfig.numSteps),
              extra: toCPointer(extraJson),
              phoneme_codepoints: hasCodepoints ? codepointsBuf.baseAddress : nil,
              phoneme_codepoints_lens: hasCodepoints ? codepointsLensBuf.baseAddress : nil,
              phoneme_codepoints_num_sentences: Int32(codepointLens.count),
              tokens: hasTokens ? UnsafePointer(tokenPtrs!) : nil,
              tokens_lens: hasTokens ? tokenLensBuf.baseAddress : nil,
              tokens_num_sentences: Int32(tokenLens.count)
            )
          }
        }
      }
    }
  }

  deinit {
    for p in tokenStrings {
      if let p {
        free(p)
      }
    }
    tokenPtrsStorage?.deallocate()
  }
}

public class SherpaOnnxOfflineTtsWrapper {
  /// A pointer to the underlying counterpart in C
  public let tts: OpaquePointer!

  /// Whether the model is a Supertonic TTS model
  public let isSupertonic: Bool

  /// The sample rate of the generated audio
  public var sampleRate: Int32 {
    return SherpaOnnxOfflineTtsSampleRate(tts)
  }

  /// The number of speakers supported by the model
  public var numSpeakers: Int32 {
    return SherpaOnnxOfflineTtsNumSpeakers(tts)
  }

  /// The language/voice of the model, e.g., "en-us". Empty if not available.
  public var lang: String {
    guard let p = SherpaOnnxOfflineTtsLang(tts) else { return "" }
    let ans = String(cString: p)
    SherpaOnnxDestroyOfflineTtsLang(p)
    return ans
  }

  /// Constructor taking a model config
  public init(
    config: UnsafePointer<SherpaOnnxOfflineTtsConfig>!
  ) {
    isSupertonic =
      config.pointee.model.supertonic.duration_predictor != nil
      && config.pointee.model.supertonic.duration_predictor.pointee != 0
    tts = SherpaOnnxCreateOfflineTts(config)
  }

  deinit {
    if let tts {
      SherpaOnnxDestroyOfflineTts(tts)
    }
  }

  public func generate(text: String, sid: Int = 0, speed: Float = 1.0)
    -> SherpaOnnxGeneratedAudioWrapper
  {
    let config = SherpaOnnxGenerationConfigSwift(speed: speed, sid: sid)
    return generateWithConfig(text: text, config: config, callback: nil, arg: nil)
  }

  public func generateWithCallbackWithArg(
    text: String, callback: TtsCallbackWithArg, arg: UnsafeMutableRawPointer, sid: Int = 0,
    speed: Float = 1.0
  ) -> SherpaOnnxGeneratedAudioWrapper {
    let config = SherpaOnnxGenerationConfigSwift(speed: speed, sid: sid)

    let pair = SherpaOnnxCallbackPair(cb: callback, arg: arg)
    let unmanaged = Unmanaged.passRetained(pair)
    let wrapper: TtsProgressCallbackWithArg = { samples, n, progress, rawArg in
      let p = Unmanaged<SherpaOnnxCallbackPair>.fromOpaque(rawArg!).takeUnretainedValue()
      return p.cb!(samples, n, p.arg)
    }
    let result = generateWithConfig(
      text: text, config: config, callback: wrapper, arg: unmanaged.toOpaque())
    unmanaged.release()
    return result
  }

  public func generateWithConfig(
    text: String,
    config: SherpaOnnxGenerationConfigSwift,
    callback: TtsProgressCallbackWithArg?,
    arg: UnsafeMutableRawPointer?
  ) -> SherpaOnnxGeneratedAudioWrapper {
    let bridge = SherpaOnnxGenerationConfigC(config)

    let audio: UnsafePointer<SherpaOnnxGeneratedAudio>? =
      withUnsafePointer(to: &bridge.cConfig) { configPtr in
        SherpaOnnxOfflineTtsGenerateWithConfig(
          tts,
          toCPointer(text),
          configPtr,
          callback,
          arg
        )
      }

    return SherpaOnnxGeneratedAudioWrapper(audio: audio)
  }

}

// spoken language identification

public func sherpaOnnxSpokenLanguageIdentificationWhisperConfig(
  encoder: String,
  decoder: String,
  tailPaddings: Int = -1
) -> SherpaOnnxSpokenLanguageIdentificationWhisperConfig {
  return SherpaOnnxSpokenLanguageIdentificationWhisperConfig(
    encoder: toCPointer(encoder),
    decoder: toCPointer(decoder),
    tail_paddings: Int32(tailPaddings))
}

public func sherpaOnnxSpokenLanguageIdentificationConfig(
  whisper: SherpaOnnxSpokenLanguageIdentificationWhisperConfig,
  numThreads: Int = 1,
  debug: Int = 0,
  provider: String = "cpu"
) -> SherpaOnnxSpokenLanguageIdentificationConfig {
  return SherpaOnnxSpokenLanguageIdentificationConfig(
    whisper: whisper,
    num_threads: Int32(numThreads),
    debug: Int32(debug),
    provider: toCPointer(provider))
}

public class SherpaOnnxSpokenLanguageIdentificationResultWrapper {
  /// A pointer to the underlying counterpart in C
  public let result: UnsafePointer<SherpaOnnxSpokenLanguageIdentificationResult>!

  /// Return the detected language.
  /// en for English
  /// zh for Chinese
  /// es for Spanish
  /// de for German
  /// etc.
  public var lang: String {
    return String(cString: result.pointee.lang)
  }

  public init(result: UnsafePointer<SherpaOnnxSpokenLanguageIdentificationResult>!) {
    self.result = result
  }

  deinit {
    if let result {
      SherpaOnnxDestroySpokenLanguageIdentificationResult(result)
    }
  }
}

public class SherpaOnnxSpokenLanguageIdentificationWrapper {
  /// A pointer to the underlying counterpart in C
  public let slid: OpaquePointer!

  public init(
    config: UnsafePointer<SherpaOnnxSpokenLanguageIdentificationConfig>!
  ) {
    slid = SherpaOnnxCreateSpokenLanguageIdentification(config)
  }

  deinit {
    if let slid {
      SherpaOnnxDestroySpokenLanguageIdentification(slid)
    }
  }

  public func decode(samples: [Float], sampleRate: Int = 16000)
    -> SherpaOnnxSpokenLanguageIdentificationResultWrapper
  {
    let stream: OpaquePointer! = SherpaOnnxSpokenLanguageIdentificationCreateOfflineStream(slid)
    SherpaOnnxAcceptWaveformOffline(stream, Int32(sampleRate), samples, Int32(samples.count))

    let result: UnsafePointer<SherpaOnnxSpokenLanguageIdentificationResult>? =
      SherpaOnnxSpokenLanguageIdentificationCompute(
        slid,
        stream)

    SherpaOnnxDestroyOfflineStream(stream)
    return SherpaOnnxSpokenLanguageIdentificationResultWrapper(result: result)
  }
}

// keyword spotting

public class SherpaOnnxKeywordResultWrapper {
  /// A pointer to the underlying counterpart in C
  public let result: UnsafePointer<SherpaOnnxKeywordResult>!

  public var keyword: String {
    return String(cString: result.pointee.keyword)
  }

  public var count: Int32 {
    return result.pointee.count
  }

  public var tokens: [String] {
    if let tokensPointer = result.pointee.tokens_arr {
      var tokens: [String] = []
      for index in 0..<count {
        if let tokenPointer = tokensPointer[Int(index)] {
          let token = String(cString: tokenPointer)
          tokens.append(token)
        }
      }
      return tokens
    } else {
      let tokens: [String] = []
      return tokens
    }
  }

  public init(result: UnsafePointer<SherpaOnnxKeywordResult>!) {
    self.result = result
  }

  deinit {
    if let result {
      SherpaOnnxDestroyKeywordResult(result)
    }
  }
}

public func sherpaOnnxKeywordSpotterConfig(
  featConfig: SherpaOnnxFeatureConfig,
  modelConfig: SherpaOnnxOnlineModelConfig,
  keywordsFile: String,
  maxActivePaths: Int = 4,
  numTrailingBlanks: Int = 1,
  keywordsScore: Float = 1.0,
  keywordsThreshold: Float = 0.25,
  keywordsBuf: String = "",
  keywordsBufSize: Int = 0
) -> SherpaOnnxKeywordSpotterConfig {
  return SherpaOnnxKeywordSpotterConfig(
    feat_config: featConfig,
    model_config: modelConfig,
    max_active_paths: Int32(maxActivePaths),
    num_trailing_blanks: Int32(numTrailingBlanks),
    keywords_score: keywordsScore,
    keywords_threshold: keywordsThreshold,
    keywords_file: toCPointer(keywordsFile),
    keywords_buf: toCPointer(keywordsBuf),
    keywords_buf_size: Int32(keywordsBufSize)
  )
}

public class SherpaOnnxKeywordSpotterWrapper {
  /// A pointer to the underlying counterpart in C
  public let spotter: OpaquePointer!
  public var stream: OpaquePointer!

  public init(
    config: UnsafePointer<SherpaOnnxKeywordSpotterConfig>!
  ) {
    spotter = SherpaOnnxCreateKeywordSpotter(config)
    stream = SherpaOnnxCreateKeywordStream(spotter)
  }

  deinit {
    if let stream {
      SherpaOnnxDestroyOnlineStream(stream)
    }

    if let spotter {
      SherpaOnnxDestroyKeywordSpotter(spotter)
    }
  }

  public func acceptWaveform(samples: [Float], sampleRate: Int = 16000) {
    SherpaOnnxOnlineStreamAcceptWaveform(stream, Int32(sampleRate), samples, Int32(samples.count))
  }

  public func isReady() -> Bool {
    return SherpaOnnxIsKeywordStreamReady(spotter, stream) == 1 ? true : false
  }

  public func decode() {
    SherpaOnnxDecodeKeywordStream(spotter, stream)
  }

  public func reset() {
    SherpaOnnxResetKeywordStream(spotter, stream)
  }

  public func getResult() -> SherpaOnnxKeywordResultWrapper {
    let result: UnsafePointer<SherpaOnnxKeywordResult>? = SherpaOnnxGetKeywordResult(
      spotter, stream)
    return SherpaOnnxKeywordResultWrapper(result: result)
  }

  /// Signal that no more audio samples would be available.
  /// After this call, you cannot call acceptWaveform() any more.
  public func inputFinished() {
    SherpaOnnxOnlineStreamInputFinished(stream)
  }
}

// Punctuation

public func sherpaOnnxOfflinePunctuationModelConfig(
  ctTransformer: String,
  numThreads: Int = 1,
  debug: Int = 0,
  provider: String = "cpu"
) -> SherpaOnnxOfflinePunctuationModelConfig {
  return SherpaOnnxOfflinePunctuationModelConfig(
    ct_transformer: toCPointer(ctTransformer),
    num_threads: Int32(numThreads),
    debug: Int32(debug),
    provider: toCPointer(provider)
  )
}

public func sherpaOnnxOfflinePunctuationConfig(
  model: SherpaOnnxOfflinePunctuationModelConfig
) -> SherpaOnnxOfflinePunctuationConfig {
  return SherpaOnnxOfflinePunctuationConfig(
    model: model
  )
}

public class SherpaOnnxOfflinePunctuationWrapper {
  /// A pointer to the underlying counterpart in C
  public let ptr: OpaquePointer!

  /// Constructor taking a model config
  public init(
    config: UnsafePointer<SherpaOnnxOfflinePunctuationConfig>!
  ) {
    ptr = SherpaOnnxCreateOfflinePunctuation(config)
  }

  deinit {
    if let ptr {
      SherpaOnnxDestroyOfflinePunctuation(ptr)
    }
  }

  public func addPunct(text: String) -> String {
    let cText = SherpaOfflinePunctuationAddPunct(ptr, toCPointer(text))
    let ans = String(cString: cText!)
    SherpaOfflinePunctuationFreeText(cText)
    return ans
  }
}

public func sherpaOnnxOnlinePunctuationModelConfig(
  cnnBiLstm: String,
  bpeVocab: String,
  numThreads: Int = 1,
  debug: Int = 0,
  provider: String = "cpu"
) -> SherpaOnnxOnlinePunctuationModelConfig {
  return SherpaOnnxOnlinePunctuationModelConfig(
    cnn_bilstm: toCPointer(cnnBiLstm),
    bpe_vocab: toCPointer(bpeVocab),
    num_threads: Int32(numThreads),
    debug: Int32(debug),
    provider: toCPointer(provider))
}

public func sherpaOnnxOnlinePunctuationConfig(
  model: SherpaOnnxOnlinePunctuationModelConfig
) -> SherpaOnnxOnlinePunctuationConfig {
  return SherpaOnnxOnlinePunctuationConfig(model: model)
}

public class SherpaOnnxOnlinePunctuationWrapper {
  /// A pointer to the underlying counterpart in C
  public let ptr: OpaquePointer!

  /// Constructor taking a model config
  public init(
    config: UnsafePointer<SherpaOnnxOnlinePunctuationConfig>!
  ) {
    ptr = SherpaOnnxCreateOnlinePunctuation(config)
  }

  deinit {
    if let ptr {
      SherpaOnnxDestroyOnlinePunctuation(ptr)
    }
  }

  public func addPunct(text: String) -> String {
    let cText = SherpaOnnxOnlinePunctuationAddPunct(ptr, toCPointer(text))
    let ans = String(cString: cText!)
    SherpaOnnxOnlinePunctuationFreeText(cText)
    return ans
  }
}

public func sherpaOnnxOfflineSpeakerSegmentationPyannoteModelConfig(
  model: String,
  windowShiftRatio: Float = 0.1
) -> SherpaOnnxOfflineSpeakerSegmentationPyannoteModelConfig {
  return SherpaOnnxOfflineSpeakerSegmentationPyannoteModelConfig(
    model: toCPointer(model),
    window_shift_ratio: windowShiftRatio)
}

public func sherpaOnnxOfflineSpeakerSegmentationModelConfig(
  pyannote: SherpaOnnxOfflineSpeakerSegmentationPyannoteModelConfig,
  numThreads: Int = 1,
  debug: Int = 0,
  provider: String = "cpu"
) -> SherpaOnnxOfflineSpeakerSegmentationModelConfig {
  return SherpaOnnxOfflineSpeakerSegmentationModelConfig(
    pyannote: pyannote,
    num_threads: Int32(numThreads),
    debug: Int32(debug),
    provider: toCPointer(provider)
  )
}

public func sherpaOnnxFastClusteringConfig(
  numClusters: Int = -1, threshold: Float = 0.5, computeConfidence: Bool = false
)
  -> SherpaOnnxFastClusteringConfig
{
  return SherpaOnnxFastClusteringConfig(
    num_clusters: Int32(numClusters), threshold: threshold,
    compute_confidence: computeConfidence ? 1 : 0)
}

public func sherpaOnnxSpeakerEmbeddingExtractorConfig(
  model: String,
  numThreads: Int = 1,
  debug: Int = 0,
  provider: String = "cpu"
) -> SherpaOnnxSpeakerEmbeddingExtractorConfig {
  return SherpaOnnxSpeakerEmbeddingExtractorConfig(
    model: toCPointer(model),
    num_threads: Int32(numThreads),
    debug: Int32(debug),
    provider: toCPointer(provider)
  )
}

public func sherpaOnnxOfflineSpeakerDiarizationConfig(
  segmentation: SherpaOnnxOfflineSpeakerSegmentationModelConfig,
  embedding: SherpaOnnxSpeakerEmbeddingExtractorConfig,
  clustering: SherpaOnnxFastClusteringConfig,
  minDurationOn: Float = 0.3,
  minDurationOff: Float = 0.5
) -> SherpaOnnxOfflineSpeakerDiarizationConfig {
  return SherpaOnnxOfflineSpeakerDiarizationConfig(
    segmentation: segmentation,
    embedding: embedding,
    clustering: clustering,
    min_duration_on: minDurationOn,
    min_duration_off: minDurationOff
  )
}

public struct SherpaOnnxOfflineSpeakerDiarizationSegmentWrapper {
  public var start: Float = 0
  public var end: Float = 0
  public var speaker: Int = 0
}

public class SherpaOnnxOfflineSpeakerDiarizationWrapper {
  /// A pointer to the underlying counterpart in C
  public let impl: OpaquePointer!

  public init(
    config: UnsafePointer<SherpaOnnxOfflineSpeakerDiarizationConfig>!
  ) {
    impl = SherpaOnnxCreateOfflineSpeakerDiarization(config)
  }

  deinit {
    if let impl {
      SherpaOnnxDestroyOfflineSpeakerDiarization(impl)
    }
  }

  public var sampleRate: Int {
    return Int(SherpaOnnxOfflineSpeakerDiarizationGetSampleRate(impl))
  }

  // only config.clustering is used. All other fields are ignored
  public func setConfig(config: UnsafePointer<SherpaOnnxOfflineSpeakerDiarizationConfig>!) {
    SherpaOnnxOfflineSpeakerDiarizationSetConfig(impl, config)
  }

  public func process(samples: [Float]) -> [SherpaOnnxOfflineSpeakerDiarizationSegmentWrapper] {
    let result = SherpaOnnxOfflineSpeakerDiarizationProcess(
      impl, samples, Int32(samples.count))

    if result == nil {
      return []
    }

    let numSegments = Int(SherpaOnnxOfflineSpeakerDiarizationResultGetNumSegments(result))

    let p: UnsafePointer<SherpaOnnxOfflineSpeakerDiarizationSegment>? =
      SherpaOnnxOfflineSpeakerDiarizationResultSortByStartTime(result)

    if p == nil {
      return []
    }

    var ans: [SherpaOnnxOfflineSpeakerDiarizationSegmentWrapper] = []
    for i in 0..<numSegments {
      ans.append(
        SherpaOnnxOfflineSpeakerDiarizationSegmentWrapper(
          start: p![i].start, end: p![i].end, speaker: Int(p![i].speaker)))
    }

    SherpaOnnxOfflineSpeakerDiarizationDestroySegment(p)
    SherpaOnnxOfflineSpeakerDiarizationDestroyResult(result)

    return ans
  }
}

public class SherpaOnnxOnlineStreamWrapper {
  /// A pointer to the underlying counterpart in C
  public let impl: OpaquePointer!
  public init(impl: OpaquePointer!) {
    self.impl = impl
  }

  deinit {
    if let impl {
      SherpaOnnxDestroyOnlineStream(impl)
    }
  }

  public func setOption(key: String, value: String) {
    SherpaOnnxOnlineStreamSetOption(impl, toCPointer(key), toCPointer(value))
  }

  /// Get a string option of this stream. Returns an empty string if the
  /// option has not been set; use hasOption() to distinguish an unset
  /// option from an empty value.
  public func getOption(key: String) -> String {
    guard let p = SherpaOnnxOnlineStreamGetOption(impl, toCPointer(key)) else {
      return ""
    }
    return String(cString: p)
  }

  /// Check whether an option has been set on this stream.
  public func hasOption(key: String) -> Bool {
    return SherpaOnnxOnlineStreamHasOption(impl, toCPointer(key)) != 0
  }

  public func acceptWaveform(samples: [Float], sampleRate: Int = 16000) {
    SherpaOnnxOnlineStreamAcceptWaveform(impl, Int32(sampleRate), samples, Int32(samples.count))
  }

  public func inputFinished() {
    SherpaOnnxOnlineStreamInputFinished(impl)
  }
}

public class SherpaOnnxSpeakerEmbeddingExtractorWrapper {
  /// A pointer to the underlying counterpart in C
  public let impl: OpaquePointer!

  public init(
    config: UnsafePointer<SherpaOnnxSpeakerEmbeddingExtractorConfig>!
  ) {
    impl = SherpaOnnxCreateSpeakerEmbeddingExtractor(config)
  }

  deinit {
    if let impl {
      SherpaOnnxDestroySpeakerEmbeddingExtractor(impl)
    }
  }

  public var dim: Int {
    return Int(SherpaOnnxSpeakerEmbeddingExtractorDim(impl))
  }

  public func createStream() -> SherpaOnnxOnlineStreamWrapper {
    let newStream = SherpaOnnxSpeakerEmbeddingExtractorCreateStream(impl)
    return SherpaOnnxOnlineStreamWrapper(impl: newStream)
  }

  public func isReady(stream: SherpaOnnxOnlineStreamWrapper) -> Bool {
    return SherpaOnnxSpeakerEmbeddingExtractorIsReady(impl, stream.impl) == 1 ? true : false
  }

  public func compute(stream: SherpaOnnxOnlineStreamWrapper) -> [Float] {
    if !isReady(stream: stream) {
      return []
    }

    let p = SherpaOnnxSpeakerEmbeddingExtractorComputeEmbedding(impl, stream.impl)

    defer {
      SherpaOnnxSpeakerEmbeddingExtractorDestroyEmbedding(p)
    }

    return [Float](UnsafeBufferPointer(start: p, count: dim))
  }
}

public func sherpaOnnxOfflineSpeechDenoiserGtcrnModelConfig(model: String = "")
  -> SherpaOnnxOfflineSpeechDenoiserGtcrnModelConfig
{
  return SherpaOnnxOfflineSpeechDenoiserGtcrnModelConfig(model: toCPointer(model))
}

public func sherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig(
  model: String = "",
  attenuationLimitDb: Float = 0
) -> SherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig {
  return SherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig(
    model: toCPointer(model),
    attenuation_limit_db: attenuationLimitDb)
}

/// Return an instance of SherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig.
///
/// VoxLock keeps the voice of one speaker (the caller) and removes the other
/// voices. The model is from https://github.com/arbazsiddiqui/voxlock
///
/// - Parameters:
///   - enrollModel: Path to the VoxLock enroll model, e.g., enroll.onnx. It
///     runs once on a voice sample of the speaker to keep.
///   - chunkModel: Path to the VoxLock chunk model, e.g., chunk.onnx or
///     chunk_int8.onnx. It runs on each chunk of the audio.
///   - voiceSample: Optional. Path to a wave file with at least 3 seconds of
///     the caller's voice. VoxLock keeps this voice and removes the others.
///     From a longer file, it uses the loudest 3 seconds within the first 30
///     seconds. A file that is shorter or cannot be read is ignored, as if it
///     were empty. If empty or ignored, the voice sample is taken from the
///     input audio: the offline denoiser uses the loudest 3 seconds in the
///     first 15 seconds of the input, and the online denoiser passes the audio
///     through unchanged until 3 seconds of speech have been heard, then uses
///     that speech.
public func sherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig(
  enrollModel: String = "",
  chunkModel: String = "",
  voiceSample: String = ""
) -> SherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig {
  return SherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig(
    enroll_model: toCPointer(enrollModel),
    chunk_model: toCPointer(chunkModel),
    voice_sample: toCPointer(voiceSample))
}

public func sherpaOnnxOfflineSpeechDenoiserModelConfig(
  gtcrn: SherpaOnnxOfflineSpeechDenoiserGtcrnModelConfig =
    sherpaOnnxOfflineSpeechDenoiserGtcrnModelConfig(),
  dpdfnet: SherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig =
    sherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig(),
  voxlock: SherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig =
    sherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig(),
  numThreads: Int = 1,
  provider: String = "cpu",
  debug: Int = 0
) -> SherpaOnnxOfflineSpeechDenoiserModelConfig {
  return SherpaOnnxOfflineSpeechDenoiserModelConfig(
    gtcrn: gtcrn,
    num_threads: Int32(numThreads),
    debug: Int32(debug),
    provider: toCPointer(provider),
    dpdfnet: dpdfnet,
    voxlock: voxlock
  )
}

public func sherpaOnnxOfflineSpeechDenoiserConfig(
  model: SherpaOnnxOfflineSpeechDenoiserModelConfig =
    sherpaOnnxOfflineSpeechDenoiserModelConfig()
) -> SherpaOnnxOfflineSpeechDenoiserConfig {
  return SherpaOnnxOfflineSpeechDenoiserConfig(
    model: model)
}

public class SherpaOnnxDenoisedAudioWrapper {
  /// A pointer to the underlying counterpart in C
  public let audio: UnsafePointer<SherpaOnnxDenoisedAudio>!

  public init(audio: UnsafePointer<SherpaOnnxDenoisedAudio>!) {
    self.audio = audio
  }

  deinit {
    if let audio {
      SherpaOnnxDestroyDenoisedAudio(audio)
    }
  }

  public var n: Int32 {
    guard let audio else {
      return 0
    }
    return audio.pointee.n
  }

  public var sampleRate: Int32 {
    guard let audio else {
      return 0
    }
    return audio.pointee.sample_rate
  }

  public var samples: [Float] {
    guard let audio else {
      return []
    }

    if let p = audio.pointee.samples {
      var samples: [Float] = []
      for index in 0..<n {
        samples.append(p[Int(index)])
      }
      return samples
    } else {
      let samples: [Float] = []
      return samples
    }
  }

  public func save(filename: String) -> Int32 {
    guard let audio else {
      return 0
    }
    return SherpaOnnxWriteWave(audio.pointee.samples, n, sampleRate, toCPointer(filename))
  }
}

public class SherpaOnnxOfflineSpeechDenoiserWrapper {
  /// A pointer to the underlying counterpart in C
  public let impl: OpaquePointer!

  /// Constructor taking a model config
  public init(
    config: UnsafePointer<SherpaOnnxOfflineSpeechDenoiserConfig>!
  ) {
    impl = SherpaOnnxCreateOfflineSpeechDenoiser(config)
  }

  deinit {
    if let impl {
      SherpaOnnxDestroyOfflineSpeechDenoiser(impl)
    }
  }

  public func run(samples: [Float], sampleRate: Int) -> SherpaOnnxDenoisedAudioWrapper {
    let audio: UnsafePointer<SherpaOnnxDenoisedAudio>? = SherpaOnnxOfflineSpeechDenoiserRun(
      impl, samples, Int32(samples.count), Int32(sampleRate))

    return SherpaOnnxDenoisedAudioWrapper(audio: audio)
  }

  public var sampleRate: Int {
    return Int(SherpaOnnxOfflineSpeechDenoiserGetSampleRate(impl))
  }
}

public func sherpaOnnxOnlineSpeechDenoiserConfig(
  model: SherpaOnnxOfflineSpeechDenoiserModelConfig =
    sherpaOnnxOfflineSpeechDenoiserModelConfig()
) -> SherpaOnnxOnlineSpeechDenoiserConfig {
  return SherpaOnnxOnlineSpeechDenoiserConfig(model: model)
}

public class SherpaOnnxOnlineSpeechDenoiserWrapper {
  public let impl: OpaquePointer!

  public init(
    config: UnsafePointer<SherpaOnnxOnlineSpeechDenoiserConfig>!
  ) {
    impl = SherpaOnnxCreateOnlineSpeechDenoiser(config)
  }

  deinit {
    if let impl {
      SherpaOnnxDestroyOnlineSpeechDenoiser(impl)
    }
  }

  public func run(samples: [Float], sampleRate: Int) -> SherpaOnnxDenoisedAudioWrapper {
    let audio: UnsafePointer<SherpaOnnxDenoisedAudio>? = SherpaOnnxOnlineSpeechDenoiserRun(
      impl, samples, Int32(samples.count), Int32(sampleRate))
    return SherpaOnnxDenoisedAudioWrapper(audio: audio)
  }

  public func flush() -> SherpaOnnxDenoisedAudioWrapper {
    let audio: UnsafePointer<SherpaOnnxDenoisedAudio>? = SherpaOnnxOnlineSpeechDenoiserFlush(impl)
    return SherpaOnnxDenoisedAudioWrapper(audio: audio)
  }

  public func reset() {
    SherpaOnnxOnlineSpeechDenoiserReset(impl)
  }

  public var sampleRate: Int {
    return Int(SherpaOnnxOnlineSpeechDenoiserGetSampleRate(impl))
  }

  public var frameShiftInSamples: Int {
    return Int(SherpaOnnxOnlineSpeechDenoiserGetFrameShiftInSamples(impl))
  }
}

public func getSherpaOnnxVersion() -> String {
  return String(cString: SherpaOnnxGetVersionStr())
}

public func getSherpaOnnxGitSha1() -> String {
  return String(cString: SherpaOnnxGetGitSha1())
}

public func getSherpaOnnxGitDate() -> String {
  return String(cString: SherpaOnnxGetGitDate())
}

/// Return the onnxruntime version string used by the library.
public func getSherpaOnnxOnnxruntimeVersion() -> String {
  return String(cString: SherpaOnnxGetOnnxruntimeVersionStr())
}
//---------------------------
// Source separation
//---------------------------

public struct AudioData {
  private enum Storage {
    case owned([Float])
    case wrapped(ManagedWave)
  }

  private class ManagedWave {
    let pointer: UnsafePointer<SherpaOnnxMultiChannelWave>
    init(_ p: UnsafePointer<SherpaOnnxMultiChannelWave>) { self.pointer = p }
    deinit { SherpaOnnxFreeMultiChannelWave(pointer) }
  }

  private let storage: Storage
  public let channelCount: Int
  public let samplesPerChannel: Int
  public let sampleRate: Int

  public init(samples: [Float], channelCount: Int, sampleRate: Int) {
    self.storage = .owned(samples)
    self.channelCount = channelCount
    self.sampleRate = sampleRate
    self.samplesPerChannel = channelCount > 0 ? samples.count / channelCount : 0
  }

  init?(filename: String) {
    guard let ptr = SherpaOnnxReadWaveMultiChannel(filename) else { return nil }
    self.storage = .wrapped(ManagedWave(ptr))
    self.channelCount = Int(ptr.pointee.num_channels)
    self.samplesPerChannel = Int(ptr.pointee.num_samples)
    self.sampleRate = Int(ptr.pointee.sample_rate)
  }

  public func withUnsafeBufferPointer<R>(_ body: (UnsafeBufferPointer<Float>) -> R) -> R {
    switch storage {
    case .owned(let array):
      return array.withUnsafeBufferPointer(body)
    case .wrapped(let managed):
      let total = Int(managed.pointer.pointee.num_channels * managed.pointer.pointee.num_samples)
      // Ensure we start from the first channel's pointer
      return body(UnsafeBufferPointer(start: managed.pointer.pointee.samples[0], count: total))
    }
  }

  @discardableResult
  public func save(to filename: String) -> Bool {
    return withUnsafeBufferPointer { buf in
      guard let base = buf.baseAddress else { return false }
      // FIX: Explicitly type the array as Optional pointers to match C 'float* const*'
      var ptrs: [UnsafePointer<Float>?] = (0..<channelCount).map { base + ($0 * samplesPerChannel) }

      return SherpaOnnxWriteWaveMultiChannel(
        &ptrs,
        Int32(samplesPerChannel),
        Int32(sampleRate),
        Int32(channelCount),
        filename
      ) == 1
    }
  }
}

public struct SourceSeparationConfig {
  public struct Spleeter {
    public var vocals: String
    public var accompaniment: String
  }
  public struct Uvr { public var model: String }

  public var spleeter: Spleeter?
  public var uvr: Uvr?
  public var numThreads: Int = 1
  public var debug: Bool = false
  public var provider: String = "cpu"

  public func withCConfig<R>(_ body: (UnsafePointer<SherpaOnnxOfflineSourceSeparationConfig>) -> R)
    -> R
  {
    var cConfig = SherpaOnnxOfflineSourceSeparationConfig()
    cConfig.model.num_threads = Int32(self.numThreads)
    cConfig.model.debug = self.debug ? 1 : 0

    var s: [String: [Int8]] = [:]
    func b(_ k: String, _ v: String?) -> UnsafePointer<Int8>? {
      guard let v = v else { return nil }
      s[k] = Array(v.utf8CString)
      return s[k]!.withUnsafeBufferPointer { $0.baseAddress }
    }

    cConfig.model.provider = b("provider", self.provider)
    cConfig.model.spleeter.vocals = b("spleeter.vocals", self.spleeter?.vocals)
    cConfig.model.spleeter.accompaniment = b("spleeter.accompaniment", self.spleeter?.accompaniment)
    cConfig.model.uvr.model = b("uvr.model", self.uvr?.model)

    return body(&cConfig)
  }
}

public class SourceSeparator {
  private var engine: OpaquePointer?

  init?(config: SourceSeparationConfig) {
    self.engine = config.withCConfig { SherpaOnnxCreateOfflineSourceSeparation($0) }

    if self.engine == nil { return nil }
  }

  deinit {
    if let e = engine {
      SherpaOnnxDestroyOfflineSourceSeparation(e)
    }
  }

  public func process(buffer: AudioData) -> [AudioData]? {
    guard let engine = engine else { return nil }

    return buffer.withUnsafeBufferPointer { flatBuf in
      guard let base = flatBuf.baseAddress else { return nil }
      var ptrs: [UnsafePointer<Float>?] = (0..<buffer.channelCount).map {
        base + ($0 * buffer.samplesPerChannel)
      }

      guard
        let raw = SherpaOnnxOfflineSourceSeparationProcess(
          engine,
          &ptrs,
          Int32(buffer.channelCount),
          Int32(buffer.samplesPerChannel),
          Int32(buffer.sampleRate)
        )
      else { return nil }

      let stemCount = Int(raw.pointee.num_stems)
      let result = (0..<stemCount).map { i in
        let stem = raw.pointee.stems[i]
        let chs = Int(stem.num_channels)
        let n = Int(stem.n)
        var flat = [Float](repeating: 0, count: chs * n)

        for c in 0..<chs {
          if let src = stem.samples[c] {
            let offset = c * n
            flat.withUnsafeMutableBufferPointer { dest in
              let destPtr = dest.baseAddress!.advanced(by: offset)
              destPtr.initialize(from: src, count: n)
            }
          }
        }
        return AudioData(
          samples: flat, channelCount: chs, sampleRate: Int(raw.pointee.sample_rate))
      }

      SherpaOnnxDestroySourceSeparationOutput(raw)
      return result
    }
  }
}

// ============================================================================
// Forced alignment
// ============================================================================

/// Alignment options of a forced aligner. A stream can override any of them
/// before the alignment is computed. A value of 0 lets the C API use its
/// default for that option.
public struct ForcedAlignmentOptions {
  /// Create the options with the documented defaults. Set the properties
  /// you want to override afterwards.
  public init() {}

  /// Decoding beam used by the alignment search. Larger is more accurate
  /// and slower. Default: 10.
  public var beam: Float = 10

  /// Decoding beam used to retry failed alignments. Default: 40.
  public var retryBeam: Float = 40

  /// Transition-probability scale relative to the acoustics. Default: 1.
  public var transitionScale: Float = 1

  /// Scale of self-loop versus non-self-loop log probs relative to the
  /// acoustics. Default: 0.1.
  public var selfLoopScale: Float = 0.1

  /// Scaling factor for acoustic likelihoods. Default: 0.1.
  public var acousticScale: Float = 0.1
}

/// Configuration of a ForcedAligner.
public struct ForcedAlignerConfig {
  /// Create the configuration with the documented defaults. Set the
  /// properties you want to override afterwards.
  public init() {}

  /// Directory of one forced-alignment acoustic model. Required files:
  ///
  /// - meta.json: feature chain + silence/OOV parameters (parsed once at
  ///   construction, field by field)
  /// - final.alimdl: the alignment model (kaldi format: TransitionModel +
  ///   AmDiagGmm); note it is final.alimdl, NOT final.mdl
  /// - tree: the context dependency tree (ContextDependency)
  /// - lda.mat: required iff the feature chain is splice+LDA
  /// - phones.txt: optional phone table (falls back to the phones list in
  ///   meta.json when missing)
  ///
  /// Other files of the upstream model bundles (final.mdl, phone_lm.fst,
  /// graphemes.txt, rules.yaml, ...) are unused and ignored; missing
  /// required files are reported by name.
  public var modelDir: String = ""

  /// Path to the pronunciation dictionary used to build the lexicon FST.
  /// One pronunciation per line:
  ///
  ///     key [probability columns ...] phone1 phone2 ...
  ///
  /// Probability columns (floating point numbers between the key and the
  /// phones, e.g. MFA .dict files) are ignored. Several lines under one
  /// key give several pronunciations of the same word/character and ALL
  /// are kept: each pronunciation becomes a parallel path in the lexicon
  /// FST and the acoustics pick the one used by the alignment. This is how
  /// Chinese polyphones avoid text-level guessing.
  ///
  /// The key shape depends on the language: English = words, Chinese =
  /// hanzi characters/phrases (hanzi-keyed), other languages = their
  /// writing units. Multi-word phrases keep their combined readings: a
  /// multi-token key writes one " || "-separated phone group per
  /// word/character ("银行 || i n || h a ŋ"); single-token keys need no
  /// " || " ("行 x a ŋ"). Words without a pronunciation are reported as
  /// out-of-vocabulary and aligned as the model's OOV phone.
  public var lexicon: String = ""

  /// Default alignment options; a stream can override any of them before
  /// the alignment is computed.
  public var options = ForcedAlignmentOptions()

  /// true to print debug information: model info while loading the model
  /// and per-utterance alignment info in compute(). It can also be enabled
  /// for a single stream via the stream's setOption("debug", "1").
  public var debug = false

  public func withCConfig<R>(_ body: (UnsafePointer<SherpaOnnxForcedAlignerConfig>) -> R) -> R {
    var cConfig = SherpaOnnxForcedAlignerConfig()
    cConfig.debug = self.debug ? 1 : 0
    cConfig.options.beam = self.options.beam
    cConfig.options.retry_beam = self.options.retryBeam
    cConfig.options.transition_scale = self.options.transitionScale
    cConfig.options.self_loop_scale = self.options.selfLoopScale
    cConfig.options.acoustic_scale = self.options.acousticScale

    var s: [String: [Int8]] = [:]
    func b(_ k: String, _ v: String) -> UnsafePointer<Int8>? {
      s[k] = Array(v.utf8CString)
      return s[k]!.withUnsafeBufferPointer { $0.baseAddress }
    }

    cConfig.model_dir = b("model_dir", self.modelDir)
    cConfig.lexicon = b("lexicon", self.lexicon)

    return body(&cConfig)
  }
}

/// One aligned interval: a phone in the "phones" tier or a word in the
/// "words" tier.
public struct AlignmentInterval {
  /// Start time in seconds.
  public let start: Float

  /// End time in seconds.
  public let end: Float

  /// The label of this interval: the word for a word interval, the phone
  /// symbol for a phone interval. It is empty for a silence gap in the
  /// "words" tier (Praat interval tiers must tile the full time range, so
  /// the gaps between words are intervals with empty text).
  public let text: String
}

/// One tier of the alignment (phones or words).
public struct AlignmentTier {
  /// Tier name: "phones" or "words"; never empty.
  public let name: String

  /// The aligned intervals of this tier, in time order.
  public let intervals: [AlignmentInterval]
}

/// Result of ForcedAligner.compute(): the phone and word boundaries of one
/// utterance, and the same content as a Praat TextGrid.
public struct ForcedAlignmentResult {
  /// Duration of the aligned audio in seconds.
  public let duration: Float

  /// The alignment as a Praat TextGrid string. Save it to a .TextGrid file
  /// and open it with Praat (https://www.fon.hum.uva.nl/praat/) to
  /// visualize the phone and word boundaries. Empty for an empty result.
  public let textGrid: String

  /// The alignment tiers: tiers[0].name == "phones", tiers[1].name ==
  /// "words". Empty for an empty result.
  public let tiers: [AlignmentTier]

  /// Build the result from its C counterpart: everything is copied into
  /// Swift values and the C result is freed before returning, so no
  /// pointer is kept.
  init(result: UnsafePointer<SherpaOnnxForcedAlignmentResult>) {
    self.duration = result.pointee.duration

    if let p = result.pointee.textgrid {
      self.textGrid = String(cString: p)
    } else {
      self.textGrid = ""
    }

    let n = Int(result.pointee.num_tiers)
    if n > 0, let p = result.pointee.tiers {
      self.tiers = (0..<n).map { i in
        let t = p[i]
        let name: String = {
          guard let c = t.name else { return "" }
          return String(cString: c)
        }()

        let m = Int(t.num_intervals)
        var intervals: [AlignmentInterval] = []
        if m > 0, let q = t.intervals {
          intervals = (0..<m).map { k in
            let iv = q[k]
            let text: String = {
              guard let c = iv.text else { return "" }
              return String(cString: c)
            }()
            return AlignmentInterval(start: iv.start, end: iv.end, text: text)
          }
        }

        return AlignmentTier(name: name, intervals: intervals)
      }
    } else {
      self.tiers = []
    }

    SherpaOnnxDestroyForcedAlignmentResult(result)
  }
}

/// Forced aligner: given a wave and its transcript, it computes the
/// start/end time of every phone and word.
public class ForcedAligner {
  private var ptr: OpaquePointer?

  /// Create a forced aligner from a model directory and a pronunciation
  /// dictionary. Returns nil on failure, e.g. a missing model file; see
  /// stderr for the reason.
  public init?(config: ForcedAlignerConfig) {
    self.ptr = config.withCConfig { SherpaOnnxCreateForcedAligner($0) }

    if self.ptr == nil { return nil }
  }

  deinit {
    if let ptr {
      SherpaOnnxDestroyForcedAligner(ptr)
    }
  }

  /// Create an utterance stream. Fill it with acceptWaveform(), then pass
  /// it to compute().
  public func createStream() -> SherpaOnnxOfflineStreamWrapper {
    guard let ptr = ptr, let stream = SherpaOnnxForcedAlignerCreateStream(ptr) else {
      fatalError("Failed to create offline stream")
    }

    return SherpaOnnxOfflineStreamWrapper(stream: stream)
  }

  /// Compute the alignment of one utterance.
  ///
  /// Returns nil when the alignment itself fails. The documented empty
  /// result (empty text, no features, every word out-of-vocabulary, or
  /// word boundaries cannot be recovered) comes back as a non-nil result
  /// with empty `tiers` and empty `textGrid`.
  public func compute(stream: SherpaOnnxOfflineStreamWrapper, text: String)
    -> ForcedAlignmentResult?
  {
    guard let ptr = ptr,
      let r = SherpaOnnxForcedAlignerCompute(ptr, stream.stream, toCPointer(text))
    else {
      return nil
    }

    return ForcedAlignmentResult(result: r)
  }
}

// ============================================================================
// Offline machine translation
// ============================================================================

/// Model files of one VoxNexus MT package. The three files must come from the
/// same package, because the encoder and decoder read `shared_weights.data`
/// from the directory that holds them.
public struct MachineTranslationVoxNexusModelConfig {
  /// Create the configuration with empty paths. Set the properties you want
  /// to use afterwards.
  public init() {}

  /// Path to the encoder ONNX graph.
  public var encoder: String = ""

  /// Path to the decoder ONNX graph.
  public var decoder: String = ""

  /// Path to the matching tokenizer.json.
  public var tokenizer: String = ""
}

/// Model and ONNX Runtime settings of an OfflineMachineTranslation.
public struct MachineTranslationModelConfig {
  /// Create the configuration with the documented defaults. Set the
  /// properties you want to override afterwards.
  public init() {}

  /// The VoxNexus model files.
  public var voxnexus = MachineTranslationVoxNexusModelConfig()

  /// Number of ONNX Runtime threads. Default: 1.
  public var numThreads: Int = 1

  /// Execution provider, for example "cpu".
  public var provider: String = "cpu"

  /// true to print diagnostic information.
  public var debug: Bool = false
}

/// Configuration of an OfflineMachineTranslation.
public struct MachineTranslationConfig {
  /// Create the configuration with the documented defaults. Set the
  /// properties you want to override afterwards.
  public init() {}

  /// The model files and the ONNX Runtime settings.
  public var model = MachineTranslationModelConfig()

  /// Source language alias or model tag, for example "en".
  public var sourceLanguage: String = ""

  /// Target language alias or model tag, for example "zh". A stream can
  /// override it with setOption(key: "target_language", value: ...).
  public var targetLanguage: String = ""

  /// Maximum source tokens per chunk. Default: 64.
  public var maxSourceTokens: Int = 64

  /// Maximum generated tokens per chunk. Default: 128.
  public var maxNewTokens: Int = 128

  /// true to split long source text into chunks. false rejects source text
  /// longer than maxSourceTokens instead of splitting it.
  public var splitText: Bool = true

  public func withCConfig<R>(
    _ body: (UnsafePointer<SherpaOnnxOfflineMachineTranslationConfig>) -> R
  ) -> R {
    var cConfig = SherpaOnnxOfflineMachineTranslationConfig()
    cConfig.model.num_threads = Int32(self.model.numThreads)
    cConfig.model.debug = self.model.debug ? 1 : 0
    cConfig.max_source_tokens = Int32(self.maxSourceTokens)
    cConfig.max_new_tokens = Int32(self.maxNewTokens)
    // The C API splits the source text when split_text is zero or positive
    // and rejects source text that exceeds the limit when it is negative.
    cConfig.split_text = self.splitText ? 1 : -1

    var s: [String: [Int8]] = [:]
    func b(_ k: String, _ v: String) -> UnsafePointer<Int8>? {
      s[k] = Array(v.utf8CString)
      return s[k]!.withUnsafeBufferPointer { $0.baseAddress }
    }

    cConfig.model.voxnexus.encoder = b("encoder", self.model.voxnexus.encoder)
    cConfig.model.voxnexus.decoder = b("decoder", self.model.voxnexus.decoder)
    cConfig.model.voxnexus.tokenizer = b("tokenizer", self.model.voxnexus.tokenizer)
    cConfig.model.provider = b("provider", self.model.provider)
    cConfig.source_language = b("source_language", self.sourceLanguage)
    cConfig.target_language = b("target_language", self.targetLanguage)

    return body(&cConfig)
  }
}

/// One decoded source chunk of a machine translation request.
public struct MachineTranslationChunk {
  /// Inclusive UTF-8 byte offset of this chunk in the source text.
  public let sourceBegin: Int

  /// Exclusive UTF-8 byte offset of this chunk in the source text.
  public let sourceEnd: Int

  /// The source text this chunk covers.
  public let sourceText: String

  /// The translated text of this chunk.
  public let text: String

  /// Generated decoder token IDs.
  public let tokenIds: [Int64]

  /// Number of encoder input tokens.
  public let inputTokens: Int

  /// Number of generated decoder tokens.
  public let generatedTokens: Int

  /// "eos" when the chunk ended with an end-of-sequence token, and
  /// "max_new_tokens" when it reached the output limit first. A chunk that
  /// reached max_new_tokens is decoded but may be an incomplete translation.
  public let finishReason: String

  /// Copy a chunk out of the C memory. The C pointers are valid only during
  /// the callback that reports the chunk, so every value is copied here.
  init(chunk: SherpaOnnxOfflineTranslationChunkResult) {
    self.sourceBegin = Int(chunk.source_begin)
    self.sourceEnd = Int(chunk.source_end)
    self.sourceText = chunk.source_text.map { String(cString: $0) } ?? ""
    self.text = chunk.text.map { String(cString: $0) } ?? ""
    self.inputTokens = Int(chunk.input_tokens)
    self.generatedTokens = Int(chunk.generated_tokens)
    self.finishReason = chunk.finish_reason.map { String(cString: $0) } ?? ""

    let n = Int(chunk.num_token_ids)
    if n > 0, let p = chunk.token_ids {
      self.tokenIds = Array(UnsafeBufferPointer(start: p, count: n))
    } else {
      self.tokenIds = []
    }
  }
}

/// Result of one machine translation request.
public struct MachineTranslationResult {
  /// The combined translated text.
  public let text: String

  /// The resolved source language tag.
  public let sourceLanguage: String

  /// The resolved target language tag.
  public let targetLanguage: String

  /// One entry for each decoded source chunk.
  public let chunks: [MachineTranslationChunk]

  /// Sum of encoder input tokens.
  public let inputTokens: Int

  /// Sum of generated decoder tokens.
  public let generatedTokens: Int

  /// true when the complete source text was translated.
  public let complete: Bool

  /// true when the callback stopped the translation.
  public let cancelled: Bool

  /// Error description, empty when there was no error.
  public let error: String

  /// Build the result from its C counterpart: everything is copied into
  /// Swift values and the C result is freed before returning, so no pointer
  /// is kept.
  init(result: UnsafePointer<SherpaOnnxOfflineTranslationResult>) {
    self.text = result.pointee.text.map { String(cString: $0) } ?? ""
    self.sourceLanguage = result.pointee.source_language.map { String(cString: $0) } ?? ""
    self.targetLanguage = result.pointee.target_language.map { String(cString: $0) } ?? ""
    self.inputTokens = Int(result.pointee.input_tokens)
    self.generatedTokens = Int(result.pointee.generated_tokens)
    self.complete = result.pointee.complete != 0
    self.cancelled = result.pointee.cancelled != 0
    self.error = result.pointee.error.map { String(cString: $0) } ?? ""

    let n = Int(result.pointee.num_chunks)
    if n > 0, let p = result.pointee.chunks {
      self.chunks = (0..<n).map { MachineTranslationChunk(chunk: p[$0]) }
    } else {
      self.chunks = []
    }

    SherpaOnnxOfflineMachineTranslationDestroyResult(result)
  }
}

/// The C callback that OfflineMachineTranslation.translate() installs. Each
/// chunk is copied into Swift values before the Swift closure sees it,
/// because the C pointers are valid only during the call.
public typealias MachineTranslationChunkCallback = @convention(c) (
  UnsafePointer<SherpaOnnxOfflineTranslationChunkResult>?,
  Float,
  UnsafeMutableRawPointer?
) -> Int32

/// Holds the Swift closure that translate() passes to the C callback as user
/// data, so that the C callback itself captures nothing.
public class MachineTranslationChunkHandler {
  public let onChunk: (MachineTranslationChunk, Float) -> Bool

  public init(onChunk: @escaping (MachineTranslationChunk, Float) -> Bool) {
    self.onChunk = onChunk
  }
}

/// One machine translation request. Set the source text, translate it, then
/// read the result. Reusing a stream for another request needs only another
/// setSourceText(), which clears the previous result.
public class MachineTranslationStream {
  public let stream: OpaquePointer

  public init(stream: OpaquePointer) {
    self.stream = stream
  }

  deinit {
    SherpaOnnxOfflineMachineTranslationDestroyStream(stream)
  }

  /// Set the UTF-8 source text of this request and clear the previous result.
  public func setSourceText(_ text: String) {
    SherpaOnnxOfflineTextStreamSetSourceText(stream, toCPointer(text))
  }

  /// Set a per-request option. VoxNexus recognizes the string options
  /// "source_language" and "target_language" and the integer options
  /// "max_source_tokens", "max_new_tokens" and "split_text".
  public func setOption(key: String, value: String) {
    SherpaOnnxOfflineTextStreamSetOption(stream, toCPointer(key), toCPointer(value))
  }

  /// Return true when a per-request option has been assigned.
  public func hasOption(key: String) -> Bool {
    return SherpaOnnxOfflineTextStreamHasOption(stream, toCPointer(key)) != 0
  }
}

/// Offline machine translation with VoxNexus MT. Create one translator, create
/// a stream for each request, set the source text, translate it, then read the
/// result.
public class OfflineMachineTranslation {
  private var ptr: OpaquePointer?

  /// Create a translator. Returns nil on failure, e.g. an invalid
  /// configuration or a missing model file; see stderr for the reason.
  public init?(config: MachineTranslationConfig) {
    self.ptr = config.withCConfig { SherpaOnnxCreateOfflineMachineTranslation($0) }

    if self.ptr == nil { return nil }
  }

  deinit {
    if let ptr {
      SherpaOnnxDestroyOfflineMachineTranslation(ptr)
    }
  }

  /// Create a stream for one translation request. Returns nil on failure.
  public func createStream() -> MachineTranslationStream? {
    guard let ptr = ptr,
      let stream = SherpaOnnxOfflineMachineTranslationCreateStream(ptr)
    else {
      return nil
    }

    return MachineTranslationStream(stream: stream)
  }

  /// Translate the source text of a stream.
  ///
  /// onChunk is called after each decoded source chunk with the chunk and its
  /// progress between 0 and 1. Return false to stop before the next chunk;
  /// the result then reports cancelled.
  public func translate(
    stream: MachineTranslationStream,
    onChunk: ((MachineTranslationChunk, Float) -> Bool)? = nil
  ) {
    guard let ptr = ptr else { return }

    guard let onChunk = onChunk else {
      SherpaOnnxOfflineMachineTranslationTranslateStream(ptr, stream.stream, nil, nil)
      return
    }

    let handler = Unmanaged.passRetained(MachineTranslationChunkHandler(onChunk: onChunk))
    let callback: MachineTranslationChunkCallback = { chunk, progress, arg in
      guard let chunk, let arg else { return 0 }

      let handler =
        Unmanaged<MachineTranslationChunkHandler>.fromOpaque(arg).takeUnretainedValue()
      return handler.onChunk(MachineTranslationChunk(chunk: chunk.pointee), progress) ? 1 : 0
    }

    SherpaOnnxOfflineMachineTranslationTranslateStream(
      ptr, stream.stream, callback, handler.toOpaque())
    handler.release()
  }

  /// Read the result of the last translation of a stream. Returns nil when
  /// the C API cannot return a result.
  public func getResult(stream: MachineTranslationStream) -> MachineTranslationResult? {
    guard let r = SherpaOnnxOfflineMachineTranslationGetResult(stream.stream) else {
      return nil
    }

    return MachineTranslationResult(result: r)
  }

  /// Return the result of the last translation as an indented JSON string.
  public func getResultAsJson(stream: MachineTranslationStream) -> String? {
    guard let p = SherpaOnnxOfflineMachineTranslationGetResultAsJson(stream.stream) else {
      return nil
    }

    let ans = String(cString: p)
    SherpaOnnxOfflineMachineTranslationFreeText(p)
    return ans
  }
}
