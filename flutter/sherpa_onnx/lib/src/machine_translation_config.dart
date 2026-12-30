// Copyright (c)  2026  Xiaomi Corporation
// Shared config/data classes for offline machine translation -- no FFI, works on all platforms.

/// VoxNexus model files used by [OfflineMachineTranslation].
///
/// The three files must come from the same model package, and the package must
/// stay together, because the encoder and decoder read `shared_weights.data`
/// from the directory that holds them.
class OfflineMachineTranslationVoxNexusModelConfig {
  OfflineMachineTranslationVoxNexusModelConfig({
    required this.encoder,
    required this.decoder,
    required this.tokenizer,
  });

  factory OfflineMachineTranslationVoxNexusModelConfig.fromJson(
      Map<String, dynamic> json) {
    return OfflineMachineTranslationVoxNexusModelConfig(
      encoder: json['encoder'] as String,
      decoder: json['decoder'] as String,
      tokenizer: json['tokenizer'] as String,
    );
  }

  @override
  String toString() {
    return 'OfflineMachineTranslationVoxNexusModelConfig(encoder: $encoder, decoder: $decoder, tokenizer: $tokenizer)';
  }

  Map<String, dynamic> toJson() => {
        'encoder': encoder,
        'decoder': decoder,
        'tokenizer': tokenizer,
      };

  /// Path to the encoder ONNX graph.
  final String encoder;

  /// Path to the decoder ONNX graph.
  final String decoder;

  /// Path to the matching tokenizer.json.
  final String tokenizer;
}

/// Model and ONNX Runtime settings of [OfflineMachineTranslation].
class OfflineMachineTranslationModelConfig {
  OfflineMachineTranslationModelConfig({
    required this.voxnexus,
    this.numThreads = 1,
    this.provider = 'cpu',
    this.debug = false,
  });

  factory OfflineMachineTranslationModelConfig.fromJson(
      Map<String, dynamic> json) {
    return OfflineMachineTranslationModelConfig(
      voxnexus: OfflineMachineTranslationVoxNexusModelConfig.fromJson(
          json['voxnexus'] as Map<String, dynamic>),
      numThreads: json['numThreads'] as int? ?? 1,
      provider: json['provider'] as String? ?? 'cpu',
      debug: json['debug'] as bool? ?? false,
    );
  }

  @override
  String toString() {
    return 'OfflineMachineTranslationModelConfig(voxnexus: $voxnexus, numThreads: $numThreads, provider: $provider, debug: $debug)';
  }

  Map<String, dynamic> toJson() => {
        'voxnexus': voxnexus.toJson(),
        'numThreads': numThreads,
        'provider': provider,
        'debug': debug,
      };

  /// The VoxNexus model files.
  final OfflineMachineTranslationVoxNexusModelConfig voxnexus;

  /// Number of ONNX Runtime threads. Use 1 when zero.
  final int numThreads;

  /// Execution provider, for example `cpu`.
  final String provider;

  /// true to print diagnostic information.
  final bool debug;
}

/// Configuration of [OfflineMachineTranslation].
class OfflineMachineTranslationConfig {
  OfflineMachineTranslationConfig({
    required this.model,
    this.sourceLanguage = '',
    this.targetLanguage = '',
    this.maxSourceTokens = 64,
    this.maxNewTokens = 128,
    this.splitText = true,
  });

  factory OfflineMachineTranslationConfig.fromJson(Map<String, dynamic> json) {
    return OfflineMachineTranslationConfig(
      model: OfflineMachineTranslationModelConfig.fromJson(
          json['model'] as Map<String, dynamic>),
      sourceLanguage: json['sourceLanguage'] as String? ?? '',
      targetLanguage: json['targetLanguage'] as String? ?? '',
      maxSourceTokens: json['maxSourceTokens'] as int? ?? 64,
      maxNewTokens: json['maxNewTokens'] as int? ?? 128,
      splitText: json['splitText'] as bool? ?? true,
    );
  }

  @override
  String toString() {
    return 'OfflineMachineTranslationConfig(model: $model, sourceLanguage: $sourceLanguage, targetLanguage: $targetLanguage, maxSourceTokens: $maxSourceTokens, maxNewTokens: $maxNewTokens, splitText: $splitText)';
  }

  Map<String, dynamic> toJson() => {
        'model': model.toJson(),
        'sourceLanguage': sourceLanguage,
        'targetLanguage': targetLanguage,
        'maxSourceTokens': maxSourceTokens,
        'maxNewTokens': maxNewTokens,
        'splitText': splitText,
      };

  /// The model files and the ONNX Runtime settings.
  final OfflineMachineTranslationModelConfig model;

  /// Source language alias or model tag, for example `en`. A stream can
  /// override it with `setOption(key: 'source_language', value: ...)`.
  final String sourceLanguage;

  /// Target language alias or model tag, for example `zh`.
  final String targetLanguage;

  /// Maximum source tokens per chunk. Use 64 when zero. VoxNexus needs at
  /// least 5.
  final int maxSourceTokens;

  /// Maximum generated tokens per chunk. Use 128 when zero.
  final int maxNewTokens;

  /// true to split long source text into chunks. false rejects source text
  /// longer than [maxSourceTokens] instead of splitting it.
  final bool splitText;
}

/// One decoded source chunk of a machine translation request.
class OfflineTranslationChunk {
  OfflineTranslationChunk({
    required this.sourceBegin,
    required this.sourceEnd,
    required this.sourceText,
    required this.text,
    required this.tokenIds,
    required this.inputTokens,
    required this.generatedTokens,
    required this.finishReason,
  });

  @override
  String toString() {
    return 'OfflineTranslationChunk(sourceBegin: $sourceBegin, sourceEnd: $sourceEnd, sourceText: $sourceText, text: $text, tokenIds: $tokenIds, inputTokens: $inputTokens, generatedTokens: $generatedTokens, finishReason: $finishReason)';
  }

  /// Inclusive UTF-8 byte offset of this chunk in the source text.
  final int sourceBegin;

  /// Exclusive UTF-8 byte offset of this chunk in the source text.
  final int sourceEnd;

  /// The source text this chunk covers.
  final String sourceText;

  /// The translated text of this chunk.
  final String text;

  /// Generated decoder token IDs.
  final List<int> tokenIds;

  /// Number of encoder input tokens.
  final int inputTokens;

  /// Number of generated decoder tokens.
  final int generatedTokens;

  /// `eos` when the chunk ended with an end-of-sequence token, and
  /// `max_new_tokens` when it reached the output limit first. A chunk that
  /// reached the limit is decoded but may be an incomplete translation.
  final String finishReason;
}

/// Result of one machine translation request.
class OfflineTranslationResult {
  OfflineTranslationResult({
    required this.text,
    required this.sourceLanguage,
    required this.targetLanguage,
    required this.chunks,
    required this.inputTokens,
    required this.generatedTokens,
    required this.complete,
    required this.cancelled,
    required this.error,
  });

  @override
  String toString() {
    return 'OfflineTranslationResult(sourceLanguage: $sourceLanguage, targetLanguage: $targetLanguage, text: $text, chunks: ${chunks.length}, inputTokens: $inputTokens, generatedTokens: $generatedTokens, complete: $complete, cancelled: $cancelled, error: $error)';
  }

  /// The combined translated text.
  final String text;

  /// The resolved source language tag.
  final String sourceLanguage;

  /// The resolved target language tag.
  final String targetLanguage;

  /// One entry for each decoded source chunk.
  final List<OfflineTranslationChunk> chunks;

  /// Sum of encoder input tokens.
  final int inputTokens;

  /// Sum of generated decoder tokens.
  final int generatedTokens;

  /// true when the complete source text was translated.
  final bool complete;

  /// true when the callback stopped the translation.
  final bool cancelled;

  /// Error description, empty when there was no error.
  final String error;
}
