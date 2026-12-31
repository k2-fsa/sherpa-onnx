// Copyright (c)  2026  Xiaomi Corporation
// Shared config/data classes for offline machine translation -- no FFI, works
// on all platforms.

/// VoxNexus model files. They must come from the same model package.
class OfflineMachineTranslationVoxNexusModelConfig {
  const OfflineMachineTranslationVoxNexusModelConfig({
    this.encoder = '',
    this.decoder = '',
    this.tokenizer = '',
  });

  factory OfflineMachineTranslationVoxNexusModelConfig.fromJson(
      Map<String, dynamic> json) {
    return OfflineMachineTranslationVoxNexusModelConfig(
      encoder: json['encoder'] as String? ?? '',
      decoder: json['decoder'] as String? ?? '',
      tokenizer: json['tokenizer'] as String? ?? '',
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

  /// Encoder ONNX graph.
  final String encoder;

  /// Decoder ONNX graph.
  final String decoder;

  /// Matching tokenizer.json file.
  final String tokenizer;
}

/// Model and ONNX Runtime settings for [OfflineMachineTranslation].
class OfflineMachineTranslationModelConfig {
  const OfflineMachineTranslationModelConfig({
    this.voxnexus = const OfflineMachineTranslationVoxNexusModelConfig(),
    this.numThreads = 1,
    this.provider = 'cpu',
    this.debug = false,
  });

  factory OfflineMachineTranslationModelConfig.fromJson(
      Map<String, dynamic> json) {
    return OfflineMachineTranslationModelConfig(
      voxnexus: json['voxnexus'] == null
          ? const OfflineMachineTranslationVoxNexusModelConfig()
          : OfflineMachineTranslationVoxNexusModelConfig.fromJson(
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

  final OfflineMachineTranslationVoxNexusModelConfig voxnexus;
  final int numThreads;
  final String provider;
  final bool debug;
}

/// Top-level configuration for [OfflineMachineTranslation].
class OfflineMachineTranslationConfig {
  const OfflineMachineTranslationConfig({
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

  final OfflineMachineTranslationModelConfig model;

  /// Source language alias or model tag, for example `en`. It can be left
  /// empty when every stream sets the option `source_language`.
  final String sourceLanguage;

  /// Target language alias or model tag, for example `zh`. It can be left
  /// empty when every stream sets the option `target_language`.
  final String targetLanguage;

  /// Maximum source tokens per chunk.
  final int maxSourceTokens;

  /// Maximum generated tokens per chunk.
  final int maxNewTokens;

  /// true to split long source text into chunks; false to reject source text
  /// with more than [maxSourceTokens] tokens.
  final bool splitText;
}

/// Translation of one chunk of the source text.
class OfflineTranslationChunkResult {
  const OfflineTranslationChunkResult({
    required this.sourceBegin,
    required this.sourceEnd,
    required this.sourceText,
    required this.text,
    required this.tokenIds,
    required this.inputTokens,
    required this.generatedTokens,
    required this.finishReason,
  });

  factory OfflineTranslationChunkResult.fromJson(Map<String, dynamic> json) {
    return OfflineTranslationChunkResult(
      sourceBegin: json['sourceBegin'] as int,
      sourceEnd: json['sourceEnd'] as int,
      sourceText: json['sourceText'] as String,
      text: json['text'] as String,
      tokenIds: (json['tokenIds'] as List<dynamic>).cast<int>(),
      inputTokens: json['inputTokens'] as int,
      generatedTokens: json['generatedTokens'] as int,
      finishReason: json['finishReason'] as String,
    );
  }

  @override
  String toString() {
    return 'OfflineTranslationChunkResult(sourceBegin: $sourceBegin, sourceEnd: $sourceEnd, sourceText: $sourceText, text: $text, tokenIds: $tokenIds, inputTokens: $inputTokens, generatedTokens: $generatedTokens, finishReason: $finishReason)';
  }

  Map<String, dynamic> toJson() => {
        'sourceBegin': sourceBegin,
        'sourceEnd': sourceEnd,
        'sourceText': sourceText,
        'text': text,
        'tokenIds': tokenIds,
        'inputTokens': inputTokens,
        'generatedTokens': generatedTokens,
        'finishReason': finishReason,
      };

  /// Inclusive offset of this chunk in the source text, in UTF-8 bytes. It is
  /// not an index into a Dart string; use [sourceText] to get the text.
  final int sourceBegin;

  /// Exclusive offset of this chunk in the source text, in UTF-8 bytes.
  final int sourceEnd;

  /// Source text of this chunk.
  final String sourceText;

  /// Translated text of this chunk.
  final String text;

  /// Generated decoder token IDs.
  final List<int> tokenIds;

  /// Number of encoder input tokens.
  final int inputTokens;

  /// Number of generated decoder tokens.
  final int generatedTokens;

  /// `eos`, or `max_new_tokens` when the translation of this chunk may be
  /// incomplete.
  final String finishReason;
}

/// Result of one translation request.
class OfflineTranslationResult {
  const OfflineTranslationResult({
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

  factory OfflineTranslationResult.fromJson(Map<String, dynamic> json) {
    return OfflineTranslationResult(
      text: json['text'] as String,
      sourceLanguage: json['sourceLanguage'] as String,
      targetLanguage: json['targetLanguage'] as String,
      chunks: (json['chunks'] as List<dynamic>)
          .map((e) =>
              OfflineTranslationChunkResult.fromJson(e as Map<String, dynamic>))
          .toList(),
      inputTokens: json['inputTokens'] as int,
      generatedTokens: json['generatedTokens'] as int,
      complete: json['complete'] as bool,
      cancelled: json['cancelled'] as bool,
      error: json['error'] as String,
    );
  }

  @override
  String toString() {
    return 'OfflineTranslationResult(text: $text, sourceLanguage: $sourceLanguage, targetLanguage: $targetLanguage, chunks: $chunks, inputTokens: $inputTokens, generatedTokens: $generatedTokens, complete: $complete, cancelled: $cancelled, error: $error)';
  }

  Map<String, dynamic> toJson() => {
        'text': text,
        'sourceLanguage': sourceLanguage,
        'targetLanguage': targetLanguage,
        'chunks': chunks.map((e) => e.toJson()).toList(),
        'inputTokens': inputTokens,
        'generatedTokens': generatedTokens,
        'complete': complete,
        'cancelled': cancelled,
        'error': error,
      };

  /// Combined translation of all decoded chunks. It can be non-empty even when
  /// [complete] is false.
  final String text;

  /// Resolved source language tag, for example `eng_Latn` for `en`.
  final String sourceLanguage;

  /// Resolved target language tag, for example `zho_Hans` for `zh`.
  final String targetLanguage;

  /// Results of the decoded chunks, in source order.
  final List<OfflineTranslationChunkResult> chunks;

  /// Sum of the encoder input tokens.
  final int inputTokens;

  /// Sum of the generated decoder tokens.
  final int generatedTokens;

  /// true when the complete source text was translated.
  final bool complete;

  /// true when a callback stopped the translation.
  final bool cancelled;

  /// Error description, or an empty string when there was no error.
  final String error;
}
