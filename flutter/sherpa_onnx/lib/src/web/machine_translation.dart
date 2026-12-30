// Copyright (c)  2026  Xiaomi Corporation
// Web stub for offline machine translation -- not yet implemented.
// TODO: implement using dart:js_interop and the corresponding JS wrapper.

import '../machine_translation_config.dart';

export '../machine_translation_config.dart';

/// One machine translation request.
class OfflineTextStream {
  OfflineTextStream._();

  /// Set the UTF-8 source text of this request and clear the previous result.
  void setSourceText(String text) {
    throw UnsupportedError('OfflineTextStream is not yet supported on web');
  }

  /// Set a per-request option.
  void setOption({required String key, required String value}) {
    throw UnsupportedError('OfflineTextStream is not yet supported on web');
  }

  /// Return true when a per-request option has been assigned.
  bool hasOption(String key) {
    throw UnsupportedError('OfflineTextStream is not yet supported on web');
  }

  /// Return a per-request option, or an empty string when it is absent.
  String getOption(String key) {
    throw UnsupportedError('OfflineTextStream is not yet supported on web');
  }

  /// Release the stream.
  void free() {}
}

/// Offline machine translation with VoxNexus MT.
class OfflineMachineTranslation {
  /// Create a translator from [config].
  factory OfflineMachineTranslation(
      {required OfflineMachineTranslationConfig config}) {
    throw UnsupportedError(
        'OfflineMachineTranslation is not yet supported on web');
  }

  /// Create a stream for one translation request.
  OfflineTextStream createStream() {
    throw UnsupportedError(
        'OfflineMachineTranslation is not yet supported on web');
  }

  /// Translate the source text of [stream].
  void translateStream(
    OfflineTextStream stream, {
    bool Function(OfflineTranslationChunk chunk, double progress)? onChunk,
  }) {
    throw UnsupportedError(
        'OfflineMachineTranslation is not yet supported on web');
  }

  /// Return the result of the last translation of [stream].
  OfflineTranslationResult? getResult(OfflineTextStream stream) {
    throw UnsupportedError(
        'OfflineMachineTranslation is not yet supported on web');
  }

  /// Return the result of the last translation of [stream] as JSON.
  String getResultAsJson(OfflineTextStream stream) {
    throw UnsupportedError(
        'OfflineMachineTranslation is not yet supported on web');
  }

  /// Release the translator.
  void free() {}

  late final OfflineMachineTranslationConfig config;
}
