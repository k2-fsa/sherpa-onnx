// Copyright (c)  2026  Xiaomi Corporation
// Web stub for offline machine translation -- not yet implemented.
// TODO: implement using dart:js_interop and the corresponding JS wrapper.

import '../offline_machine_translation_config.dart';
import 'offline_text_stream.dart';

export '../offline_machine_translation_config.dart';

/// Offline machine translator.
class OfflineMachineTranslation {
  OfflineMachineTranslation.fromPtr({required this.ptr, required this.config});

  factory OfflineMachineTranslation(
      {required OfflineMachineTranslationConfig config}) {
    throw UnsupportedError(
        'OfflineMachineTranslation is not yet supported on web');
  }

  void free() {}

  OfflineTextStream createStream() => throw UnsupportedError(
      'OfflineMachineTranslation is not yet supported on web');

  OfflineTranslationResult translateStream({
    required OfflineTextStream stream,
    int Function(OfflineTranslationChunkResult chunk, double progress)?
        callback,
  }) =>
      throw UnsupportedError(
          'OfflineMachineTranslation is not yet supported on web');

  dynamic ptr;
  final OfflineMachineTranslationConfig config;
}
