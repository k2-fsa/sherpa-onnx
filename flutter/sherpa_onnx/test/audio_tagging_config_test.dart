import 'dart:convert';

import '../lib/src/audio_tagging_config.dart';

void main() {
  final ced = AudioTaggingConfig.fromJson(
    jsonDecode('{"model":{"ced":"ced.onnx"},"labels":"labels.csv"}'),
  );
  if (ced.model.ced != 'ced.onnx' ||
      ced.model.zipformer.model.isNotEmpty ||
      ced.labels != 'labels.csv') {
    throw StateError('Unexpected CED configuration: $ced');
  }

  final zipformer = AudioTaggingConfig.fromJson(
    jsonDecode('{"model":{"zipformer":{"model":"zipformer.onnx"}}}'),
  );
  if (zipformer.model.zipformer.model != 'zipformer.onnx' ||
      zipformer.model.ced.isNotEmpty) {
    throw StateError('Unexpected Zipformer configuration: $zipformer');
  }
}
