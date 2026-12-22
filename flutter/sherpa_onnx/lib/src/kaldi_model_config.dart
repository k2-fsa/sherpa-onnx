// Copyright (c)  2026  Xiaomi Corporation

/// Exported Vosk/Kaldi ONNX model directory, including graph and feature files.
/// In Flutter apps, copy the model directory from assets to the filesystem first.
class KaldiModelConfig {
  const KaldiModelConfig({this.modelDir = ''});

  factory KaldiModelConfig.fromJson(Map<String, dynamic> json) {
    return KaldiModelConfig(modelDir: json['modelDir'] as String? ?? '');
  }

  @override
  String toString() => 'KaldiModelConfig(modelDir: $modelDir)';

  Map<String, dynamic> toJson() => {'modelDir': modelDir};

  final String modelDir;
}
