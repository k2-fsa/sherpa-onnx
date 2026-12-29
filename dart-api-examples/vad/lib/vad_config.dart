// Copyright (c) 2026 Xiaomi Corporation
import 'package:args/args.dart';
import 'package:sherpa_onnx/sherpa_onnx.dart' as sherpa_onnx;

// Models: https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
// Use silero_vad.onnx, ten-vad.onnx, or fire_red_vad.onnx.
sherpa_onnx.VoiceActivityDetector createVad(ArgResults args) {
  final models = ['silero-vad', 'ten-vad', 'fire-red-vad'];
  final selected = models.where((name) => args[name] != null).toList();
  if (selected.length != 1) {
    throw ArgumentError(
        'Specify exactly one of --silero-vad, --ten-vad, or --fire-red-vad');
  }
  final name = selected.single;
  final model = args[name] as String;
  final config = sherpa_onnx.VadModelConfig(
    sileroVad: sherpa_onnx.SileroVadModelConfig(
      model: name == 'silero-vad' ? model : '',
      minSilenceDuration: 0.25,
      minSpeechDuration: 0.5,
      maxSpeechDuration: 5,
    ),
    tenVad: sherpa_onnx.TenVadModelConfig(
      model: name == 'ten-vad' ? model : '',
      minSilenceDuration: 0.25,
      minSpeechDuration: 0.5,
      maxSpeechDuration: 5,
    ),
    fireRedVad: sherpa_onnx.FireRedVadModelConfig(
      model: name == 'fire-red-vad' ? model : '',
      minSilenceDuration: 0.25,
      minSpeechDuration: 0.5,
      maxSpeechDuration: 5,
    ),
    numThreads: 1,
    debug: true,
  );
  return sherpa_onnx.VoiceActivityDetector(
      config: config, bufferSizeInSeconds: 10);
}
