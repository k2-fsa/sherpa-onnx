// Copyright (c)  2026  Xiaomi Corporation
import 'package:sherpa_onnx/sherpa_onnx.dart' as sherpa_onnx;

Future<void> main() async {
  await sherpa_onnx.initBindingsAsync();

  const modelDir = './vosk-model-small-en-us-0.15-onnx-int8';
  const wav = '$modelDir/test_wavs/en.wav';

  final config = sherpa_onnx.OfflineRecognizerConfig(
    model: sherpa_onnx.OfflineModelConfig(
      kaldi: const sherpa_onnx.KaldiModelConfig(modelDir: modelDir),
      tokens: '',
      numThreads: 1,
      debug: false,
    ),
  );
  final recognizer = sherpa_onnx.OfflineRecognizer(config);
  final wave = sherpa_onnx.readWave(wav);
  final stream = recognizer.createStream();
  final stopwatch = Stopwatch()..start();

  stream.acceptWaveform(samples: wave.samples, sampleRate: wave.sampleRate);
  recognizer.decode(stream);
  stopwatch.stop();

  print(recognizer.getResult(stream).text);
  final elapsed = stopwatch.elapsedMicroseconds / 1000000.0;
  final duration = wave.samples.length / wave.sampleRate;
  print('Elapsed seconds: ${elapsed.toStringAsFixed(3)}');
  print('Audio duration in seconds: ${duration.toStringAsFixed(3)}');
  print('RTF: ${elapsed.toStringAsFixed(3)}/${duration.toStringAsFixed(3)}'
      ' = ${(elapsed / duration).toStringAsFixed(3)}');

  stream.free();
  recognizer.free();
}
