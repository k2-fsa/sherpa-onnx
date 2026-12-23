// Copyright (c)  2024  Xiaomi Corporation
// Remove silence using a Silero, TEN, or FireRed VAD stream.
// Run ./run.sh, ./run-ten-vad.sh, or ./run-fire-red-vad.sh from the vad directory.
// See ../README.md for model downloads and command-line options.
import 'dart:io';
import 'dart:math';
import 'dart:typed_data';

import 'package:args/args.dart';
import 'package:sherpa_onnx/sherpa_onnx.dart' as sherpa_onnx;
import 'package:vad/vad_config.dart';

void main(List<String> arguments) async {
  await sherpa_onnx.initBindingsAsync();

  final parser = ArgParser()
    ..addOption('silero-vad', help: 'Path to silero_vad.onnx')
    ..addOption('ten-vad', help: 'Path to ten-vad.onnx')
    ..addOption('fire-red-vad', help: 'Path to fire_red_vad.onnx')
    ..addOption('input-wav', help: 'Path to input.wav')
    ..addOption('output-wav', help: 'Path to output.wav');

  final res = parser.parse(arguments);
  if (res['input-wav'] == null || res['output-wav'] == null) {
    print(parser.usage);
    exit(1);
  }

  final inputWav = res['input-wav'] as String;
  final outputWav = res['output-wav'] as String;
  final vad = createVad(res);

  final waveData = sherpa_onnx.readWave(inputWav);
  final allSamples = <double>[];
  final vadStream = vad.createStream();

  bool speechActive = false;
  void drainSegments() {
    final detected = vad.isDetected(vadStream);
    if (detected != speechActive) {
      print(detected ? 'Speech started' : 'Speech ended');
      speechActive = detected;
    }
    while (!vad.isEmpty(vadStream)) {
      allSamples.addAll(vad.front(vadStream).samples);
      vad.pop(vadStream);
    }
  }

  final chunkSize = (0.2 * waveData.sampleRate).round();
  for (int start = 0; start < waveData.samples.length; start += chunkSize) {
    final end = min(start + chunkSize, waveData.samples.length);
    vadStream.acceptWaveform(
      samples: Float32List.sublistView(waveData.samples, start, end),
      sampleRate: waveData.sampleRate,
    );
    while (vad.isReady(vadStream)) {
      vad.process(vadStream);
      drainSegments();
    }
  }
  vad.flush(vadStream);
  while (vad.isReady(vadStream)) {
    vad.process(vadStream);
    drainSegments();
  }
  drainSegments();
  sherpa_onnx.writeWave(
      filename: outputWav,
      samples: Float32List.fromList(allSamples),
      sampleRate: vad.sampleRate);
  vadStream.free();
  vad.free();
  print('Saved to $outputWav');
}
