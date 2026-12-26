// Copyright (c)  2026  Xiaomi Corporation
//
// This file shows how to use the speech enhancement API with VoxLock models
// and a voice sample.
//
// VoxLock is a target-speaker voice isolation model. It keeps the voice of one
// speaker, e.g., the caller in a phone call, and removes the other voices.
//
// The model is from https://github.com/arbazsiddiqui/voxlock
//
// This example provides a voice sample of the speaker to keep, so VoxLock
// isolates that speaker from the first sample. The voice sample must have at
// least 3 seconds of the speaker's voice; from a longer file, VoxLock uses the
// loudest 3 seconds within its first 30 seconds. See
// ./speech-enhancement-voxlock.swift if you don't have a voice sample.
//
// Please refer to
// https://github.com/k2-fsa/sherpa-onnx/releases/tag/speech-enhancement-models
// to download files used in this script
//
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/sherpa-onnx-voxlock-int8.tar.bz2
// tar xvf sherpa-onnx-voxlock-int8.tar.bz2

import Foundation

func run() {
  var config = sherpaOnnxOfflineSpeechDenoiserConfig(
    model: sherpaOnnxOfflineSpeechDenoiserModelConfig(
      voxlock: sherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig(
        enrollModel: "./sherpa-onnx-voxlock-int8/enroll.onnx",
        chunkModel: "./sherpa-onnx-voxlock-int8/chunk_int8.onnx",
        voiceSample: "./sherpa-onnx-voxlock-int8/test_wavs/en-voice-sample-f.wav")))

  let sd = SherpaOnnxOfflineSpeechDenoiserWrapper(config: &config)

  let wave = SherpaOnnxWaveWrapper.readWave(
    filename: "./sherpa-onnx-voxlock-int8/test_wavs/en-combined.wav")

  assert(wave.sampleRate == 16000)

  let samples = wave.samples

  let begin = Date()
  let audio = sd.run(samples: samples, sampleRate: wave.sampleRate)
  let elapsedSeconds = Date().timeIntervalSince(begin)

  let filename = "voxlock-enhanced-with-voice-sample-16k.wav"
  let ok = audio.save(filename: filename)
  if ok == 1 {
    print("\nSaved to:\(filename)")
  } else {
    print("Failed to save to \(filename)")
  }

  let duration = Double(samples.count) / Double(wave.sampleRate)
  print(String(format: "Elapsed seconds: %.3f", elapsedSeconds))
  print(String(format: "Audio duration in seconds: %.3f", duration))
  print(
    String(format: "RTF: %.3f/%.3f = %.3f", elapsedSeconds, duration, elapsedSeconds / duration))
}

@main
struct App {
  static func main() {
    run()
  }
}
