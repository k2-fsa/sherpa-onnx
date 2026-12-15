// Copyright (c)  2024  Xiaomi Corporation
import 'dart:ffi';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

import './sherpa_onnx_bindings.dart';
import './offline_speaker_diarization_config.dart';
import './offline_stream.dart';

export './offline_speaker_diarization_config.dart';

/// Offline speaker diarizer.
class OfflineSpeakerDiarization {
  OfflineSpeakerDiarization.fromPtr(
      {required this.ptr, required this.config, required this.sampleRate});

  OfflineSpeakerDiarization._(
      {required this.ptr, required this.config, required this.sampleRate});

  /// Release the native diarizer.
  void free() {
    if (SherpaOnnxBindings.sherpaOnnxDestroyOfflineSpeakerDiarization == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return;
    }
    SherpaOnnxBindings.sherpaOnnxDestroyOfflineSpeakerDiarization?.call(ptr);
    ptr = nullptr;
  }

  /// Create a diarizer from [config].
  factory OfflineSpeakerDiarization(OfflineSpeakerDiarizationConfig config) {
    if (SherpaOnnxBindings.sherpaOnnxCreateOfflineSpeakerDiarization == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    final c = calloc<SherpaOnnxOfflineSpeakerDiarizationConfig>();

    c.ref.segmentation.pyannote.model =
        config.segmentation.pyannote.model.toNativeUtf8();
    c.ref.segmentation.pyannote.windowShiftRatio =
        config.segmentation.pyannote.windowShiftRatio;
    c.ref.segmentation.numThreads = config.segmentation.numThreads;
    c.ref.segmentation.debug = config.segmentation.debug ? 1 : 0;
    c.ref.segmentation.provider = config.segmentation.provider.toNativeUtf8();

    c.ref.embedding.model = config.embedding.model.toNativeUtf8();
    c.ref.embedding.numThreads = config.embedding.numThreads;
    c.ref.embedding.debug = config.embedding.debug ? 1 : 0;
    c.ref.embedding.provider = config.embedding.provider.toNativeUtf8();

    c.ref.clustering.numClusters = config.clustering.numClusters;
    c.ref.clustering.threshold = config.clustering.threshold;
    c.ref.clustering.computeConfidence =
        config.clustering.computeConfidence ? 1 : 0;

    c.ref.minDurationOn = config.minDurationOn;
    c.ref.minDurationOff = config.minDurationOff;

    final ptr =
        SherpaOnnxBindings.sherpaOnnxCreateOfflineSpeakerDiarization?.call(c) ??
            nullptr;

    calloc.free(c.ref.embedding.provider);
    calloc.free(c.ref.embedding.model);
    calloc.free(c.ref.segmentation.provider);
    calloc.free(c.ref.segmentation.pyannote.model);
    calloc.free(c);

    if (ptr == nullptr) {
      throw Exception(
          "Failed to create offline speaker diarization. Please check your config");
    }

    int sampleRate = SherpaOnnxBindings
              .sherpaOnnxOfflineSpeakerDiarizationGetSampleRate
              ?.call(ptr) ?? 0;

    return OfflineSpeakerDiarization._(
        ptr: ptr, config: config, sampleRate: sampleRate);
  }

  /// Process a complete waveform and return speaker-labeled segments.
  List<OfflineSpeakerDiarizationSegment> process(
      {required Float32List samples}) {
    if (SherpaOnnxBindings.sherpaOnnxOfflineSpeakerDiarizationProcess == null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return <OfflineSpeakerDiarizationSegment>[];
    }

    final n = samples.length;
    final Pointer<Float> p = calloc<Float>(n);
    try {
      final pList = p.asTypedList(n);
      pList.setAll(0, samples);

      final r = SherpaOnnxBindings.sherpaOnnxOfflineSpeakerDiarizationProcess
              ?.call(ptr, p, n) ??
          nullptr;
      try {
        return _processImpl(r);
      } finally {
        if (r != nullptr) {
          SherpaOnnxBindings.sherpaOnnxOfflineSpeakerDiarizationDestroyResult
              ?.call(r);
        }
      }
    } finally {
      calloc.free(p);
    }
  }

  /// Run [process] with a progress callback. Return non-zero from [callback] to
  /// stop early; the returned list is then empty.
  List<OfflineSpeakerDiarizationSegment> processWithCallback({
    required Float32List samples,
    required int Function(int numProcessedChunks, int numTotalChunks) callback,
  }) {
    if (SherpaOnnxBindings
            .sherpaOnnxOfflineSpeakerDiarizationProcessWithCallbackNoArg ==
        null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return <OfflineSpeakerDiarizationSegment>[];
    }

    final n = samples.length;
    final Pointer<Float> p = calloc<Float>(n);
    try {
      final pList = p.asTypedList(n);
      pList.setAll(0, samples);

      final wrapper = NativeCallable<
              SherpaOnnxOfflineSpeakerDiarizationProgressCallbackNoArgNative>.isolateLocal(
          (int numProcessedChunks, int numTotalChunks) {
        return callback(numProcessedChunks, numTotalChunks);
      }, exceptionalReturn: 0);
      try {
        final r = SherpaOnnxBindings
                .sherpaOnnxOfflineSpeakerDiarizationProcessWithCallbackNoArg
                ?.call(ptr, p, n, wrapper.nativeFunction) ??
            nullptr;
        try {
          return _processImpl(r);
        } finally {
          if (r != nullptr) {
            SherpaOnnxBindings.sherpaOnnxOfflineSpeakerDiarizationDestroyResult
                ?.call(r);
          }
        }
      } finally {
        wrapper.close();
      }
    } finally {
      calloc.free(p);
    }
  }

  /// Create a stream for one recording. Release it with [OfflineStream.free].
  OfflineStream createStream() {
    if (SherpaOnnxBindings
            .sherpaOnnxOfflineSpeakerDiarizationCreateOfflineStream ==
        null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      throw Exception("Failed to create offline stream");
    }

    final p = SherpaOnnxBindings
            .sherpaOnnxOfflineSpeakerDiarizationCreateOfflineStream
            ?.call(ptr) ??
        nullptr;

    if (p == nullptr) {
      throw Exception("Failed to create offline stream");
    }

    return OfflineStream(ptr: p);
  }

  /// Process [stream] from this diarizer. The caller owns the stream.
  ///
  /// Set Pyannote options with [OfflineStream.setOption].
  /// - `enable_cache` caches segmentation and embeddings only when set to
  ///   `1`. All other values disable caching (default `0`).
  /// - `cluster_threshold` is a cosine distance in [0, 2] and defaults to the
  ///   diarizer's threshold. It is ignored when `numClusters` is positive.
  /// - `min_active_ratio` is in [0, 1] and defaults to 0.2. Use 0 to cluster
  ///   all embeddings.
  /// - `min_duration_on` and `min_duration_off` are nonnegative seconds.
  /// - `window_shift_ratio` is in (0, 1].
  ///
  /// The duration and shift options default to the diarizer's configuration.
  /// With caching disabled, each call drops any cache and runs both models.
  /// With caching enabled, reuse requires the same diarizer, waveform and
  /// effective non-clustering options. Free the stream to release the cache.
  List<OfflineSpeakerDiarizationSegment> processStream({
    required OfflineStream stream,
  }) {
    if (SherpaOnnxBindings.sherpaOnnxOfflineSpeakerDiarizationProcessStream ==
        null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return <OfflineSpeakerDiarizationSegment>[];
    }

    final r = SherpaOnnxBindings
            .sherpaOnnxOfflineSpeakerDiarizationProcessStream
            ?.call(ptr, stream.ptr) ??
        nullptr;
    try {
      return _processImpl(r);
    } finally {
      if (r != nullptr) {
        SherpaOnnxBindings.sherpaOnnxOfflineSpeakerDiarizationDestroyResult
            ?.call(r);
      }
    }
  }

  /// Run [processStream] with a progress callback. Return non-zero from
  /// [callback] to stop early; the returned list is then empty.
  ///
  /// A call that reuses segmentation and embeddings reports (1, 1) once
  /// after reconstructing the segments.
  List<OfflineSpeakerDiarizationSegment> processStreamWithCallback({
    required OfflineStream stream,
    required int Function(int numProcessedChunks, int numTotalChunks) callback,
  }) {
    if (SherpaOnnxBindings
            .sherpaOnnxOfflineSpeakerDiarizationProcessStreamWithCallbackNoArg ==
        null) {
      throw Exception("Please initialize sherpa-onnx first");
    }

    if (ptr == nullptr) {
      return <OfflineSpeakerDiarizationSegment>[];
    }

    final wrapper = NativeCallable<
            SherpaOnnxOfflineSpeakerDiarizationProgressCallbackNoArgNative>.isolateLocal(
        (int numProcessedChunks, int numTotalChunks) {
      return callback(numProcessedChunks, numTotalChunks);
    }, exceptionalReturn: 0);
    try {
      final r = SherpaOnnxBindings
              .sherpaOnnxOfflineSpeakerDiarizationProcessStreamWithCallbackNoArg
              ?.call(ptr, stream.ptr, wrapper.nativeFunction) ??
          nullptr;
      try {
        return _processImpl(r);
      } finally {
        if (r != nullptr) {
          SherpaOnnxBindings.sherpaOnnxOfflineSpeakerDiarizationDestroyResult
              ?.call(r);
        }
      }
    } finally {
      wrapper.close();
    }
  }

  List<OfflineSpeakerDiarizationSegment> _processImpl(
      Pointer<SherpaOnnxOfflineSpeakerDiarizationResult> r) {
    if (r == nullptr) {
      return <OfflineSpeakerDiarizationSegment>[];
    }

    final numSegments = SherpaOnnxBindings
            .sherpaOnnxOfflineSpeakerDiarizationResultGetNumSegments
            ?.call(r) ??
        0;
    final segments = SherpaOnnxBindings
            .sherpaOnnxOfflineSpeakerDiarizationResultSortByStartTime
            ?.call(r) ??
        nullptr;

    if (segments == nullptr) {
      return <OfflineSpeakerDiarizationSegment>[];
    }

    final ans = <OfflineSpeakerDiarizationSegment>[];
    for (int i = 0; i != numSegments; ++i) {
      final s = segments + i;

      final tmp = OfflineSpeakerDiarizationSegment(
          start: s.ref.start,
          end: s.ref.end,
          speaker: s.ref.speaker,
          confidence: s.ref.confidence);
      ans.add(tmp);
    }

    SherpaOnnxBindings.sherpaOnnxOfflineSpeakerDiarizationDestroySegment
        ?.call(segments);

    return ans;
  }

  Pointer<SherpaOnnxOfflineSpeakerDiarization> ptr;
  OfflineSpeakerDiarizationConfig config;
  final int sampleRate;
}
