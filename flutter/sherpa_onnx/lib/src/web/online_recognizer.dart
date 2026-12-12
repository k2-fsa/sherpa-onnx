// Copyright (c)  2026  Xiaomi Corporation
// Web implementation of OnlineRecognizer using dart:js_interop.
import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import '../online_recognizer_config.dart';
import 'init.dart';
import 'online_stream.dart';

export '../online_recognizer_config.dart';

/// Streaming speech recognizer.
///
/// Create one from an [OnlineRecognizerConfig], then feed chunks to an
/// [OnlineStream] and call [decode] while [isReady] is true. Read the current
/// hypothesis with [getResult], and call [reset] once [isEndpoint] reports the
/// end of an utterance.
///
/// Per-stream hotwords are not supported on the web build yet; set
/// [OnlineRecognizerConfig.hotwordsFile] for recognizer-wide hotwords instead.
class OnlineRecognizer {
  OnlineRecognizer._({required this.ptr, required this.config});

  /// Create a recognizer from [config].
  ///
  /// The user is responsible for calling [free] on the returned instance.
  factory OnlineRecognizer(OnlineRecognizerConfig config) {
    final m = getModule();

    // Use OnlineRecognizer class from sherpa-onnx-asr.js.
    final recognizerCtor =
        globalContext.getProperty('OnlineRecognizer'.toJS) as JSFunction?;
    if (recognizerCtor == null) {
      throw StateError(
          'OnlineRecognizer not found. Is sherpa-onnx-asr.js loaded?');
    }

    final handle =
        recognizerCtor.callAsConstructor(_buildConfig(config), m) as JSObject?;
    if (handle == null) {
      throw StateError('Failed to create OnlineRecognizer');
    }

    // The wrapper stores the pointer it got back from WASM, and that pointer is
    // 0 when the models could not be loaded. A zero handle is never usable:
    // creating a stream from it aborts inside WASM, so fail here instead.
    final rawHandle = handle.getProperty('handle'.toJS);
    final ptrValue = rawHandle == null || rawHandle.isUndefinedOrNull
        ? 0
        : (rawHandle as JSNumber).toDartInt;
    if (ptrValue == 0) {
      final freeFn = handle.getProperty('free'.toJS) as JSFunction?;
      freeFn?.callAsFunction(handle);
      throw StateError(
          'Failed to create OnlineRecognizer: sherpa-onnx returned a null '
          'handle. Check that every model path in the config exists and that '
          'the model files match the recognizer type.');
    }

    return OnlineRecognizer._(ptr: handle, config: config);
  }

  final dynamic ptr;
  final OnlineRecognizerConfig config;
  bool _freed = false;

  /// Release the recognizer and the models it holds.
  void free() {
    if (_freed) return;
    final handle = ptr as JSObject;
    final freeFn = handle.getProperty('free'.toJS) as JSFunction?;
    freeFn?.callAsFunction(handle);
    _freed = true;
  }

  /// Create a streaming input stream.
  ///
  /// Per-stream [hotwords] are not supported on web yet: the WASM binary does
  /// not export `SherpaOnnxCreateOnlineStreamWithHotwords`. Passing a
  /// non-empty value throws an [UnsupportedError]; set
  /// [OnlineRecognizerConfig.hotwordsFile] to use recognizer-wide hotwords.
  OnlineStream createStream({String hotwords = ''}) {
    if (hotwords.isNotEmpty) {
      throw UnsupportedError(
          'Per-stream hotwords are not supported on web yet: the WASM build '
          'does not export SherpaOnnxCreateOnlineStreamWithHotwords. '
          'Set hotwordsFile in OnlineRecognizerConfig to use recognizer-wide '
          'hotwords.');
    }

    final handle = ptr as JSObject;
    final createStreamFn =
        handle.getProperty('createStream'.toJS) as JSFunction?;
    final streamHandle = createStreamFn?.callAsFunction(handle);
    if (streamHandle == null) {
      throw Exception('Failed to create OnlineStream');
    }
    return OnlineStream(ptr: streamHandle);
  }

  /// Return `true` if the recognizer has enough audio to run another step.
  bool isReady(OnlineStream stream) {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('isReady'.toJS) as JSFunction?;
    if (fn == null) return false;
    final result = fn.callAsFunction(handle, stream.ptr as JSObject);
    return (result as JSBoolean?)?.toDart ?? false;
  }

  /// Decode one incremental step for [stream].
  void decode(OnlineStream stream) {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('decode'.toJS) as JSFunction?;
    fn?.callAsFunction(handle, stream.ptr as JSObject);
  }

  /// Return `true` if endpointing rules say the current utterance has ended.
  ///
  /// The rules come from [OnlineRecognizerConfig.enableEndpoint] and the
  /// `rule1MinTrailingSilence`, `rule2MinTrailingSilence` and
  /// `rule3MinUtteranceLength` settings.
  bool isEndpoint(OnlineStream stream) {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('isEndpoint'.toJS) as JSFunction?;
    if (fn == null) return false;
    final result = fn.callAsFunction(handle, stream.ptr as JSObject);
    return (result as JSBoolean?)?.toDart ?? false;
  }

  /// Reset stream state after an endpoint or utterance boundary.
  void reset(OnlineStream stream) {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('reset'.toJS) as JSFunction?;
    fn?.callAsFunction(handle, stream.ptr as JSObject);
  }

  /// Fetch the current recognition hypothesis.
  OnlineRecognizerResult getResult(OnlineStream stream) {
    final handle = ptr as JSObject;
    final fn = handle.getProperty('getResult'.toJS) as JSFunction?;
    final jsResult = fn?.callAsFunction(handle, stream.ptr as JSObject);
    if (jsResult == null) {
      return OnlineRecognizerResult(text: '', tokens: [], timestamps: []);
    }

    final result = jsResult as JSObject;
    return OnlineRecognizerResult(
      text: (result.getProperty('text'.toJS) as JSString?)?.toDart ?? '',
      tokens: _jsArrayToStringList(result.getProperty('tokens'.toJS)),
      timestamps: _jsArrayToDoubleList(result.getProperty('timestamps'.toJS)),
    );
  }
}

/// Build the JS config object expected by sherpa-onnx-asr.js.
JSObject _buildConfig(OnlineRecognizerConfig config) {
  final jsConfig = JSObject();

  // Feature config.
  final feat = JSObject();
  feat['sampleRate'] = config.feat.sampleRate.toJS;
  feat['featureDim'] = config.feat.featureDim.toJS;
  jsConfig['featConfig'] = feat;

  // Model config.
  jsConfig['modelConfig'] = _buildModelConfig(config.model);

  // Homophone replacer config.
  final hr = JSObject();
  hr['lexicon'] = config.hr.lexicon.toJS;
  hr['ruleFsts'] = config.hr.ruleFsts.toJS;
  jsConfig['hr'] = hr;

  // CTC FST decoder config.
  final ctcFstDecoderConfig = JSObject();
  ctcFstDecoderConfig['graph'] = config.ctcFstDecoderConfig.graph.toJS;
  ctcFstDecoderConfig['maxActive'] = config.ctcFstDecoderConfig.maxActive.toJS;
  jsConfig['ctcFstDecoderConfig'] = ctcFstDecoderConfig;

  // Scalar fields.
  jsConfig['decodingMethod'] = config.decodingMethod.toJS;
  jsConfig['maxActivePaths'] = config.maxActivePaths.toJS;
  jsConfig['enableEndpoint'] = (config.enableEndpoint ? 1 : 0).toJS;
  jsConfig['rule1MinTrailingSilence'] = config.rule1MinTrailingSilence.toJS;
  jsConfig['rule2MinTrailingSilence'] = config.rule2MinTrailingSilence.toJS;
  jsConfig['rule3MinUtteranceLength'] = config.rule3MinUtteranceLength.toJS;
  jsConfig['hotwordsFile'] = config.hotwordsFile.toJS;
  jsConfig['hotwordsScore'] = config.hotwordsScore.toJS;
  jsConfig['ruleFsts'] = config.ruleFsts.toJS;
  jsConfig['ruleFars'] = config.ruleFars.toJS;
  jsConfig['blankPenalty'] = config.blankPenalty.toJS;

  return jsConfig;
}

/// Build the `modelConfig` object expected by sherpa-onnx-asr.js.
///
/// The JS wrapper reads exactly these model entries; anything else in
/// `OnlineModelConfig` is not used by the online path.
JSObject _buildModelConfig(OnlineModelConfig model) {
  final jsModel = JSObject();

  // Transducer.
  final transducer = JSObject();
  transducer['encoder'] = model.transducer.encoder.toJS;
  transducer['decoder'] = model.transducer.decoder.toJS;
  transducer['joiner'] = model.transducer.joiner.toJS;
  jsModel['transducer'] = transducer;

  // Paraformer.
  final paraformer = JSObject();
  paraformer['encoder'] = model.paraformer.encoder.toJS;
  paraformer['decoder'] = model.paraformer.decoder.toJS;
  jsModel['paraformer'] = paraformer;

  // Zipformer2 CTC.
  final zipformer2Ctc = JSObject();
  zipformer2Ctc['model'] = model.zipformer2Ctc.model.toJS;
  jsModel['zipformer2Ctc'] = zipformer2Ctc;

  // NeMo CTC.
  final nemoCtc = JSObject();
  nemoCtc['model'] = model.nemoCtc.model.toJS;
  jsModel['nemoCtc'] = nemoCtc;

  // T-one CTC.
  final toneCtc = JSObject();
  toneCtc['model'] = model.toneCtc.model.toJS;
  jsModel['toneCtc'] = toneCtc;

  // Scalar fields.
  jsModel['tokens'] = model.tokens.toJS;
  jsModel['numThreads'] = model.numThreads.toJS;
  jsModel['provider'] = model.provider.toJS;
  jsModel['debug'] = (model.debug ? 1 : 0).toJS;
  jsModel['modelType'] = model.modelType.toJS;
  jsModel['modelingUnit'] = model.modelingUnit.toJS;
  jsModel['bpeVocab'] = model.bpeVocab.toJS;

  return jsModel;
}

List<String> _jsArrayToStringList(JSAny? value) {
  if (value == null) return [];
  final arr = value as JSArray;
  final length = arr.getProperty('length'.toJS)!.dartify()! as int;
  final list = <String>[];
  for (int i = 0; i < length; i++) {
    list.add((arr.getProperty(i.toJS) as JSString).toDart);
  }
  return list;
}

List<double> _jsArrayToDoubleList(JSAny? value) {
  if (value == null) return [];
  final arr = value as JSArray;
  final length = arr.getProperty('length'.toJS)!.dartify()! as int;
  final list = <double>[];
  for (int i = 0; i < length; i++) {
    list.add((arr.getProperty(i.toJS) as JSNumber).toDartDouble);
  }
  return list;
}
