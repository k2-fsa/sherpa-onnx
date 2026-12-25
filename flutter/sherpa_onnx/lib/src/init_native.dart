// Native platform initialization (dart:io available).
import 'dart:io';
import 'dart:ffi';

import 'sherpa_onnx_bindings.dart';

DynamicLibrary loadDylib(String? path) {
  if (Platform.isMacOS) {
    if (path == null) {
      return DynamicLibrary.process();
    } else {
      return DynamicLibrary.open(
        '$path/sherpa_onnx_macos/sherpa-onnx.xcframework/macos-arm64_x86_64/libsherpa-onnx-c-api.dylib',
      );
    }
  }

  if (Platform.isIOS) {
    return DynamicLibrary.process();
  }

  if (Platform.isAndroid || Platform.isLinux) {
    if (path == null) {
      return DynamicLibrary.open('libsherpa-onnx-c-api.so');
    } else {
      return DynamicLibrary.open('$path/libsherpa-onnx-c-api.so');
    }
  }

  if (Platform.isWindows) {
    if (path == null) {
      return DynamicLibrary.open('sherpa-onnx-c-api.dll');
    } else {
      return DynamicLibrary.open('$path\\sherpa-onnx-c-api.dll');
    }
  }

  throw UnsupportedError('Unknown platform: ${Platform.operatingSystem}');
}

DynamicLibrary? _library;
String? _nativeLibraryPath;

String? get nativeLibraryPath => _nativeLibraryPath;
int get nativeLibraryHandle => _library!.handle.address;

void initNativeBindings(String? path, {int? expectedHandle}) {
  // A null path is a valid platform default. Pin the library itself since
  // SherpaOnnxBindings.init caches individual functions, even on partial init.
  final library = _library ?? loadDylib(path);
  if (expectedHandle != null && library.handle.address != expectedHandle) {
    throw StateError('The worker loaded a different sherpa-onnx library');
  }
  if (_library == null) {
    // process() can open even when the native API isn't linked. Allow an
    // explicit retry in that case, before any functions have been cached.
    library.lookup<Void>('SherpaOnnxDecodeOfflineStream');
    _library = library;
    _nativeLibraryPath = path;
  }
  SherpaOnnxBindings.init(library);
}
