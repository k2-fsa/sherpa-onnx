// Copyright (c)  2026  Xiaomi Corporation
// Web stub for the offline text stream -- not yet implemented.
// TODO: implement using dart:js_interop and the corresponding JS wrapper.

/// Input stream for offline machine translation.
class OfflineTextStream {
  OfflineTextStream({required this.ptr});

  void free() {}
  void setSourceText(String text) {}
  void setOption({required String key, required String value}) {}
  String getOption({required String key}) => '';
  bool hasOption({required String key}) => false;

  dynamic ptr;
}
