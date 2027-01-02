# Maven examples

This Maven project compiles the shared sources in `../src/main/java` and
downloads the released sherpa-onnx JVM and native artifacts from JitPack. It
does not build sherpa-onnx from source.

```bash
mvn package
mvn exec:java -Dexample.mainClass=VersionTest
mvn exec:java -Dexample.mainClass=VadAsr -Dexec.args="silero whisper"
```

The POM detects the host platform and selects the matching native package. It
supports Linux x64/ARM64, macOS x64/ARM64, and Windows x64/ARM64/x86. To
cross-target explicitly, set `sherpa.native.classifier`:

```bash
mvn -Dsherpa.native.classifier=linux-x64 package
```

| Host platform | Maven property value |
|---|---|
| Linux x64 | `linux-x64` |
| Linux ARM64 | `linux-aarch64` |
| macOS x64 | `osx-x64` |
| macOS ARM64 | `osx-aarch64` |
| Windows x64 | `win-x64` |
| Windows ARM64 | `win-arm64` |
| Windows x86 | `win-x86` |

Piper phonemization examples require a published Piper native JAR. Piper does not publish a Windows x86 native JAR, so those examples cannot run on Windows x86; other sherpa-onnx examples are supported.
