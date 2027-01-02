# Gradle Kotlin DSL examples

The Gradle Kotlin DSL project compiles the shared Java sources in
`../src/main/java` and downloads the released sherpa-onnx JVM and native
artifacts. It does not build sherpa-onnx from source.

```bash
cd java-api-examples/gradle-kts-examples
./gradlew build
./gradlew run -PexampleMainClass=VersionTest
```

Choose any example class by setting `exampleMainClass`. For example, after
downloading the model files required by the example:

```bash
./gradlew run -PexampleMainClass=NonStreamingDecodeFileVosk
./gradlew run -PexampleMainClass=VadAsr --args="silero whisper"
```

The `run` task uses `java-api-examples` as its working directory. Place model
and audio files there as expected by the selected example. The native artifact
is detected from the host OS and architecture. To select it explicitly, use
`./gradlew -PnativeClassifier=linux-x64 build`.

Supported native classifiers are `linux-x64`, `linux-aarch64`, `osx-x64`,
`osx-aarch64`, `win-x64`, `win-arm64`, and `win-x86`.

Piper phonemization examples require a published Piper native JAR. Piper does not publish a Windows x86 native JAR, so those examples cannot run on Windows x86; other sherpa-onnx examples are supported.
