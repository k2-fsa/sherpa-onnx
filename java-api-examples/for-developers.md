# Building and running Java examples without Maven or Gradle

This guide is for developers who want to build the native JNI library from this checkout and run an example with `javac` and `java` directly. The usual Maven, Gradle, and Gradle Kotlin DSL instructions are in [README.md](README.md).

Run the commands from the sherpa-onnx repository root. You need a CMake toolchain for your platform and a JDK with `javac`, `jar`, and `java` on `PATH`. CMake downloads the matching ONNX Runtime package when it is not already installed.

## Build the JNI and ONNX Runtime libraries

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DSHERPA_ONNX_ENABLE_JNI=ON \
  -DSHERPA_ONNX_ENABLE_PYTHON=OFF \
  -DSHERPA_ONNX_ENABLE_C_API=OFF \
  -DSHERPA_ONNX_ENABLE_TESTS=OFF \
  -DSHERPA_ONNX_ENABLE_BINARY=OFF \
  -DSHERPA_ONNX_ENABLE_PORTAUDIO=OFF \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/install"

cmake --build build --config Release --target install --parallel 4
```

The install directory contains `sherpa-onnx-jni` and the ONNX Runtime library under `build/install/lib`. On Windows, CMake may also place DLLs under `build/install/bin`; the command below uses the `lib` directory where the JNI target and ONNX Runtime DLL are installed.

## Build the JVM API JAR with Maven

The Java API is a Maven project. Build its JAR from the repository root:

```bash
mvn -f sherpa-onnx/java-api/pom.xml package
```

Maven writes the JAR to `sherpa-onnx/java-api/target/sherpa-onnx-jvm-2.0.4.jar`.

## Compile and run an example directly

The example sources are in `java-api-examples/src/main/java`. This example uses `VersionTest`, which does not need model files. Replace `VersionTest.java` and `VersionTest` with the source file and class name you want to run. For an example that uses models, follow its download commands in [README.md](README.md); run the Java process with `java-api-examples` as its working directory so relative model paths resolve.

### Linux and macOS

```bash
repo_root="$PWD"
api_jar="$repo_root/sherpa-onnx/java-api/target/sherpa-onnx-jvm-2.0.4.jar"
example_classes="$repo_root/build/example-classes"
mkdir -p "$example_classes"

javac -encoding UTF-8 -cp "$api_jar" \
  -d "$example_classes" \
  java-api-examples/src/main/java/VersionTest.java

cd java-api-examples
java \
  -Dsherpa_onnx.native.path="$repo_root/build/install/lib" \
  -cp "$api_jar:$example_classes" \
  VersionTest
```

### Windows PowerShell

```powershell
$repoRoot = (Get-Location).Path
$apiJar = Join-Path $repoRoot 'sherpa-onnx/java-api/target/sherpa-onnx-jvm-2.0.4.jar'
$exampleClasses = Join-Path $repoRoot 'build/example-classes'
New-Item -ItemType Directory -Force $exampleClasses | Out-Null

javac -encoding UTF-8 -cp $apiJar `
  -d $exampleClasses `
  java-api-examples/src/main/java/VersionTest.java

Set-Location java-api-examples
java `
  "-Dsherpa_onnx.native.path=$repoRoot/build/install/lib" `
  -cp "$apiJar;$exampleClasses" `
  VersionTest
```

`LibraryUtils` reads `sherpa_onnx.native.path`, loads `onnxruntime` first when it is present, and then loads `sherpa-onnx-jni` from that directory. This avoids packaging native files into a JAR or setting a system-wide library path.

For examples that use Piper phonemization, add the matching `piper-phonemize` JVM JAR to the `javac -cp` and `java -cp` values, and make its matching native libraries available as documented by the piper-phonemize project. Other examples only need the sherpa-onnx JVM JAR and the two native libraries built above.
