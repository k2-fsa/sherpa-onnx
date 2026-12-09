#!/usr/bin/env bash

set -euo pipefail

# JitPack checks out the requested tag. Use that tag so future releases don't
# keep downloading the artifacts from the version that configured this file.
tag="$(git describe --tags --exact-match HEAD)"
version="${tag#v}"
if [[ "$version" == "$tag" ]]; then
  echo "Expected a release tag beginning with 'v', got: $tag" >&2
  exit 1
fi

release_url="https://github.com/k2-fsa/sherpa-onnx/releases/download/${tag}"
artifacts=(
  "sherpa-onnx-${version}.aar"
  "sherpa-onnx-jvm-${version}.jar"
  "sherpa-onnx-native-lib-linux-aarch64-${version}.jar"
  "sherpa-onnx-native-lib-linux-x64-${version}.jar"
  "sherpa-onnx-native-lib-osx-aarch64-${version}.jar"
  "sherpa-onnx-native-lib-osx-x64-${version}.jar"
  "sherpa-onnx-native-lib-win-x64-${version}.jar"
  "sherpa-onnx-native-lib-win-arm64-${version}.jar"
)

for artifact in "${artifacts[@]}"; do
  curl --fail --location --retry 3 --output "$artifact" "${release_url}/${artifact}"
done

# The aggregate JVM artifact depends on all platform-native jars. The Java
# loader selects the resource directory matching the current OS and CPU.
aggregate_dir="$(mktemp -d)"
aggregate_pom="${aggregate_dir}/aggregate.pom"
aggregate_jar="${aggregate_dir}/aggregate.jar"
trap 'rm -rf "$aggregate_dir"' EXIT
cat > "$aggregate_pom" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<project xmlns="http://maven.apache.org/POM/4.0.0"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://maven.apache.org/POM/4.0.0 https://maven.apache.org/xsd/maven-4.0.0.xsd">
  <modelVersion>4.0.0</modelVersion>
  <groupId>com.github.k2-fsa</groupId>
  <artifactId>sherpa-onnx</artifactId>
  <version>${version}</version>
  <packaging>jar</packaging>
  <dependencies>
    <dependency>
      <groupId>com.github.k2-fsa.sherpa-onnx</groupId>
      <artifactId>sherpa-onnx-jvm</artifactId>
      <version>${version}</version>
    </dependency>
EOF

for platform in linux-aarch64 linux-x64 osx-aarch64 osx-x64 win-x64 win-arm64; do
  cat >> "$aggregate_pom" <<EOF
    <dependency>
      <groupId>com.github.k2-fsa.sherpa-onnx</groupId>
      <artifactId>sherpa-onnx-native-lib-${platform}</artifactId>
      <version>${version}</version>
    </dependency>
EOF
done

cat >> "$aggregate_pom" <<'EOF'
  </dependencies>
</project>
EOF

# The aggregate jar intentionally has no classes. Its dependencies provide the
# JVM API and native resources, while this jar keeps the coordinate a normal
# JVM artifact for Maven and Gradle consumers.
jar --create --file "$aggregate_jar" -C "$aggregate_dir" .

# Keep publishing the release AAR alongside the root coordinate. The custom
# root POM installed below makes the coordinate work as the desktop/JVM
# aggregate while leaving the AAR file available to consumers that request it.
mvn install:install-file \
  -Dfile="sherpa-onnx-${version}.aar" \
  -DgroupId=com.github.k2-fsa \
  -DartifactId=sherpa-onnx \
  -Dversion="$version" \
  -Dpackaging=aar \
  -DgeneratePom=true

mvn install:install-file \
  -Dfile="sherpa-onnx-jvm-${version}.jar" \
  -DgroupId=com.github.k2-fsa.sherpa-onnx \
  -DartifactId=sherpa-onnx-jvm \
  -Dversion="$version" \
  -Dpackaging=jar \
  -DgeneratePom=true

for platform in linux-aarch64 linux-x64 osx-aarch64 osx-x64 win-x64 win-arm64; do
  mvn install:install-file \
    -Dfile="sherpa-onnx-native-lib-${platform}-${version}.jar" \
    -DgroupId=com.github.k2-fsa.sherpa-onnx \
    -DartifactId="sherpa-onnx-native-lib-${platform}" \
    -Dversion="$version" \
    -Dpackaging=jar \
    -DgeneratePom=true
done

# Install the aggregate POM last so it replaces the generated POM from the AAR
# installation. Every host then receives the same dependency metadata instead
# of JitPack inferring only the build host's native platform.
mvn install:install-file \
  -Dfile="$aggregate_jar" \
  -DpomFile="$aggregate_pom"
