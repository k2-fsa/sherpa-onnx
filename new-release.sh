#!/usr/bin/env bash

set -ex

cd "$(dirname "$0")"

old_version_code=20261122
new_version_code=20261209

old_version="2\.0\.3"
new_version="2\.0\.4"

replace_str="s/$old_version/$new_version/g"

# Restrict recursive updates to tracked files, excluding local build trees.
find() {
  local directory="${1#./}"
  local file
  shift
  if [ "$directory" = "." ]; then
    directory=""
  else
    directory="${directory}/"
  fi
  while IFS= read -r -d '' file; do
    command find "$file" "$@"
  done < <(git ls-files -z -- "${directory}*")
}

sed -i.bak "$replace_str" ./CMakeLists.txt
# Update binary URLs only; checksums are refreshed after publishing the assets.
sed -i.bak "/sherpa-onnx-v/s/$old_version/$new_version/g" ./Package.swift

sed -i.bak "$replace_str" ./sherpa-onnx/csrc/version.cc
sha1=$(git describe --match=NeVeRmAtCh --always --abbrev=8)
date=$(git log -1 --format=%ad --date=local)

find android -name "build.gradle" -type f -exec sed -i.bak "s/versionName \"$old_version\"/versionName \"$new_version\"/g" {} \;
find android -name "build.gradle.kts" -type f -exec sed -i.bak "s/versionName = \"$old_version\"/versionName = \"$new_version\"/g" {} \;

find android -name "build.gradle" -type f -exec sed -i.bak "s/versionCode $old_version_code/versionCode $new_version_code/g" {} \;
find android -name "build.gradle.kts" -type f -exec sed -i.bak "s/versionCode = $old_version_code/versionCode = $new_version_code/g" {} \;

find . -name "build*.sh" -type f -exec sed -i.bak "s/$old_version_code/$new_version_code/g" {} \;

sed -i.bak "s/  static const char \*sha1.*/  static const char \*sha1 = \"$sha1\";/g" ./sherpa-onnx/csrc/version.cc
sed -i.bak "s/  static const char \*date.*/  static const char \*date = \"$date\";/g" ./sherpa-onnx/csrc/version.cc

find scripts/wheel -name "setup.py" -type f -exec sed -i.bak "$replace_str" {} \;
sed -i.bak "$replace_str" ./setup.py

find ./ios-swift -name "project.pbxproj" -type f -exec sed -i.bak "$replace_str" {} \;
find ./ios-swiftui -name "project.pbxproj" -type f -exec sed -i.bak "$replace_str" {} \;
find ./ios-swiftui -name "README.md" -type f -exec sed -i.bak "$replace_str" {} \;
find ./spm-examples -name "Package.swift" -type f -exec sed -i.bak "$replace_str" {} \;

sed -i.bak "$replace_str" ./build-ios.sh
sed -i.bak "$replace_str" ./build-ios-shared.sh
sed -i.bak "$replace_str" ./build-ios-no-tts.sh
sed -i.bak "$replace_str" ./build-macos.sh
sed -i.bak "$replace_str" ./build-macos-shared.sh
sed -i.bak "$replace_str" ./build-macos-shared-sherpa-with-static-onnxruntime.sh
sed -i.bak "$replace_str" ./build-ios-shared-sherpa-with-static-onnxruntime.sh

for f in ./build*.sh; do
  sed -i.bak "s/$old_version_code/$new_version_code/g" "$f"
done

sed -i.bak "$replace_str" ./pom.xml
sed -i.bak "$replace_str" ./sherpa-onnx/java-api/pom.xml
sed -i.bak "$replace_str" ./sherpa-onnx/java-api/README.md
sed -i.bak "$replace_str" ./jitpack.yml
sed -i.bak "$replace_str" ./android/SherpaOnnxAar/README.md

find java-api-examples -name "README.md" -type f -exec sed -i.bak "$replace_str" {} \;
find java-api-examples -name "build.gradle" -type f -exec sed -i.bak "$replace_str" {} \;
find java-api-examples -name "build.gradle.kts" -type f -exec sed -i.bak "$replace_str" {} \;
find java-api-examples -name "pom.xml" -type f -exec sed -i.bak "$replace_str" {} \;

find ./rust-api-examples -name "*.md" -type f -exec sed -i.bak "$replace_str" {} \;
find ./rust-api-examples -name "*.toml" -type f -exec sed -i.bak "$replace_str" {} \;

find sherpa-onnx/rust -name "*.rs" -type f -exec sed -i.bak "$replace_str" {} \;
# Preserve historical release references in the Windows ARM64 compatibility note.
find sherpa-onnx/rust -name "*.md" ! -path "sherpa-onnx/rust/sherpa-onnx/README.md" -type f -exec sed -i.bak "$replace_str" {} \;
sed -i.bak "/^sherpa-onnx = /s/$old_version/$new_version/g" sherpa-onnx/rust/sherpa-onnx/README.md
find sherpa-onnx/rust -name "*.toml" -type f -exec sed -i.bak "$replace_str" {} \;

find tauri-examples -name "*.json" -type f -exec sed -i.bak "$replace_str" {} \;
find tauri-examples -name "*.toml" -type f -exec sed -i.bak "$replace_str" {} \;
find tauri-examples -name "*.md" -type f -exec sed -i.bak "$replace_str" {} \;
find tauri-examples -name "*.sh" -type f -exec sed -i.bak "$replace_str" {} \;

find android -name build.gradle -type f -exec sed -i.bak "s/sherpa-onnx:v$old_version/sherpa-onnx:v$new_version/g" {} \;
find android -name build.gradle.kts -type f -exec sed -i.bak "s/sherpa-onnx:v$old_version/sherpa-onnx:v$new_version/g" {} \;

find flutter -name "*.yaml" -type f -exec sed -i.bak "$replace_str" {} \;
find dart-api-examples -name "*.yaml" -type f -exec sed -i.bak "$replace_str" {} \;
find dart-api-examples -name "*.md" -type f -exec sed -i.bak "$replace_str" {} \;
find flutter-examples -name "*.yaml" -type f -exec sed -i.bak "$replace_str" {} \;
find flutter -name "*.podspec" -type f -exec sed -i.bak "$replace_str" {} \;
find nodejs-addon-examples -name package.json -type f -exec sed -i.bak "$replace_str" {} \;
find nodejs-examples -name package.json -type f -exec sed -i.bak "$replace_str" {} \;

find harmony-os -name "README.md" -type f -exec sed -i.bak "$replace_str" {} \;
find harmony-os -name oh-package.json5 -type f -exec sed -i.bak "$replace_str" {} \;
find harmony-os -name BuildProfile.ets -type f -exec sed -i.bak "$replace_str" {} \;

find mfc-examples -name "README.md" -type f -exec sed -i.bak "$replace_str" {} \;

sed -i.bak "$replace_str" .github/scripts/test-xcframework.sh

find .github/workflows -name "*.yaml" -type f -exec sed -i.bak "$replace_str" {} \;

while IFS= read -r -d '' file; do
  rm -f "$file.bak"
done < <(git ls-files -z)

