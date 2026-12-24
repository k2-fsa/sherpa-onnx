// sherpa-onnx/csrc/file-utils.cc
//
// Copyright (c)  2022-2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/file-utils.h"

#include <cstdint>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/stat.h>

#include <climits>
#include <cstdlib>
#endif

#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

std::ifstream OpenInputFile(const std::string &filename,
                            std::ios_base::openmode mode) {
#ifdef _WIN32
  return std::ifstream(ToWideString(filename).c_str(), mode);
#else
  return std::ifstream(filename, mode);
#endif
}

std::ofstream OpenOutputFile(const std::string &filename,
                             std::ios_base::openmode mode) {
#ifdef _WIN32
  return std::ofstream(ToWideString(filename).c_str(), mode);
#else
  return std::ofstream(filename, mode);
#endif
}

bool FileExists(const std::string &filename) {
#ifdef _WIN32
  DWORD attributes = GetFileAttributesW(ToWideString(filename).c_str());
  return attributes != INVALID_FILE_ATTRIBUTES &&
         !(attributes & FILE_ATTRIBUTE_DIRECTORY);
#else
  struct stat file_stat = {};
  return stat(filename.c_str(), &file_stat) == 0 && S_ISREG(file_stat.st_mode);
#endif
}

#if __ANDROID_API__ >= 9
bool FileExists(AAssetManager *mgr, const std::string &filename) {
  std::unique_ptr<AAsset, decltype(&AAsset_close)> asset(
      AAssetManager_open(mgr, filename.c_str(), AASSET_MODE_BUFFER),
      AAsset_close);
  return asset != nullptr;
}
#endif

#if __OHOS__
bool FileExists(NativeResourceManager *mgr, const std::string &filename) {
  std::unique_ptr<RawFile, decltype(&OH_ResourceManager_CloseRawFile)> fp(
      OH_ResourceManager_OpenRawFile(mgr, filename.c_str()),
      OH_ResourceManager_CloseRawFile);
  return fp != nullptr;
}
#endif

void AssertFileExists(const std::string &filename) {
  if (!FileExists(filename)) {
    SHERPA_ONNX_LOGE("filename '%s' does not exist", filename.c_str());
    SHERPA_ONNX_EXIT(-1);
  }
}

std::vector<char> ReadFile(const std::string &filename) {
  if (filename.empty()) {
    return {};
  }

  std::ifstream file =
      OpenInputFile(filename, std::ios::binary | std::ios::ate);
  if (!file.is_open()) {
    return {};
  }

  std::streamsize size = file.tellg();
  if (size < 0) {
    return {};
  }
  file.seekg(0, std::ios::beg);

  std::vector<char> buffer(static_cast<size_t>(size));
  if (!file.read(buffer.data(), size)) {
    return {};
  }

  return buffer;
}

#if __ANDROID_API__ >= 9
std::vector<char> ReadFile(AAssetManager *mgr, const std::string &filename) {
  if (!filename.empty() && filename[0] == '/') {
    SHERPA_ONNX_LOGE(
        "You are using an absolute path '%s', but assetManager is NOT set to "
        "null.",
        filename.c_str());

    SHERPA_ONNX_LOGE(
        "Please set assetManager to null when you load model files from the SD "
        "card");

    SHERPA_ONNX_LOGE(
        "See also https://github.com/k2-fsa/sherpa-onnx/issues/2562");
  }

  std::unique_ptr<AAsset, decltype(&AAsset_close)> asset(
      AAssetManager_open(mgr, filename.c_str(), AASSET_MODE_BUFFER),
      AAsset_close);
  if (!asset) {
    __android_log_print(ANDROID_LOG_FATAL, "sherpa-onnx",
                        "Read binary file: Load '%s' failed", filename.c_str());
    SHERPA_ONNX_EXIT(-1);
  }

  auto p = reinterpret_cast<const char *>(AAsset_getBuffer(asset.get()));
  size_t asset_length = AAsset_getLength(asset.get());

  return std::vector<char>(p, p + asset_length);
}

bool TryReadFile(AAssetManager *mgr, const std::string &filename,
                 std::vector<char> *buf) {
  if (!buf) {
    return false;
  }

  buf->clear();

  if (!mgr) {
    SHERPA_ONNX_LOGE("AAssetManager is null when reading '%s'",
                     filename.c_str());
    return false;
  }

  if (!filename.empty() && filename[0] == '/') {
    SHERPA_ONNX_LOGE(
        "You are using an absolute path '%s', but assetManager is NOT set to "
        "null.",
        filename.c_str());

    SHERPA_ONNX_LOGE(
        "Please set assetManager to null when you load model files from the SD "
        "card");

    SHERPA_ONNX_LOGE(
        "See also https://github.com/k2-fsa/sherpa-onnx/issues/2562");
  }

  std::unique_ptr<AAsset, decltype(&AAsset_close)> asset(
      AAssetManager_open(mgr, filename.c_str(), AASSET_MODE_BUFFER),
      AAsset_close);
  if (!asset) {
    SHERPA_ONNX_LOGE("Read binary file: Load '%s' failed", filename.c_str());
    return false;
  }

  auto asset_length = AAsset_getLength(asset.get());
  if (asset_length < 0) {
    SHERPA_ONNX_LOGE("Read binary file: Invalid length for '%s'",
                     filename.c_str());
    return false;
  }

  if (asset_length == 0) {
    return true;
  }

  auto p = reinterpret_cast<const char *>(AAsset_getBuffer(asset.get()));
  if (!p) {
    SHERPA_ONNX_LOGE("Read binary file: Get buffer for '%s' failed",
                     filename.c_str());
    return false;
  }

  buf->assign(p, p + static_cast<size_t>(asset_length));
  return true;
}
#endif

#if __OHOS__
std::vector<char> ReadFile(NativeResourceManager *mgr,
                           const std::string &filename) {
  std::unique_ptr<RawFile, decltype(&OH_ResourceManager_CloseRawFile)> fp(
      OH_ResourceManager_OpenRawFile(mgr, filename.c_str()),
      OH_ResourceManager_CloseRawFile);

  if (!fp) {
    std::ostringstream os;
    os << "Read file '" << filename << "' failed.";
    SHERPA_ONNX_LOGE("%s", os.str().c_str());
    return {};
  }

  auto len = static_cast<int32_t>(OH_ResourceManager_GetRawFileSize(fp.get()));

  std::vector<char> buffer(len);

  int32_t n = OH_ResourceManager_ReadRawFile(fp.get(), buffer.data(), len);

  if (n != len) {
    std::ostringstream os;
    os << "Read file '" << filename << "' failed. Number of bytes read: " << n
       << ". Expected bytes to read: " << len;
    SHERPA_ONNX_LOGE("%s", os.str().c_str());
    return {};
  }

  return buffer;
}

bool TryReadFile(NativeResourceManager *mgr, const std::string &filename,
                 std::vector<char> *buf) {
  if (!buf) {
    return false;
  }

  buf->clear();

  if (!mgr) {
    SHERPA_ONNX_LOGE("NativeResourceManager is null when reading '%s'",
                     filename.c_str());
    return false;
  }

  std::unique_ptr<RawFile, decltype(&OH_ResourceManager_CloseRawFile)> fp(
      OH_ResourceManager_OpenRawFile(mgr, filename.c_str()),
      OH_ResourceManager_CloseRawFile);

  if (!fp) {
    std::ostringstream os;
    os << "Read file '" << filename << "' failed.";
    SHERPA_ONNX_LOGE("%s", os.str().c_str());
    return false;
  }

  auto raw_len =
      static_cast<int64_t>(OH_ResourceManager_GetRawFileSize(fp.get()));
  if (raw_len < 0 || raw_len > std::numeric_limits<int32_t>::max()) {
    std::ostringstream os;
    os << "Read file '" << filename << "' failed. Invalid size: " << raw_len;
    SHERPA_ONNX_LOGE("%s", os.str().c_str());
    return false;
  }

  if (raw_len == 0) {
    return true;
  }

  auto len = static_cast<int32_t>(raw_len);
  std::vector<char> buffer(static_cast<size_t>(len));

  int32_t n = OH_ResourceManager_ReadRawFile(fp.get(), buffer.data(),
                                             static_cast<size_t>(len));

  if (n != len) {
    std::ostringstream os;
    os << "Read file '" << filename << "' failed. Number of bytes read: " << n
       << ". Expected bytes to read: " << len;
    SHERPA_ONNX_LOGE("%s", os.str().c_str());
    return false;
  }

  *buf = std::move(buffer);
  return true;
}
#endif

std::string ResolveAbsolutePath(const std::string &path) {
  if (path.empty()) {
    return path;
  }

  try {
#ifdef _WIN32
    std::wstring wide_path = ToWideString(path);
    DWORD required_size =
        GetFullPathNameW(wide_path.c_str(), 0, nullptr, nullptr);
    if (required_size == 0) {
      return path;
    }

    std::vector<wchar_t> buffer(required_size);
    DWORD actual_size = GetFullPathNameW(wide_path.c_str(), required_size,
                                         buffer.data(), nullptr);

    if (actual_size == 0 || actual_size >= required_size) {
      return path;
    }

    std::wstring resolved_wide(buffer.data(), actual_size);
    return ToString(resolved_wide);
#else
    char resolved_path[PATH_MAX];
    if (realpath(path.c_str(), resolved_path) == nullptr) {
      return path;
    }
    return std::string(resolved_path);
#endif
  } catch (const std::exception &) {
    return path;
  }
}

}  // namespace sherpa_onnx
