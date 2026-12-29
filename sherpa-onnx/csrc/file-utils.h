// sherpa-onnx/csrc/file-utils.h
//
// Copyright (c)  2022-2023  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_FILE_UTILS_H_
#define SHERPA_ONNX_CSRC_FILE_UTILS_H_

#include <fstream>
#include <string>
#include <vector>

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#include "android/asset_manager_jni.h"
#endif

#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

namespace sherpa_onnx {

/** Check whether a given path is a file or not
 *
 * @param filename Path to check.
 * @return Return true if the given path is a file; return false otherwise.
 */
bool FileExists(const std::string &filename);

#if __ANDROID_API__ >= 9
// filename is relative to the asset root.
bool FileExists(AAssetManager *mgr, const std::string &filename);
#endif

#if __OHOS__
// filename is relative to the raw file root.
bool FileExists(NativeResourceManager *mgr, const std::string &filename);
#endif

/** Abort if the file does not exist.
 *
 * @param filename The file to check.
 */
void AssertFileExists(const std::string &filename);

std::vector<char> ReadFile(const std::string &filename);

#if __ANDROID_API__ >= 9
std::vector<char> ReadFile(AAssetManager *mgr, const std::string &filename);
bool TryReadFile(AAssetManager *mgr, const std::string &filename,
                 std::vector<char> *buf);
#endif

#if __OHOS__
std::vector<char> ReadFile(NativeResourceManager *mgr,
                           const std::string &filename);
bool TryReadFile(NativeResourceManager *mgr, const std::string &filename,
                 std::vector<char> *buf);
#endif

std::string ResolveAbsolutePath(const std::string &path);

std::ifstream OpenInputFile(const std::string &filename,
                            std::ios_base::openmode mode = std::ios_base::in);

std::ofstream OpenOutputFile(const std::string &filename,
                             std::ios_base::openmode mode = std::ios_base::out);

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_FILE_UTILS_H_
