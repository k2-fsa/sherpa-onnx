// sherpa-onnx/csrc/kaldi-model-config-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation
#include "sherpa-onnx/csrc/kaldi-model-config.h"

#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <cstdio>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/file-utils.h"

namespace sherpa_onnx {
namespace {

// std::filesystem needs macOS >= 10.15; the build targets older ones.
void MakeDir(const std::string &dir) {
#ifdef _WIN32
  _mkdir(dir.c_str());
#else
  mkdir(dir.c_str(), 0755);
#endif
}

void RemoveDir(const std::string &dir) {
#ifdef _WIN32
  _rmdir(dir.c_str());
#else
  rmdir(dir.c_str());
#endif
}

const char *kSubDirs[] = {"am", "ivector", "graph"};

const char *kAllFiles[] = {
    "am/final.onnx",     "am/final.int8.onnx", "am/transition_model.mdl",
    "ivector/final.ie",  "ivector/final.dubm", "ivector/final.mat",
    "ivector/global_cmvn.stats", "graph/HCLG.fst", "graph/HCLr.fst",
    "graph/Gr.fst",      "graph/disambig_tid.int",
};

// A fake model dir with empty files: Validate() only checks presence.
class KaldiModelConfigTest : public ::testing::Test {
 protected:
  void SetUp() override {
    dir_ = ::testing::TempDir() + "kaldi-model-config-test-" +
           ::testing::UnitTest::GetInstance()->current_test_info()->name();
    Cleanup();
    MakeDir(dir_);
    for (const char *d : kSubDirs) {
      MakeDir(dir_ + "/" + d);
    }
  }

  void TearDown() override { Cleanup(); }

  void Cleanup() const {
    for (const char *f : kAllFiles) {
      Remove(f);
    }
    for (const char *d : kSubDirs) {
      RemoveDir(dir_ + "/" + d);
    }
    RemoveDir(dir_);
  }

  void Touch(const std::vector<std::string> &files) const {
    for (const auto &f : files) {
      auto os = OpenOutputFile(dir_ + "/" + f);
    }
  }

  void Remove(const std::string &f) const {
    std::remove((dir_ + "/" + f).c_str());
  }

  // every required file of an HCLG model dir
  void TouchHclgModel() const {
    Touch({"am/final.onnx", "am/transition_model.mdl", "ivector/final.ie",
           "ivector/final.dubm", "ivector/final.mat",
           "ivector/global_cmvn.stats", "graph/HCLG.fst"});
  }

  std::string dir_;
};

TEST_F(KaldiModelConfigTest, EmptyOrMissingDir) {
  KaldiModelConfig config;
  EXPECT_FALSE(config.Validate());

  config.model_dir = dir_ + "/does-not-exist";
  EXPECT_FALSE(config.Validate());
}

TEST_F(KaldiModelConfigTest, HclgModel) {
  KaldiModelConfig config(dir_);
  EXPECT_FALSE(config.Validate());

  TouchHclgModel();
  EXPECT_TRUE(config.Validate());

  Remove("ivector/final.dubm");
  EXPECT_FALSE(config.Validate());
}

TEST_F(KaldiModelConfigTest, Int8OnlyModel) {
  TouchHclgModel();
  Remove("am/final.onnx");
  KaldiModelConfig config(dir_);
  EXPECT_FALSE(config.Validate());

  Touch({"am/final.int8.onnx"});
  EXPECT_TRUE(config.Validate());
}

TEST_F(KaldiModelConfigTest, LgraphModel) {
  TouchHclgModel();
  Remove("graph/HCLG.fst");
  KaldiModelConfig config(dir_);

  Touch({"graph/HCLr.fst", "graph/Gr.fst"});
  EXPECT_FALSE(config.Validate());  // disambig_tid.int is missing

  Touch({"graph/disambig_tid.int"});
  EXPECT_TRUE(config.Validate());
}

TEST_F(KaldiModelConfigTest, ValidateRejectsResourceManager) {
  TouchHclgModel();
  KaldiModelConfig config(dir_);

  struct FakeResourceManager {};
  FakeResourceManager mgr;
  EXPECT_FALSE(config.Validate(&mgr));
}

TEST(KaldiModelConfig, ToString) {
  KaldiModelConfig config("/path/to/model");
  auto s = config.ToString();
  EXPECT_NE(s.find("/path/to/model"), std::string::npos) << s;
}

}  // namespace
}  // namespace sherpa_onnx
