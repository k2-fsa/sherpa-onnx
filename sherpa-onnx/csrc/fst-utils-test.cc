// sherpa-onnx/csrc/fst-utils-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/fst-utils.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>

#include "fst/fstlib.h"
#include "gtest/gtest.h"

namespace sherpa_onnx {

namespace {

class ReadCtcGraphTest : public ::testing::Test {
 protected:
  void SetUp() override {
    filename_ = ::testing::TempDir() + "fst-utils-test.fst";
  }

  void TearDown() override { std::remove(filename_.c_str()); }

  std::string filename_;
};

}  // namespace

TEST_F(ReadCtcGraphTest, NotAGraph) {
  std::ofstream(filename_) << "not a graph";
  EXPECT_EQ(ReadCtcGraph(filename_), nullptr);
}

// OpenFst throws when it reserves memory for that many states
TEST_F(ReadCtcGraphTest, CorruptedStateCount) {
  fst::FstHeader hdr;
  hdr.SetFstType("vector");
  hdr.SetArcType(fst::StdArc::Type());
  hdr.SetVersion(2);
  hdr.SetNumStates(std::numeric_limits<int64_t>::max());

  std::ofstream os(filename_, std::ios::binary);
  ASSERT_TRUE(hdr.Write(os, filename_));
  os.close();

  EXPECT_EQ(ReadCtcGraph(filename_), nullptr);
}

TEST_F(ReadCtcGraphTest, NoStates) {
  ASSERT_TRUE(fst::StdVectorFst().Write(filename_));
  EXPECT_EQ(ReadCtcGraph(filename_), nullptr);
}

}  // namespace sherpa_onnx
