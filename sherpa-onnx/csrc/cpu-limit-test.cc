// sherpa-onnx/csrc/cpu-limit-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/cpu-limit.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#include "gtest/gtest.h"

namespace sherpa_onnx {

#if defined(__linux__)
namespace {

class FakeCgroupRoot {
 public:
  FakeCgroupRoot() {
    char tmpl[] = "/tmp/sherpa-onnx-cpu-limit-XXXXXX";
    char *dir = mkdtemp(tmpl);
    EXPECT_NE(dir, nullptr);
    root_ = dir ? dir : "/nonexistent";
  }

  ~FakeCgroupRoot() {
    std::string cmd = "rm -rf '" + root_ + "'";
    int ret = std::system(cmd.c_str());
    (void)ret;
  }

  void Write(const std::string &relative, const std::string &content) {
    auto pos = relative.rfind('/');
    if (pos != std::string::npos) {
      std::string cmd = "mkdir -p '" + root_ + "/" + relative.substr(0, pos) +
                        "'";
      int ret = std::system(cmd.c_str());
      (void)ret;
    }
    std::ofstream os(root_ + "/" + relative);
    os << content;
  }

  const std::string &root() const { return root_; }

 private:
  std::string root_;
};

}  // namespace

TEST(CpuLimit, CgroupV2OneCpu) {
  FakeCgroupRoot r;
  r.Write("cpu.max", "100000 100000\n");
  EXPECT_EQ(ReadCgroupCpuLimit(r.root()), 1);
  EXPECT_EQ(ComputeCpuLimit(40, r.root()), 1);
}

TEST(CpuLimit, CgroupV2FractionRoundsUp) {
  FakeCgroupRoot r;
  r.Write("cpu.max", "150000 100000\n");
  EXPECT_EQ(ReadCgroupCpuLimit(r.root()), 2);

  FakeCgroupRoot half;
  half.Write("cpu.max", "50000 100000\n");
  EXPECT_EQ(ReadCgroupCpuLimit(half.root()), 1);
}

TEST(CpuLimit, CgroupV2MaxIsNoLimit) {
  FakeCgroupRoot r;
  r.Write("cpu.max", "max 100000\n");
  EXPECT_EQ(ReadCgroupCpuLimit(r.root()), 0);
  EXPECT_EQ(ComputeCpuLimit(40, r.root()), 40);
  EXPECT_EQ(ComputeCpuLimit(0, r.root()), 0);
}

TEST(CpuLimit, MissingFilesIsNoLimit) {
  EXPECT_EQ(ReadCgroupCpuLimit("/nonexistent-sherpa-onnx-cgroup"), 0);
  EXPECT_EQ(ComputeCpuLimit(0, "/nonexistent-sherpa-onnx-cgroup"), 0);
  EXPECT_EQ(ComputeCpuLimit(8, "/nonexistent-sherpa-onnx-cgroup"), 8);
}

TEST(CpuLimit, CgroupV1) {
  FakeCgroupRoot r;
  r.Write("cpu/cpu.cfs_quota_us", "200000\n");
  r.Write("cpu/cpu.cfs_period_us", "100000\n");
  EXPECT_EQ(ReadCgroupCpuLimit(r.root()), 2);

  FakeCgroupRoot unlimited;
  unlimited.Write("cpu,cpuacct/cpu.cfs_quota_us", "-1\n");
  unlimited.Write("cpu,cpuacct/cpu.cfs_period_us", "100000\n");
  EXPECT_EQ(ReadCgroupCpuLimit(unlimited.root()), 0);
}

TEST(CpuLimit, AffinitySmallerThanQuotaWins) {
  FakeCgroupRoot r;
  r.Write("cpu.max", "400000 100000\n");
  EXPECT_EQ(ComputeCpuLimit(2, r.root()), 2);
  EXPECT_EQ(ComputeCpuLimit(8, r.root()), 4);
}

#endif  // defined(__linux__)

TEST(CpuLimit, CapThreadsToCpuLimit) {
  EXPECT_EQ(CapThreadsToCpuLimit(4, 0), 4);   // no limit
  EXPECT_EQ(CapThreadsToCpuLimit(0, 0), 0);   // no limit, ORT default
  EXPECT_EQ(CapThreadsToCpuLimit(4, 2), 2);   // capped
  EXPECT_EQ(CapThreadsToCpuLimit(1, 2), 1);   // below the limit
  EXPECT_EQ(CapThreadsToCpuLimit(0, 2), 2);   // ORT default -> limit
  EXPECT_EQ(CapThreadsToCpuLimit(-1, 1), 1);  // ORT default -> limit
}

TEST(CpuLimit, GetCpuLimitIsAtLeastOneOrNoLimit) {
  int32_t limit = GetCpuLimit();
#if defined(__linux__)
  EXPECT_GE(limit, 1);
#else
  EXPECT_EQ(limit, 0);
#endif
}

}  // namespace sherpa_onnx
