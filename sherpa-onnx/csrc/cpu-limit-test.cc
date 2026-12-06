// sherpa-onnx/csrc/cpu-limit-test.cc
//
// Copyright (c)  2026  akirilyuk

#include "sherpa-onnx/csrc/cpu-limit.h"

#if defined(__linux__)
#include <sched.h>
#endif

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

TEST(CpuLimit, CgroupV2NestedAndAncestorQuota) {
  FakeCgroupRoot r;
  r.Write("proc-cgroup", "0::/system.slice/asr.service\n");
  r.Write("system.slice/cpu.max", "200000 100000\n");
  r.Write("system.slice/asr.service/cpu.max", "max 100000\n");
  // Ancestor quota constrains an unlimited child.
  EXPECT_EQ(ReadCgroupCpuLimit(r.root(), r.root() + "/proc-cgroup"), 2);
  // Without the proc file only the mount root is read.
  EXPECT_EQ(ReadCgroupCpuLimit(r.root()), 0);

  // The child's own, smaller quota wins.
  r.Write("system.slice/asr.service/cpu.max", "100000 100000\n");
  EXPECT_EQ(ReadCgroupCpuLimit(r.root(), r.root() + "/proc-cgroup"), 1);
  EXPECT_EQ(ComputeCpuLimit(40, r.root(), r.root() + "/proc-cgroup"), 1);
}

TEST(CpuLimit, CgroupV2MountRootIsProcessCgroup) {
  FakeCgroupRoot r;
  r.Write("proc-cgroup", "0::/\n");
  r.Write("cpu.max", "100000 100000\n");
  EXPECT_EQ(ReadCgroupCpuLimit(r.root(), r.root() + "/proc-cgroup"), 1);
}

TEST(CpuLimit, CgroupV1Nested) {
  FakeCgroupRoot r;
  r.Write("proc-cgroup",
          "4:cpu,cpuacct:/a/b\n3:memory:/a/b\n");
  r.Write("cpu/a/cpu.cfs_quota_us", "300000\n");
  r.Write("cpu/a/cpu.cfs_period_us", "100000\n");
  r.Write("cpu/a/b/cpu.cfs_quota_us", "-1\n");
  r.Write("cpu/a/b/cpu.cfs_period_us", "100000\n");
  EXPECT_EQ(ReadCgroupCpuLimit(r.root(), r.root() + "/proc-cgroup"), 3);
}

TEST(CpuLimit, MalformedProcCgroupIsIgnored) {
  FakeCgroupRoot r;
  r.Write("proc-cgroup", "garbage\n::\n0::/../../x\n");
  EXPECT_EQ(ReadCgroupCpuLimit(r.root(), r.root() + "/proc-cgroup"), 0);
  EXPECT_EQ(ReadCgroupCpuLimit(r.root(), r.root() + "/missing"), 0);
}

// The limit is computed on every call, so it follows changes.
TEST(CpuLimit, LimitFollowsChangedCgroupFiles) {
  FakeCgroupRoot r;
  r.Write("cpu.max", "100000 100000\n");
  EXPECT_EQ(ComputeCpuLimit(40, r.root()), 1);
  r.Write("cpu.max", "200000 100000\n");
  EXPECT_EQ(ComputeCpuLimit(40, r.root()), 2);
}

// sched_getaffinity(0) is per thread, so GetCpuLimit() must follow it.
TEST(CpuLimit, GetCpuLimitFollowsThreadAffinity) {
  cpu_set_t old_set;
  CPU_ZERO(&old_set);
  ASSERT_EQ(sched_getaffinity(0, sizeof(old_set), &old_set), 0);
  int32_t original = GetCpuLimit();

  cpu_set_t one;
  CPU_ZERO(&one);
  for (int i = 0; i < CPU_SETSIZE; ++i) {
    if (CPU_ISSET(i, &old_set)) {
      CPU_SET(i, &one);
      break;
    }
  }
  if (sched_setaffinity(0, sizeof(one), &one) != 0) {
    GTEST_SKIP() << "sched_setaffinity is not permitted";
  }
  EXPECT_EQ(GetCpuLimit(), 1);

  ASSERT_EQ(sched_setaffinity(0, sizeof(old_set), &old_set), 0);
  EXPECT_EQ(GetCpuLimit(), original);
}

#endif  // defined(__linux__)

TEST(CpuLimit, CapThreadsToCpuLimit) {
  EXPECT_EQ(CapThreadsToCpuLimit(4, 0, 16), 4);    // no limit
  EXPECT_EQ(CapThreadsToCpuLimit(0, 0, 16), 0);    // no limit, ORT default
  EXPECT_EQ(CapThreadsToCpuLimit(8, 2, 16), 2);    // capped
  EXPECT_EQ(CapThreadsToCpuLimit(2, 4, 16), 2);    // below the limit
  EXPECT_EQ(CapThreadsToCpuLimit(0, 1, 40), 1);    // constrained -> limit
  EXPECT_EQ(CapThreadsToCpuLimit(-1, 4, 16), 4);   // constrained -> limit
  EXPECT_EQ(CapThreadsToCpuLimit(0, 16, 16), 0);   // not constrained
  EXPECT_EQ(CapThreadsToCpuLimit(-1, 16, 16), -1);  // not constrained
  EXPECT_EQ(CapThreadsToCpuLimit(0, 4, 0), 0);     // unknown host
  EXPECT_EQ(CapThreadsToCpuLimit(-1, 4, 0), -1);   // unknown host
  EXPECT_EQ(CapThreadsToCpuLimit(8, 4, 0), 4);     // positive still capped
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
