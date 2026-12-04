// sherpa-onnx/csrc/cpu-limit.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/cpu-limit.h"

#if defined(__linux__)
#include <sched.h>
#endif

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <string>

namespace sherpa_onnx {

namespace {

// Ceil(quota / period). Returns 0 if quota or period is not positive.
int32_t QuotaToCpus(int64_t quota, int64_t period) {
  if (quota <= 0 || period <= 0) {
    return 0;
  }
  int64_t cpus = (quota + period - 1) / period;
  return static_cast<int32_t>(std::max<int64_t>(cpus, 1));
}

// cgroup v2: "<quota> <period>" or "max <period>"
int32_t ReadCgroupV2(const std::string &filename) {
  std::ifstream is(filename);
  if (!is) {
    return 0;
  }

  std::string quota;
  int64_t period = 0;
  if (!(is >> quota >> period)) {
    return 0;
  }

  if (quota == "max") {
    return 0;
  }

  try {
    return QuotaToCpus(std::stoll(quota), period);
  } catch (...) {
    return 0;
  }
}

bool ReadInt64(const std::string &filename, int64_t *value) {
  std::ifstream is(filename);
  if (!is) {
    return false;
  }
  return static_cast<bool>(is >> *value);
}

// cgroup v1: cpu.cfs_quota_us (-1 means no limit) and cpu.cfs_period_us
int32_t ReadCgroupV1(const std::string &dir) {
  int64_t quota = 0;
  int64_t period = 0;
  if (!ReadInt64(dir + "/cpu.cfs_quota_us", &quota) ||
      !ReadInt64(dir + "/cpu.cfs_period_us", &period)) {
    return 0;
  }
  return QuotaToCpus(quota, period);
}

int32_t MinLimit(int32_t a, int32_t b) {
  if (a <= 0) return b;
  if (b <= 0) return a;
  return std::min(a, b);
}

int32_t GetAffinityCount() {
#if defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) == 0) {
    return CPU_COUNT(&set);
  }
#endif
  return 0;
}

}  // namespace

int32_t ReadCgroupCpuLimit(const std::string &cgroup_root) {
  int32_t limit = ReadCgroupV2(cgroup_root + "/cpu.max");
  limit = MinLimit(limit, ReadCgroupV1(cgroup_root + "/cpu"));
  limit = MinLimit(limit, ReadCgroupV1(cgroup_root + "/cpu,cpuacct"));
  return limit;
}

int32_t ComputeCpuLimit(int32_t affinity_count,
                        const std::string &cgroup_root) {
  int32_t limit = MinLimit(affinity_count, ReadCgroupCpuLimit(cgroup_root));
  return limit > 0 ? std::max(limit, 1) : 0;
}

int32_t GetCpuLimit() {
#if defined(__linux__)
  static const int32_t limit =
      ComputeCpuLimit(GetAffinityCount(), "/sys/fs/cgroup");
  return limit;
#else
  return 0;
#endif
}

int32_t CapThreadsToCpuLimit(int32_t num_threads, int32_t cpu_limit) {
  if (cpu_limit <= 0) {
    return num_threads;
  }
  if (num_threads <= 0 || num_threads > cpu_limit) {
    return cpu_limit;
  }
  return num_threads;
}

}  // namespace sherpa_onnx
