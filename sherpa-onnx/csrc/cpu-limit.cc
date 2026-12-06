// sherpa-onnx/csrc/cpu-limit.cc
//
// Copyright (c)  2026  akirilyuk

#include "sherpa-onnx/csrc/cpu-limit.h"

#if defined(__linux__)
#include <sched.h>
#endif

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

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

// Returns base + path, then every parent of it, down to base itself.
// ".." and empty components of path are ignored.
std::vector<std::string> DirsUpToBase(const std::string &base,
                                      const std::string &path) {
  std::vector<std::string> parts;
  size_t pos = 0;
  while (pos <= path.size()) {
    size_t next = path.find('/', pos);
    if (next == std::string::npos) {
      next = path.size();
    }
    std::string part = path.substr(pos, next - pos);
    if (!part.empty() && part != "." && part != "..") {
      parts.push_back(part);
    }
    pos = next + 1;
  }

  std::vector<std::string> dirs;
  std::string dir = base;
  dirs.push_back(dir);
  for (const auto &p : parts) {
    dir += "/" + p;
    dirs.push_back(dir);
  }
  std::reverse(dirs.begin(), dirs.end());
  return dirs;
}

bool HasController(const std::string &controllers, const std::string &name) {
  size_t pos = 0;
  while (pos <= controllers.size()) {
    size_t next = controllers.find(',', pos);
    if (next == std::string::npos) {
      next = controllers.size();
    }
    if (controllers.compare(pos, next - pos, name) == 0 &&
        next - pos == name.size()) {
      return true;
    }
    pos = next + 1;
  }
  return false;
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

int32_t ReadCgroupCpuLimit(const std::string &cgroup_root,
                           const std::string &proc_cgroup_file) {
  // The mount root: a container that sees its own cgroup as the root.
  int32_t limit = ReadCgroupV2(cgroup_root + "/cpu.max");
  limit = MinLimit(limit, ReadCgroupV1(cgroup_root + "/cpu"));
  limit = MinLimit(limit, ReadCgroupV1(cgroup_root + "/cpu,cpuacct"));

  if (proc_cgroup_file.empty()) {
    return limit;
  }

  // Each line of /proc/self/cgroup is "<id>:<controllers>:<path>".
  // cgroup v2 has id 0 and no controllers.
  std::ifstream is(proc_cgroup_file);
  std::string line;
  while (std::getline(is, line)) {
    size_t p1 = line.find(':');
    size_t p2 = p1 == std::string::npos ? p1 : line.find(':', p1 + 1);
    if (p2 == std::string::npos) {
      continue;
    }
    std::string controllers = line.substr(p1 + 1, p2 - p1 - 1);
    std::string path = line.substr(p2 + 1);

    if (controllers.empty()) {
      for (const auto &dir : DirsUpToBase(cgroup_root, path)) {
        limit = MinLimit(limit, ReadCgroupV2(dir + "/cpu.max"));
      }
    } else if (HasController(controllers, "cpu")) {
      for (const char *name : {"/cpu", "/cpu,cpuacct"}) {
        for (const auto &dir : DirsUpToBase(cgroup_root + name, path)) {
          limit = MinLimit(limit, ReadCgroupV1(dir));
        }
      }
    }
  }
  return limit;
}

int32_t ComputeCpuLimit(int32_t affinity_count, const std::string &cgroup_root,
                        const std::string &proc_cgroup_file) {
  int32_t limit = MinLimit(affinity_count,
                           ReadCgroupCpuLimit(cgroup_root, proc_cgroup_file));
  return limit > 0 ? std::max(limit, 1) : 0;
}

int32_t GetCpuLimit() {
#if defined(__linux__)
  // Not cached: the affinity mask is per thread, and cpusets and cgroup limits
  // can change while the process runs.
  return ComputeCpuLimit(GetAffinityCount(), "/sys/fs/cgroup",
                         "/proc/self/cgroup");
#else
  return 0;
#endif
}

int32_t CapThreadsToCpuLimit(int32_t num_threads, int32_t cpu_limit,
                             int32_t host_cpus) {
  if (cpu_limit <= 0) {
    return num_threads;
  }
  if (num_threads <= 0) {
    // Keep ONNX Runtime's default unless this process is constrained, that is,
    // it may use fewer CPUs than the host has online.
    return (host_cpus > 0 && cpu_limit < host_cpus) ? cpu_limit : num_threads;
  }
  return num_threads > cpu_limit ? cpu_limit : num_threads;
}

}  // namespace sherpa_onnx
