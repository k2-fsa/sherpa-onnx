// sherpa-onnx/csrc/cpu-limit.h
//
// Copyright (c)  2026  akirilyuk
#ifndef SHERPA_ONNX_CSRC_CPU_LIMIT_H_
#define SHERPA_ONNX_CSRC_CPU_LIMIT_H_

#include <cstdint>
#include <string>

namespace sherpa_onnx {

// Returns the CPU limit found in the cgroup files under cgroup_root
// (cgroup v2 cpu.max, cgroup v1 cpu.cfs_quota_us / cpu.cfs_period_us),
// rounded up to a whole CPU. Returns 0 if there is no limit: the quota is
// "max" or -1, or the files are missing or cannot be parsed.
//
// cgroup_root itself is always read, which covers a container that sees its
// own cgroup as the mount root. If proc_cgroup_file (normally
// "/proc/self/cgroup") is not empty, the cgroup the process belongs to is
// resolved from it, and its quota and the quotas of all its ancestors up to
// cgroup_root are read as well. The smallest limit wins.
int32_t ReadCgroupCpuLimit(const std::string &cgroup_root,
                           const std::string &proc_cgroup_file = "");

// Returns min(affinity_count, cgroup limit under cgroup_root), at least 1.
// affinity_count <= 0 means unknown. Returns 0 if neither gives a limit.
int32_t ComputeCpuLimit(int32_t affinity_count, const std::string &cgroup_root,
                        const std::string &proc_cgroup_file = "");

// Returns the number of CPUs this process may use: the size of its CPU
// affinity mask and the CPU quota of its cgroup (for example a container
// limited to 1 CPU on a 40-core host), whichever is smaller.
// Linux only. Returns 0 ("no limit known") on other platforms.
// The result is computed on every call, since the affinity mask of the calling
// thread and the cgroup limits can change at runtime.
int32_t GetCpuLimit();

// Thread count for an ONNX Runtime session given the CPU limit from
// GetCpuLimit() and the number of CPUs online on the host (host_cpus, e.g.,
// std::thread::hardware_concurrency(); 0 means unknown).
// - With no limit (cpu_limit <= 0) it returns num_threads as is.
// - A positive num_threads is capped at cpu_limit.
// - num_threads <= 0 (ONNX Runtime sizes its pool by itself) becomes cpu_limit
//   only when the process is constrained, i.e., cpu_limit < host_cpus.
//   Otherwise (not constrained, or host_cpus is unknown) it is returned
//   unchanged so that ONNX Runtime keeps its default.
int32_t CapThreadsToCpuLimit(int32_t num_threads, int32_t cpu_limit,
                             int32_t host_cpus);

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_CPU_LIMIT_H_
