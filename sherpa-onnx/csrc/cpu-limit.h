// sherpa-onnx/csrc/cpu-limit.h
//
// Copyright (c)  2026  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_CPU_LIMIT_H_
#define SHERPA_ONNX_CSRC_CPU_LIMIT_H_

#include <cstdint>
#include <string>

namespace sherpa_onnx {

// Returns the CPU limit found in the cgroup files under cgroup_root
// (cgroup v2 cpu.max, cgroup v1 cpu.cfs_quota_us / cpu.cfs_period_us),
// rounded up to a whole CPU. Returns 0 if there is no limit: the quota is
// "max" or -1, or the files are missing or cannot be parsed.
int32_t ReadCgroupCpuLimit(const std::string &cgroup_root);

// Returns min(affinity_count, cgroup limit under cgroup_root), at least 1.
// affinity_count <= 0 means unknown. Returns 0 if neither gives a limit.
int32_t ComputeCpuLimit(int32_t affinity_count, const std::string &cgroup_root);

// Returns the number of CPUs this process may use: the size of its CPU
// affinity mask and the CPU quota of its cgroup (for example a container
// limited to 1 CPU on a 40-core host), whichever is smaller.
// Linux only. Returns 0 ("no limit known") on other platforms.
// The result is computed once and cached.
int32_t GetCpuLimit();

// Thread count for an ONNX Runtime session given the CPU limit from
// GetCpuLimit(). With no limit (cpu_limit <= 0) it returns num_threads as is.
// Otherwise it returns num_threads capped at cpu_limit, and cpu_limit when
// num_threads <= 0 (which would let ONNX Runtime size its pool from the
// host's cores).
int32_t CapThreadsToCpuLimit(int32_t num_threads, int32_t cpu_limit);

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_CPU_LIMIT_H_
