# Core ML provider options

On Apple platforms, sherpa-onnx can use ONNX Runtime's Core ML Execution
Provider with `provider="coreml"`. Core ML options use sherpa-onnx's existing
`provider:config-file` syntax, e.g., `provider="coreml:./coreml.config"`.

## Example

```ini
# coreml.config
ModelFormat=MLProgram
MLComputeUnits=CPUAndNeuralEngine
```

```bash
./build/bin/sherpa-onnx \
  --provider=coreml:./coreml.config \
  --tokens=/path/to/tokens.txt \
  --encoder=/path/to/encoder.onnx \
  --decoder=/path/to/decoder.onnx \
  --joiner=/path/to/joiner.onnx \
  /path/to/audio.wav
```

Every API that accepts a provider string accepts the same value, e.g., Python
`provider="coreml:./coreml.config"`.

Keys used by sherpa-onnx itself (`DEBUG`, `GraphOptimizationLevel`,
`LogSeverityLevel`, `ProfilingFilePrefix`, `EnableMemPattern`,
`EnableCpuMemArena` and `SessionConfig.*`) are applied to the session and not
passed to Core ML. All other keys are passed to Core ML unchanged, e.g.,
`ModelFormat`, `MLComputeUnits`, `RequireStaticInputShapes`,
`EnableOnSubgraphs`, `SpecializationStrategy`, `ProfileComputePlan`,
`AllowLowPrecisionAccumulationOnGPU` and `ModelCacheDirectory`. See the
[ONNX Runtime Core ML documentation][ort-coreml] for their values.

## Requirements and fallback

- Core ML is available on macOS and iOS builds that link a Core ML-enabled
  ONNX Runtime >= 1.15. macOS builds with `BUILD_SHARED_LIBS=OFF` use a static
  ONNX Runtime without Core ML; use `-DBUILD_SHARED_LIBS=ON`.
- Provider options require ONNX Runtime >= 1.21. Older versions do not accept
  `CoreML` in `SessionOptionsAppendExecutionProvider`.
- `provider="coreml"`, or a config file containing only sherpa-onnx keys, uses
  the legacy Core ML registration with default flags, as before.
- With ONNX Runtime < 1.21, provider options are logged as ignored and Core ML
  is used with default flags.
- If Core ML is unavailable, or ONNX Runtime rejects an option (unknown key or
  invalid value), sherpa-onnx logs the error and falls back to the CPU
  provider.
- Errors that ONNX Runtime or Core ML only report when the model is loaded are
  not caught by this fallback and are raised by model creation.

## Limitations

- ONNX Runtime assigns only supported nodes to Core ML; the rest run on the CPU
  provider. Each switch between partitions adds overhead.
- `MLComputeUnits` limits the devices Core ML may use. It does not force any
  operation onto the Neural Engine or GPU. Core ML may keep operations on the
  CPU, e.g., for FP32 models, dynamic shapes or unsupported operations.
  Enabling Core ML or the Neural Engine does not guarantee faster end-to-end
  inference; measure against `provider=cpu` for your model.
- Set `ProfileComputePlan=1` (`ModelFormat=MLProgram`, macOS 14.4+ / iOS 17.4+)
  to log the device Core ML assigns to each operation. Set `LogSeverityLevel=1`
  to log how ONNX Runtime partitions the graph between Core ML and the CPU.

## Model cache

`ModelCacheDirectory=/path/to/cache` stores the converted Core ML models so
later sessions skip the conversion. ONNX Runtime does not detect when a model
changes, so a stale cache can silently produce outputs of the old model:

- Models loaded from a file are keyed by their path. Replacing a model file at
  the same path reuses the old cache entry.
- Models loaded from memory, e.g., through the Android/HarmonyOS asset
  managers, are keyed by their input and output names. Different models with
  the same names share a cache entry.

Clear the cache directory whenever a model, ONNX Runtime, or Core ML options
change, and use a separate cache directory per model set. Alternatively, set a
unique `COREML_CACHE_KEY` in the model's `metadata_props`.

[ort-coreml]: https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html
