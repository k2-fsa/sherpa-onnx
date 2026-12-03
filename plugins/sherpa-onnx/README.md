# sherpa-onnx agent plugin

Shared skills for coding agents working in this repository: how to configure
and build with CMake, run GoogleTest/pytest and cpplint, follow the
model-dispatch architecture when adding models, and mirror config/API changes
across language bindings.

The agent-agnostic marketplace entry is `.agents/plugins/marketplace.json`.
Claude Code and Codex consume the same plugin folder via their overlays.

## Install from the marketplace

From a clone of [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx):

```sh
# Agent-agnostic / Codex-style marketplace
# Point your agent at this repo's .agents/plugins/marketplace.json, then
# enable the sherpa-onnx plugin (sherpa-onnx@sherpa-onnx).
```

Claude Code:

```sh
claude plugin marketplace add k2-fsa/sherpa-onnx
claude plugin install sherpa-onnx@sherpa-onnx
```

Codex: add `k2-fsa/sherpa-onnx` as a marketplace and enable `sherpa-onnx@sherpa-onnx`.
