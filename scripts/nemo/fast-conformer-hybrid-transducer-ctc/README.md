# Introduction

This folder contains scripts for exporting models from

  - https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/stt_en_fastconformer_hybrid_large_streaming_80ms
  - https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/stt_en_fastconformer_hybrid_large_streaming_480ms
  - https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/stt_en_fastconformer_hybrid_large_streaming_1040ms

  - # https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/stt_en_fastconformer_ctc_large
  - # https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/stt_enes_conformer_transducer_large_codesw
  - # https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/stt_en_fastconformer_transducer_large
  - # https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/stt_enzh_fastconformer_transducer_large_codesw


  - # https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/stt_fa_fastconformer_hybrid_large
  - # https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/stt_it_fastconformer_hybrid_large_pc
  - # https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/stt_pl_fastconformer_hybrid_large_pc
  - # https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/stt_ua_fastconformer_hybrid_large_pc

  - https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/stt_en_fastconformer_hybrid_large_pc
  - https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/stt_es_fastconformer_hybrid_large_pc
  - https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/stt_multilingual_fastconformer_hybrid_large_pc_blend_eu
  - https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/stt_multilingual_fastconformer_hybrid_large_pc

  - https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/parakeet-tdt_ctc-110m
  - https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja
  - https://huggingface.co/nvidia/stt_pt_fastconformer_hybrid_large_pc
  - https://huggingface.co/nvidia/stt_de_fastconformer_hybrid_large_pc

to `sherpa-onnx`.

# LiteRT (.tflite) export of the CTC branch

`export-tflite-ctc-non-streaming.py` exports the CTC branch of a
non-streaming model above to fixed-length portable `.tflite` graphs for
LiteRT, the same way as `scripts/w2v-bert/export_tflite.py`:

```bash
pip install ai-edge-litert==2.3.0 litert-torch==0.10.0 "torch==2.10.*" nemo_toolkit[asr] \
  onnxruntime kaldi-native-fbank soundfile

./export-tflite-ctc-non-streaming.py --model parakeet-tdt_ctc-110m --lengths 5,10

./test-tflite-ctc-non-streaming.py \
  --model ./model.tflite \
  --tokens ./tokens.txt \
  --onnx ./sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000/model.onnx \
  --check-padding \
  ./0.wav ./1.wav
```

Each length in `--lengths` (seconds) becomes a fixed-shape signature taking
`input_features` `(1, T, 80)` float32, `T = 100 * seconds`, and
`input_lengths` `(1,)` int32, and returning `log_probs` `(1, F, vocab_size + 1)`
float32 and `log_probs_lengths` `(1,)` int32. The features are the ones
`test-onnx-ctc-non-streaming.py` computes, but one row per 10 ms frame
(the ONNX model takes `(N, 80, T)`). Pad with zero rows; the graph masks the
padding.

`--onnx` decodes each wave with the ONNX model too and fails if the text or
the log-probs differ; `--check-padding` runs each wave with every signature
long enough for it and compares.
