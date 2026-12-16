# Cohere Transcribe 2 Nano ONNX export

This directory exports [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
to an encoder and a decoder ONNX model for sherpa-onnx. In this document,
**v1** means [Cohere Transcribe (03-2026)](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026),
and **v2 Nano** means `cohere-transcribe-2.0-nano`. The larger Cohere Transcribe 2
checkpoint is a different model; the dimensions below are specific to Nano.

For the sherpa-onnx usage guide, model downloads, language examples, VAD
examples, and comparisons with Cohere Transcribe v1, see the published
[Cohere Transcribe documentation](https://k2-fsa.github.io/sherpa/onnx/cohere_transcribe/index.html).

## Model capabilities

The original checkpoint is an Apache-2.0-licensed, 450-million-parameter speech
recognition model. It supports these 14 languages:

| Code | Language | Code | Language |
|---|---|---|---|
| `ar` | Arabic | `de` | German |
| `el` | Greek | `en` | English |
| `es` | Spanish | `fr` | French |
| `it` | Italian | `ja` | Japanese |
| `ko` | Korean | `nl` | Dutch |
| `pl` | Polish | `pt` | Portuguese |
| `vi` | Vietnamese | `zh` | Mandarin Chinese |

It can transcribe with an explicit language or detect the language automatically.
It provides two transcript styles:

- **Verbatim:** preserves fillers and repetitions, such as “uh” and “go go down”.
- **Clean:** removes those disfluencies, producing text suitable for dictation.

The original checkpoint also supports word timestamps and forced alignment of
an existing transcript to audio. Its CTC timestamp head works at 80-ms resolution;
a separate boundary head refines timings to 10-ms resolution. Resolution describes
the timing grid, rather than a guarantee of alignment accuracy.

The official Transformers processor handles long recordings by splitting audio
longer than 35 seconds at quiet points and reassembling the transcripts. This
preprocessing is outside the neural network graphs. This is an offline ASR model;
the decoder's token cache does not make the acoustic encoder a streaming encoder.

## Features available in this directory

| Feature | Original checkpoint / Transformers | Current ONNX export and test script |
|---|---|---|
| Multilingual transcription | Supported | Supported |
| Explicit language selection | Supported | `--language en`, etc. |
| Automatic language detection | `language=None` | `--language auto` |
| Verbatim / clean transcription | `transcript_mode` | `--transcript-mode verbatim` or `clean` for `--wav` |
| Word timestamps | Separate encoder heads | Heads are not exported |
| Forced alignment | Separate heads and alignment tokenizer | Not implemented |
| Long-audio splitting and reassembly | Processor handles it | Test script does not split audio |
| Decoding | Greedy by default; beam search is available | Greedy decoding |

The current sherpa-onnx C++ recognizer uses the v2 verbatim prompt and supports
`language=auto`. The `--transcript-mode` option documented here belongs to
`test_onnx.py`; it does not add a clean-mode option to the recognizer API.

## Differences from v1

| Property | v1: Cohere Transcribe (03-2026) | v2 Nano |
|---|---|---|
| Parameters | Approximately 2 billion | 450 million |
| Supported languages | Same 14 languages | Same 14 languages |
| Language selection in sherpa-onnx | Explicit language required | Explicit language or `auto` |
| Prompt controls | Punctuation and inverse text normalization (ITN) switches | Verbatim / clean style and language; punctuation token is fixed |
| Decoder prompt length | 9 tokens in the sherpa-onnx integration | 6 tokens, including the leading `▁` |
| Word timestamps and forced alignment | Not provided by the v1 integration | Available in the original v2 checkpoint, but not these ONNX graphs |
| Encoder | 48 layers, width 1280 | 24 layers, width 768 |
| Decoder | 8 layers, width 1024 | 4 layers, width 1024 |
| Decoder self-attention | 8 query and 8 KV heads | Grouped-query attention: 8 query and 4 KV heads |
| Decoder position encoding | Learned position embeddings | Rotary position embeddings (RoPE) |
| Decoder normalization / feed-forward | LayerNorm / ReLU | RMSNorm, QK normalization / SwiGLU |
| Decoder vocabulary | 16384 tokens | 16384 tokens |
| Configured decoder positions | 1024 | 4096; this exporter allocates a 1024-token cache |

According to the v2 Nano model card, Nano improves average recognition accuracy
across the 14 languages over v1 while using roughly a quarter of its parameters.
This is an upstream benchmark result, not a guarantee for every recording or for
the INT8 export. Smaller decoder caches also reduce memory: at equal cache
capacity and dtype, Nano's self-attention K/V caches contain one quarter as many
elements as v1's (4 layers × 4 KV heads versus 8 × 8).

The v1 punctuation and ITN switches should not be copied into a v2 prompt.
In v2, `<|pnc|>` is fixed by the official template, and there is no separate ITN
slot. Clean transcription is a style choice for disfluencies, not a replacement
for an ITN toggle. Extra tokens in the tokenizer, such as diarization or emotion
tokens, do not establish that these are supported v2 prompt controls.

## Decoder prompt

The model consumes a sequence of six token IDs:

```text
▁<|startofcontext|><|startoftranscript|><|pnc|><|{mode}|><|{language}|>
```

| Token | Purpose |
|---|---|
| `▁` | SentencePiece word-start marker used as the decoder start token; ID 13764 |
| `<|startofcontext|>` | Starts the decoder context |
| `<|startoftranscript|>` | Starts the transcription task |
| `<|pnc|>` | Requests punctuated output; fixed in the official v2 template |
| `<|verbatim|>` or `<|clean|>` | Selects the transcript style |
| A language token or `<|unklang|>` | Selects the speech language or automatic detection |

Examples (no spaces are inserted between tokens):

```text
English, verbatim:
▁<|startofcontext|><|startoftranscript|><|pnc|><|verbatim|><|en|>

French, clean:
▁<|startofcontext|><|startoftranscript|><|pnc|><|clean|><|fr|>

Automatic language, verbatim:
▁<|startofcontext|><|startoftranscript|><|pnc|><|verbatim|><|unklang|>

Automatic language, clean:
▁<|startofcontext|><|startoftranscript|><|pnc|><|clean|><|unklang|>
```

The English verbatim prompt has IDs `[13764, 7, 4, 5, 221, 62]`.
`--language auto` substitutes `<|unklang|>` for the final language token;
there is no `<|auto|>` token in the prompt. This corresponds to
`processor.apply_transcription_request(audio, language=None)` in Transformers.
The model transcribes the detected language without emitting a language label
or translating the speech to English. The model card recommends specifying a
known language for clips shorter than 4 seconds.

## ONNX inputs and outputs

The encoder reads normalized 128-bin log-Mel features from 16-kHz audio. The
feature extractor uses waveform-level pre-emphasis, a centered zero-padded STFT,
a symmetric Hann window, a 25-ms window, a 10-ms frame shift, and Mel filters
covering 0 to 8000 Hz. Each Mel bin is normalized across time with its mean and
sample standard deviation (variance denominator `N - 1`). The sherpa-onnx and
standalone ONNX test paths omit waveform dither for deterministic inference.
Its FastConformer subsamples time by 8, produces features of width 768, and
projects them to width 1024. The export also computes the cross-attention keys
and values for all four decoder layers.

Here `B` is batch size, `T` is the input frame count, `E` is the subsampled frame
count (approximately `T / 8`), `L` is the number of tokens in this decoder call,
and `S` is self-cache capacity (currently 1024). The test script uses `B=1`.

| Graph | Direction | Tensor name | Dtype | Shape |
|---|---|---|---|---|
| Encoder | Input | `mel` | float32 | `(B, 128, T)` |
| Encoder | Output | `n_layer_cross_k` | float32 | `(4, B, E, 1024)` |
| Encoder | Output | `n_layer_cross_v` | float32 | `(4, B, E, 1024)` |
| Decoder | Input | `tokens` | int64 | `(B, L)` |
| Decoder | Input | `in_n_layer_self_k_cache` | float32 | `(4, B, 4, S, 128)` |
| Decoder | Input | `in_n_layer_self_v_cache` | float32 | `(4, B, 4, S, 128)` |
| Decoder | Input | `n_layer_cross_k` | float32 | `(4, B, E, 1024)` |
| Decoder | Input | `n_layer_cross_v` | float32 | `(4, B, E, 1024)` |
| Decoder | Input | `offset` | int64 | Scalar `()` |
| Decoder | Output | `logits` | float32 | `(B, L, 16384)` |
| Decoder | Output | `out_n_layer_self_k_cache` | float32 | `(4, B, 4, S, 128)` |
| Decoder | Output | `out_n_layer_self_v_cache` | float32 | `(4, B, 4, S, 128)` |

The first decoder call uses the six-token prompt, zero caches, and `offset=0`.
Subsequent calls pass one generated token, the updated caches, and the number
of tokens already cached as `offset`. The cross-attention tensors are reused
throughout decoding. Generation stops at `<|endoftext|>` (ID 3) or the token
budget. Cache capacity includes the prompt. INT8 exports keep these same public
tensor dtypes; selected matrix operations use dynamically quantized INT8 weights.

## Export and test

Run these commands from this directory. Export requires Python 3.11 or newer and
Transformers 5.27.0 or newer with `cohere_asr_v2` support:

```bash
python3 -m pip install torch 'transformers>=5.27.0' numpy \
  kaldi-native-fbank onnx onnxruntime soundfile

python3 export_onnx.py \
  --model-dir /Users/fangjun/open-source/cohere-transcribe-2.0-nano \
  --output-dir ./onnx \
  --quantize
```

This produces `cohere-encoder.onnx`, `cohere-decoder.onnx`, `tokens.txt`, and,
with `--quantize`, `cohere-encoder.int8.onnx` and `cohere-decoder.int8.onnx`.

Test a 16-kHz WAV file, using explicit or automatic language selection:

```bash
python3 test_onnx.py --onnx-dir ./onnx --wav clip.wav --language en
python3 test_onnx.py --onnx-dir ./onnx --wav clip.wav --language auto
python3 test_onnx.py --onnx-dir ./onnx --wav clip.wav \
  --language auto --transcript-mode clean
```

Stereo WAV input is averaged to mono; the test script rejects sample rates other
than 16 kHz. Testing needs ONNX Runtime, kaldi-native-fbank, NumPy, and SoundFile,
but does not require PyTorch or Transformers. If both INT8 files are present,
the script also decodes with the INT8 pair.

To compare against the checkpoint's supplied transcripts:

```bash
python3 test_onnx.py --onnx-dir ./onnx \
  --model-dir /Users/fangjun/open-source/cohere-transcribe-2.0-nano

python3 test_onnx.py --onnx-dir ./onnx \
  --model-dir /Users/fangjun/open-source/cohere-transcribe-2.0-nano --all
```

Batch mode tests three selected clips by default, or all 28 with `--all`, using
each sample's explicit language and verbatim reference. It reports transcript
matches; mismatches alone do not fail the script, while empty transcripts do.
The `--language` and `--transcript-mode` options apply to single-WAV mode.

## References

- [v2 Nano model card and usage](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
- [v1 model card](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026)
- [Transformers v2 documentation](https://huggingface.co/docs/transformers/main/en/model_doc/cohere_asr_v2)
- [Export implementation](./export_onnx.py)
- [Standalone ONNX test and prompt construction](./test_onnx.py)
