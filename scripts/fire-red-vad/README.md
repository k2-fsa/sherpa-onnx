# FireRedVAD streaming ONNX models

The FireRedVAD Stream-VAD checkpoint is exported as a fixed-shape model. The
optional int8 export uses dynamic per-channel QInt8 weight quantization; model
inputs and outputs remain float32.

## Model inputs and outputs

The model has this interface:

| Name | Type | Shape | Description |
| --- | --- | --- | --- |
| `feat` | float32 | `[1, 1, 80]` | One 10 ms frame of CMVN-normalized 80-bin fbank features. |
| `caches_in` | float32 | `[8, 1, 128, 19]` | Eight FSMN lookback caches for the current stream. Initialize to zeros. |
| `probs` | float32 | `[1, 1, 1]` | Speech probability for the input frame. |
| `caches_out` | float32 | `[8, 1, 128, 19]` | Updated caches; pass these to the next call for the same stream. |

The graph runs the DFSMN network only. The caller computes 16 kHz, 25 ms
window / 10 ms shift, 80-bin Kaldi fbank features, applies the embedded CMVN
vectors, and carries the cache across calls. The ONNX custom metadata includes
`model_type=fire-red-vad`, `url=https://github.com/FireRedTeam/FireRedVAD`,
`maintainer=https://github.com/k2-fsa/sherpa-onnx`, `normalize_samples=0`,
frontend and cache dimensions, and `neg_mean` and `inv_stddev` vectors.
`normalize_samples=0` means input PCM
samples are passed to fbank without scaling to `[-1, 1]`. CMVN is applied as
`(feature + neg_mean) * inv_stddev`.

The original FireRedVAD frontend reads WAV samples as signed 16-bit PCM and
passes their values (approximately `[-32768, 32767]`) directly to
`kaldi_native_fbank`. Do not normalize them to `[-1, 1]` before this fbank:
doing so changes the log-energy features and produces incorrect VAD
probabilities. In sherpa-onnx, ASR waveform input uses normalized `[-1, 1]`
samples, so convert extracted VAD segments to that range before passing them
to an ASR stream.

## Speech segmentation

`test_vad_asr_1.py` and `test_vad_asr_2.py` run the same streaming ONNX model
and decode each closed segment immediately with the repository's SenseVoice
model. The first script uses FireRedVAD's native streaming postprocessor: a
five-frame moving average, 0.5 threshold, minimum speech and silence durations,
and start padding. The second uses Silero-style thresholding, requiring 250 ms
of speech and closing a segment after 250 ms of silence.

For subtitle generation and offline ASR, the Silero-style method is the
recommended starting point: on the sample recording it joined brief pauses
into more complete utterances and avoided FireRedVAD's short initial detection.
FireRedVAD's native postprocessor remains a good choice when matching the
upstream FireRedVAD behavior and its lower-latency segment boundaries is more
important. A future C++ integration should preserve both policies as explicit
options if both use cases matter, while using the same frame-based state
transitions and timing rules as these tested scripts.

## Export and test

Run `./run.sh` to install the Python dependencies, download the FireRedVAD
Stream-VAD checkpoint and a test WAV into a temporary directory, export both
models, and run the ONNX test. The test feeds audio to the online fbank in
0.1-second chunks, carries the cache between calls, and prints speech segments.
The exported ONNX files remain in this directory; downloaded checkpoint and
audio files are removed when the script exits.

`export_onnx.py` can also be run directly after installing the dependencies:

```bash
python3 export_onnx.py --model-dir /path/to/Stream-VAD \
  --output ./fire_red_vad.onnx
```

## Files in this directory

- `export_onnx.py`: exports the model and embeds CMVN and model metadata.
- `test_onnx.py`: tests streaming feature extraction, ONNX inference, and native
  FireRedVAD speech segmentation without importing the FireRedVAD package.
- `test_vad_asr_1.py`: applies FireRedVAD's native smoothing, then decodes each
  closed segment with the repository SenseVoice model.
- `test_vad_asr_2.py`: applies Silero-style smoothing to the same model, then
  decodes each closed segment with SenseVoice.
- `1.txt` and `2.txt`: sample ASR results from those two comparisons.
- `run.sh`: installs export/test dependencies, downloads temporary checkpoint
  and WAV inputs, exports the model, and runs the ONNX test.
- `README.md`: model interface, input scaling, smoothing, and usage notes.
