# Nemotron 3 speaker diarization

## Export and run

Run from the repository root with Python 3.12. The exporter downloads and
checks the SHA-256 of `model.safetensors`, `config.json` and
`processor_config.json` from the [pinned NVIDIA checkpoint](https://huggingface.co/nvidia/Nemotron-3-Diarization/tree/f667ed73aee57d40cc39428eb768b4fd87a0a29e).
For offline export, pass `--checkpoint-dir /path/to/snapshot` with these files.

```sh
scripts=scripts/nemo/nemotron-3-diarization
build=build-nemotron
model=$build/nemotron-3-diarization-official.onnx
cli=$build/bin/sherpa-onnx-online-speaker-diarization
python3 -m pip install -r "$scripts/requirements.txt"
python3 "$scripts/export_onnx.py" --output "$model"
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release \
  -DSHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION=ON -DSHERPA_ONNX_ENABLE_TESTS=ON \
  -DSHERPA_ONNX_ENABLE_TTS=OFF -DSHERPA_ONNX_ENABLE_PORTAUDIO=OFF \
  -DSHERPA_ONNX_ENABLE_WEBSOCKET=OFF
cmake --build "$build" --config Release -j 6 --target \
  sherpa-onnx-online-speaker-diarization nemotron-diarization-test fast-clustering-test
"$cli" --model="$model" --num-threads=2 --chunk-size-ms=720 meeting.wav
```

The default is FP32. For dynamic INT8 quantization of MatMul weights, run
`python3 "$scripts/export_onnx.py" --precision int8 --output "$build/nemotron-3-diarization-official.int8.onnx"`.
Each file includes the log-mel frontend, encoder, classifier and silence embedding.
Use mono 16 kHz audio. C++ maintains preemphasis history, FIFO and speaker cache.

## Streaming

Use `OnlineSpeakerDiarization` for live audio and recorded files. Call
`CreateStream()` on the diarizer to get one `OnlineStream` per recording.
Drain ready windows after each packet and after
`InputFinished()`. `GetResult()` returns the latest block. `Reset()` clears
all stream state, including speaker slots and the frame index.
See the [C and C++ examples](../../../sherpa-onnx/c-api/docs/speaker-diarization.dox).

The CLI loads the WAV file and replays 20 ms packets. It prints speaker turns
at the end. For bounded audio buffering, read packets as in the Python example.
`chunk_size_ms` is the audio advanced per full step, excluding right context.
Zero selects the model default (720 ms). Input packets can be any size.
The prototype measures the nominal input window in milliseconds using
`latency_ms = chunk_size_ms + 80 * right_context_frames`. For example,
`latency_ms=1040` maps to `--chunk-size-ms=720` with four lookahead frames.
The first window needs an extra
40 samples (2.5 ms) for centered feature extraction. Later windows need
144 extra samples (9 ms) for the three streaming profiles and 40 for the
30.4 s profile. These offsets do not accumulate. Use `IsReady()` after each
packet. A final short streaming window emits all its valid frames at once.

| `chunk_size_ms` | Chunk | Right context | FIFO | Update | `latency_ms` |
|---:|---:|---:|---:|---:|---:|
| 240 | 3 | 1 | 264 | 222 | 320 |
| 480 | 6 | 2 | 264 | 222 | 640 |
| 720 (default) | 9 | 4 | 264 | 222 | 1040 |
| 27200 | 340 | 40 | 40 | 300 | 30400 |

The middle four columns count 80 ms frames. The 30.4 s profile applies the
checkpoint's full-recording chunk policy through the same online API.
Nemotron has eight speaker slots, so each 10 ms frame occupies one byte.
Bit `i` indicates speech from speaker slot
`i` (default threshold 0.5). Multiple set bits indicate overlap. A final partial
10 ms frame returns a zero mask when the stream is drained.

For the Python example, install the bindings from the repository root with
`python3 -m pip install .` in the same environment as the export dependencies.

```python
import sherpa_onnx
import soundfile as sf

config = sherpa_onnx.OnlineSpeakerDiarizationConfig(
    model="build-nemotron/nemotron-3-diarization-official.onnx", chunk_size_ms=240
)
online = sherpa_onnx.OnlineSpeakerDiarization(config)
stream = online.create_stream()


def drain():
    while online.is_ready(stream):
        online.decode_stream(stream)
        block = online.get_result(stream)
        print(block.start_frame * block.frame_shift, block.speaker_activity)


with sf.SoundFile("meeting.wav") as audio:
    assert audio.samplerate == online.sample_rate and audio.channels == 1
    for packet in audio.blocks(blocksize=320, dtype="float32"):
        stream.accept_waveform(audio.samplerate, packet)
        drain()
stream.input_finished()
drain()
```

## Tests

Check model validation and checkpoint integrity without downloading weights.

```sh
SHERPA_ONNX_NEMOTRON_CLI="$cli" python3 "$scripts/test_validation.py" -v
```

Use the [60 s AMI excerpt and labels](https://github.com/NVIDIA/NeMo-Speech.cpp/tree/main/test_files/diar).
`test_export.py` uses the official streaming processor for the three low-latency
profiles and the full-recording forward pass for 30.4 s. It compares each
FP32 ONNX window with PyTorch using the same
incoming speaker cache (absolute tolerance `1e-4`). With `--cli`, it also
checks the C++ stream's independently computed activity against PyTorch
after a single recording-wide speaker assignment. Use `--chunk-size-ms` to
test one profile.
`test_diarization.py` reads the model precision from the ONNX metadata and
checks turn counts, speaker counts and diarization error rate (DER) against
the FP32 or INT8 baselines for all four profiles. Scoring
includes overlap and uses global speaker matching with zero collar.

```sh
sample=../nemo-speech.cpp/test_files/diar/ami_en2002d_2132
export SHERPA_ONNX_NEMOTRON_MODEL="$PWD/$model"
export SHERPA_ONNX_NEMOTRON_WAVE="$PWD/$sample.wav"
ctest --test-dir "$build" -C Release -R 'nemotron-diarization|fast-clustering' --output-on-failure
python3 "$scripts/test_export.py" --model "$model" --wav "$sample.wav" --cli "$cli"
python3 "$scripts/test_diarization.py" --cli "$cli" --model "$model" \
  --wav "$sample.wav" --reference "$sample.rttm" --der-tolerance 0
```

For NeMo-Speech.cpp comparisons, use NVIDIA's Q8_0 GGUF with `streaming.yaml`.
Match `chunk`, `right_context`, `fifo` and `update_period` to each profile.
Set onset and offset to 0.5, both padding and duration filters to zero. Save
`nemo-{320,640,1040,30400}.rttm` in the build directory, then
append `--build "$build" --max-disagreement-seconds 3` to the `test_diarization.py` command.
