#!/usr/bin/env python3

r"""Run online Nemotron 3 speaker diarization on a 16 kHz mono WAV file.

From the sherpa-onnx repository root, copy and run these commands to download
the model and test WAV, then run this example:

    wget https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-nemotron-3-diarization-int8-2026-12-21.tar.bz2
    tar xvf sherpa-onnx-nemotron-3-diarization-int8-2026-12-21.tar.bz2
    rm sherpa-onnx-nemotron-3-diarization-int8-2026-12-21.tar.bz2
    wget https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/0-four-speakers-zh.wav
    python3 ./python-api-examples/online-nemotron-3-speaker-diarization.py \
      --model=./sherpa-onnx-nemotron-3-diarization-int8-2026-12-21/nemotron-3-diarization.int8.onnx \
      --wav=./0-four-speakers-zh.wav

The example prints speaker turns. Each turn includes its start and end time
and a speaker slot such as `speaker_00`.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(
            "./sherpa-onnx-nemotron-3-diarization-int8-2026-12-21/nemotron-3-diarization.int8.onnx"
        ),
    )
    parser.add_argument("--wav", type=Path, default=Path("./0-four-speakers-zh.wav"))
    parser.add_argument(
        "--chunk-size-ms",
        type=int,
        default=240,
        choices=(0, 240, 480, 720, 27200),
        help="Audio advanced per full step, excluding lookahead; 0 uses model default",
    )
    args = parser.parse_args()

    samples, sample_rate = sf.read(args.wav, dtype="float32", always_2d=True)
    if samples.shape[1] != 1:
        raise ValueError(f"Expected mono audio, got {samples.shape[1]} channels")
    samples = np.ascontiguousarray(samples[:, 0])

    config = sherpa_onnx.OnlineSpeakerDiarizationConfig(
        model=str(args.model), chunk_size_ms=args.chunk_size_ms, num_threads=2
    )
    if not config.validate():
        raise ValueError(f"Invalid diarization config: {config}")

    diarizer = sherpa_onnx.OnlineSpeakerDiarization(config)
    if sample_rate != diarizer.sample_rate:
        raise ValueError(
            f"Expected {diarizer.sample_rate} Hz audio, got {sample_rate} Hz"
        )

    stream = diarizer.create_stream()
    turns = [[] for _ in range(8)]
    active_start = [None] * 8
    next_frame = 0
    frame_shift = None

    def drain():
        nonlocal frame_shift, next_frame
        while diarizer.is_ready(stream):
            diarizer.decode_stream(stream)
            result = diarizer.get_result(stream)
            if result.num_speaker_slots != 8:
                raise RuntimeError(
                    f"Expected 8 speaker slots, got {result.num_speaker_slots}"
                )
            if result.start_frame != next_frame:
                raise RuntimeError(
                    f"Expected frame {next_frame}, got {result.start_frame}"
                )
            if frame_shift is None:
                frame_shift = result.frame_shift
            elif result.frame_shift != frame_shift:
                raise RuntimeError("The result frame shift changed during decoding")

            for frame_offset, mask in enumerate(result.speaker_activity):
                frame = result.start_frame + frame_offset
                for speaker in range(result.num_speaker_slots):
                    is_active = mask & (1 << speaker)
                    if is_active and active_start[speaker] is None:
                        active_start[speaker] = frame
                    elif not is_active and active_start[speaker] is not None:
                        turns[speaker].append((active_start[speaker], frame))
                        active_start[speaker] = None

            next_frame += result.num_frames

    packet_size = diarizer.sample_rate // 50
    start_time = time.perf_counter()
    for offset in range(0, len(samples), packet_size):
        packet = samples[offset : offset + packet_size]
        stream.accept_waveform(sample_rate, packet)
        drain()

    stream.input_finished()
    drain()
    elapsed = time.perf_counter() - start_time
    audio_duration = len(samples) / sample_rate

    for speaker, start in enumerate(active_start):
        if start is not None:
            turns[speaker].append((start, next_frame))

    num_turns = 0
    for speaker, intervals in enumerate(turns):
        for start, end in intervals:
            print(
                f"{start * frame_shift:.2f} -- {end * frame_shift:.2f} "
                f"speaker_{speaker:02d}"
            )
            num_turns += 1
    if num_turns == 0:
        raise RuntimeError("The model did not detect any speaker activity")
    print(f"Audio duration: {audio_duration:.3f} s")
    print(f"Elapsed seconds: {elapsed:.3f} s")
    print(
        f"Real time factor (RTF): {elapsed:.3f} / {audio_duration:.3f} "
        f"= {elapsed / audio_duration:.3f}"
    )


if __name__ == "__main__":
    main()
