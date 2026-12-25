#!/usr/bin/env python3

# This file shows how to decode streams of a single streaming zipformer CTC
# model with different graphs.
#
# The recognizer is created with an HLG graph. Another graph, which is built in
# this file and accepts only the given phrases, is used for a second stream. The
# model is loaded only once.
#
# Please first run
#
#  pip install kaldifst pypinyin sentencepiece
#
# We use the following model as an example
#
"""
wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-ctc-small-2024-03-18.tar.bz2
tar xvf sherpa-onnx-streaming-zipformer-ctc-small-2024-03-18.tar.bz2
rm sherpa-onnx-streaming-zipformer-ctc-small-2024-03-18.tar.bz2

python3 ./python-api-examples/online-zipformer-ctc-graph-per-stream.py \
  --tokens ./sherpa-onnx-streaming-zipformer-ctc-small-2024-03-18/tokens.txt \
  --bpe-model ./sherpa-onnx-streaming-zipformer-ctc-small-2024-03-18/bpe.model \
  --graph ./sherpa-onnx-streaming-zipformer-ctc-small-2024-03-18/HLG.fst \
  --model ./sherpa-onnx-streaming-zipformer-ctc-small-2024-03-18/ctc-epoch-30-avg-3-chunk-16-left-128.int8.onnx \
  --phrases "YET THESE THOUGHTS" "AFTER EARLY NIGHTFALL" \
  -- \
  ./sherpa-onnx-streaming-zipformer-ctc-small-2024-03-18/test_wavs/8k.wav

"""

# (The above model is from https://github.com/k2-fsa/icefall/pull/1557)

import argparse
import tempfile
import wave
from pathlib import Path
from typing import List, Tuple

import kaldifst
import numpy as np
import sherpa_onnx


def get_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--tokens",
        type=str,
        required=True,
        help="Path to tokens.txt",
    )

    parser.add_argument(
        "--bpe-model",
        type=str,
        required=True,
        help="Path to bpe.model. It is used to split the phrases into tokens",
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to the ONNX model",
    )

    parser.add_argument(
        "--graph",
        type=str,
        required=True,
        help="Path to H.fst, HL.fst, or HLG.fst used by the recognizer",
    )

    parser.add_argument(
        "--phrases",
        type=str,
        nargs="+",
        required=True,
        help="Phrases accepted by the graph of the second stream",
    )

    parser.add_argument(
        "sound_file",
        type=str,
        help="The input sound file to decode. It must be of WAVE "
        "format with a single channel, and each sample has 16-bit, "
        "i.e., int16_t. "
        "The sample rate of the file can be arbitrary and does not need to "
        "be 16 kHz",
    )

    return parser.parse_args()


def assert_file_exists(filename: str):
    assert Path(filename).is_file(), (
        f"{filename} does not exist!\n"
        "Please refer to "
        "https://k2-fsa.github.io/sherpa/onnx/pretrained_models/index.html to download it"
    )


def read_wave(wave_filename: str) -> Tuple[np.ndarray, int]:
    """
    Args:
      wave_filename:
        Path to a wave file. It should be single channel and each sample should
        be 16-bit. Its sample rate does not need to be 16kHz.
    Returns:
      Return a tuple containing:
       - A 1-D array of dtype np.float32 containing the samples, which are
       normalized to the range [-1, 1].
       - sample rate of the wave file
    """

    with wave.open(wave_filename) as f:
        assert f.getnchannels() == 1, f.getnchannels()
        assert f.getsampwidth() == 2, f.getsampwidth()  # it is in bytes
        num_samples = f.getnframes()
        samples = f.readframes(num_samples)
        samples_int16 = np.frombuffer(samples, dtype=np.int16)
        samples_float32 = samples_int16.astype(np.float32)

        samples_float32 = samples_float32 / 32768
        return samples_float32, f.getframerate()


def build_phrase_graph(phrases: List[List[int]]) -> kaldifst.StdVectorFst:
    """Build a CTC graph that accepts exactly one of the given phrases.

    Args:
      phrases:
        Each phrase is a list of token IDs. The ID of the blank is 0.
    Returns:
      Return the graph. An input label is a token ID plus 1, since 0 means
      epsilon.
    """
    graph = kaldifst.StdVectorFst()

    def add_state(token_id: int) -> int:
        """Add a state that is entered with token_id and can repeat it"""
        s = graph.add_state()
        add_arc(s, token_id, s)
        return s

    def add_arc(src: int, token_id: int, dst: int):
        graph.add_arc(
            src,
            kaldifst.StdArc(ilabel=token_id + 1, olabel=0, weight=0, nextstate=dst),
        )

    start = add_state(0)
    graph.start = start

    for phrase in phrases:
        blank_state = start
        token_state = None
        prev = None
        for token_id in phrase:
            s = add_state(token_id)
            add_arc(blank_state, token_id, s)

            # The blank between two different tokens is optional
            if token_state is not None and token_id != prev:
                add_arc(token_state, token_id, s)

            blank_state = add_state(0)
            add_arc(s, 0, blank_state)
            token_state = s
            prev = token_id

        graph.set_final(token_state, 0)
        graph.set_final(blank_state, 0)

    return graph


def decode(
    recognizer: sherpa_onnx.OnlineRecognizer,
    streams: List[sherpa_onnx.OnlineStream],
    samples: np.ndarray,
    sample_rate: int,
) -> List[str]:
    tail_paddings = np.zeros(int(0.66 * sample_rate), dtype=np.float32)
    for s in streams:
        s.accept_waveform(sample_rate, samples)
        s.accept_waveform(sample_rate, tail_paddings)
        s.input_finished()

    while True:
        ready = [s for s in streams if recognizer.is_ready(s)]
        if len(ready) == 0:
            break

        # Streams with different graphs can be in the same batch
        recognizer.decode_streams(ready)

    return [recognizer.get_result(s) for s in streams]


def main():
    args = get_args()
    print(vars(args))

    assert_file_exists(args.tokens)
    assert_file_exists(args.bpe_model)
    assert_file_exists(args.graph)
    assert_file_exists(args.model)
    assert_file_exists(args.sound_file)

    recognizer = sherpa_onnx.OnlineRecognizer.from_zipformer2_ctc(
        tokens=args.tokens,
        model=args.model,
        num_threads=1,
        ctc_graph=args.graph,
    )

    phrases = sherpa_onnx.text2token(
        args.phrases,
        tokens=args.tokens,
        tokens_type="bpe",
        bpe_model=args.bpe_model,
        output_ids=True,
    )
    assert all(phrases), "Each phrase must contain at least one token"

    with tempfile.TemporaryDirectory() as d:
        filename = f"{d}/phrases.fst"
        build_phrase_graph(phrases).write(filename)

        streams = [recognizer.create_stream(), recognizer.create_stream()]

        # The file is read when the stream starts decoding
        streams[1].set_option("decoding_graph", filename)

        samples, sample_rate = read_wave(args.sound_file)
        results = decode(recognizer, streams, samples, sample_rate)

    print(f"Graph of the recognizer: {results[0]}")
    print(f"Graph of the phrases: {results[1]}")


if __name__ == "__main__":
    main()
