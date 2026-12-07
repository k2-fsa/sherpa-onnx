#!/usr/bin/env python3
# Copyright    2026  Bill Sun

"""
Greedy CTC decoding of a ZIPA model with onnxruntime, with the same features
as sherpa-onnx, so that its output can be compared with

../../build/bin/sherpa-onnx-offline \
  --zipformer-ctc-model=./model.int8.onnx \
  --tokens=./tokens.txt \
  ./en-16k.wav
"""

import argparse
from typing import Tuple

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort
import soundfile as sf


def get_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to model.onnx or model.int8.onnx",
    )

    parser.add_argument(
        "--tokens",
        type=str,
        required=True,
        help="Path to tokens.txt",
    )

    parser.add_argument(
        "--wave",
        type=str,
        required=True,
        help="The input wave to be recognized",
    )

    return parser.parse_args()


class OnnxModel:
    def __init__(self, filename):
        session_opts = ort.SessionOptions()
        session_opts.inter_op_num_threads = 1
        session_opts.intra_op_num_threads = 1
        session_opts.log_severity_level = 3

        self.model = ort.InferenceSession(
            filename,
            sess_options=session_opts,
            providers=["CPUExecutionProvider"],
        )

        meta = self.model.get_modelmeta().custom_metadata_map
        self.subsampling_factor = int(meta["subsampling_factor"])

    def __call__(self, x):
        """
        Args:
          x: (num_frames, 80), float32
        Returns:
          log_probs: (num_output_frames, vocab_size)
        """
        log_probs, log_probs_len = self.model.run(
            ["log_probs", "log_probs_len"],
            {
                "x": x[None],
                "x_lens": np.array([x.shape[0]], dtype=np.int64),
            },
        )
        return log_probs[0, : log_probs_len[0]]


def load_audio(filename: str) -> Tuple[np.ndarray, int]:
    data, sample_rate = sf.read(
        filename,
        always_2d=True,
        dtype="float32",
    )
    data = data[:, 0]  # use only the first channel
    samples = np.ascontiguousarray(data)
    return samples, sample_rate


def load_tokens(filename):
    ans = dict()
    with open(filename, encoding="utf-8") as f:
        for line in f:
            fields = line.strip().split()
            if len(fields) == 1:
                ans[int(fields[0])] = " "
            else:
                ans[int(fields[1])] = fields[0]
    return ans


def compute_feat(samples, sample_rate):
    # The defaults of sherpa-onnx's FeatureExtractorConfig
    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0
    opts.frame_opts.snip_edges = False
    opts.frame_opts.samp_freq = sample_rate
    opts.mel_opts.num_bins = 80
    opts.mel_opts.low_freq = 20
    opts.mel_opts.high_freq = -400

    fbank = knf.OnlineFbank(opts)
    fbank.accept_waveform(sample_rate, samples.tolist())
    fbank.input_finished()

    features = [fbank.get_frame(i) for i in range(fbank.num_frames_ready)]
    return np.array(features, dtype=np.float32)


def main():
    args = get_args()
    print(vars(args))

    model = OnnxModel(filename=args.model)

    samples, sample_rate = load_audio(args.wave)
    if sample_rate != 16000:
        import librosa

        samples = librosa.resample(
            samples, orig_sr=sample_rate, target_sr=16000
        )
        sample_rate = 16000

    features = compute_feat(samples=samples, sample_rate=sample_rate)
    log_probs = model(features)

    id2token = load_tokens(args.tokens)

    blank = 0
    for idx, token in id2token.items():
        if token == "<blk>":
            blank = idx

    token_ids = log_probs.argmax(axis=-1).tolist()

    unique_ids = []
    timestamps = []
    prev = -1
    for i, t in enumerate(token_ids):
        if t != blank and t != prev:
            unique_ids.append(t)
            # 10 ms per input frame, as in sherpa-onnx
            timestamps.append(i * 0.01 * model.subsampling_factor)
        prev = t

    text = "".join([id2token[i] for i in unique_ids])
    print(text)
    print("timestamps:", [round(t, 2) for t in timestamps])


if __name__ == "__main__":
    main()
