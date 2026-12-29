#!/usr/bin/env python3
"""Decode a 16 kHz WAV file with an exported TinyASR TDT or RNN-T model."""

import argparse
import time

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort
import soundfile as sf


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", required=True, help="Path to encoder.onnx")
    parser.add_argument("--decoder", required=True, help="Path to decoder.onnx")
    parser.add_argument("--joiner", required=True, help="Path to joiner.onnx")
    parser.add_argument("--tokens", required=True, help="Path to tokens.txt")
    parser.add_argument("--wav", required=True, help="Path to a 16 kHz WAV file")
    return parser.parse_args()


def create_fbank():
    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0
    opts.frame_opts.snip_edges = False
    opts.mel_opts.num_bins = 80
    opts.mel_opts.high_freq = -400
    return knf.OnlineFbank(opts)


def compute_features(audio, fbank):
    fbank.accept_waveform(16000, audio)
    fbank.input_finished()
    features = np.empty((fbank.num_frames_ready, fbank.dim), dtype=np.float32)
    for i in range(fbank.num_frames_ready):
        features[i] = fbank.get_frame(i)
    return features


def read_audio(path):
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if sample_rate != 16000:
        raise ValueError(f"Expected 16000 Hz, got {sample_rate} Hz in '{path}'")
    if len(audio) == 0:
        raise ValueError(f"Empty audio file: '{path}'")
    return audio[:, 0]


def display(sess, model):
    print(f"=========={model} Input==========")
    for i in sess.get_inputs():
        print(i)
    print(f"=========={model} Output==========")
    for i in sess.get_outputs():
        print(i)


class OnnxModel:
    def __init__(self, encoder: str, decoder: str, joiner: str):
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1

        def load(filename):
            return ort.InferenceSession(
                filename, sess_options=opts, providers=["CPUExecutionProvider"]
            )

        self.encoder = load(encoder)
        self.decoder = load(decoder)
        self.joiner = load(joiner)

        meta = self.decoder.get_modelmeta().custom_metadata_map
        self.context_size = int(meta["context_size"])
        self.vocab_size = int(meta["vocab_size"])

    def run_encoder(self, x: np.ndarray, x_lens: np.ndarray):
        # x: (N, T, 80)
        return self.encoder.run(None, {"x": x, "x_lens": x_lens})

    def run_decoder(self, y: np.ndarray, state):
        inputs = {"y": y}
        if state is not None:
            inputs["state"] = state
        outputs = self.decoder.run(None, inputs)
        return outputs[0], outputs[1] if state is not None else None

    def run_joiner(self, encoder_out: np.ndarray, decoder_out: np.ndarray):
        return self.joiner.run(
            None, {"encoder_out": encoder_out, "decoder_out": decoder_out}
        )[0]

    def decode(self, encoder_out, out_lens):
        """Decode one utterance, excluding padding even for a very short clip."""
        inputs = self.decoder.get_inputs()
        state = None
        if len(inputs) == 2:
            state = np.zeros((1, *inputs[1].shape[1:]), dtype=np.float32)
        return greedy_search(
            encoder_out[0, : out_lens[0]],
            self.context_size,
            self.vocab_size,
            self.run_decoder,
            self.run_joiner,
            state,
        )


def greedy_search(
    encoder_out, context_size, vocab_size, run_decoder, run_joiner, state=None
):
    # TinyASR starts with an all-blank context. A blank must advance time.
    ids = [0] * context_size
    frames = []
    steps = []
    t = repeats = 0
    decoder_out, state = run_decoder(np.array([ids], dtype=np.int64), state)

    while t < len(encoder_out):
        frame = encoder_out[t][None]
        logits = run_joiner(frame, decoder_out)[0]
        token = int(logits[:vocab_size].argmax())
        durations = logits[vocab_size:]

        if not len(durations):
            step = int(token == 0)
        elif token == 0:
            step = 1 + int(durations[1:].argmax())
        else:
            step = int(durations.argmax())

        if token != 0:
            ids.append(token)
            frames.append(t)
            if len(durations):
                steps.append(step)
            decoder_out, state = run_decoder(
                np.array([ids[-context_size:]], dtype=np.int64), state
            )

        repeats = repeats + 1 if step == 0 else 0
        # Upstream caps TDT zero-duration runs at five and RNN-T emissions at three.
        if repeats == (5 if len(durations) else 3):
            step, repeats = 1, 0
        t += step

    return ids[context_size:], frames, steps


def main():
    args = get_args()
    model = OnnxModel(args.encoder, args.decoder, args.joiner)
    display(model.encoder, "encoder")
    display(model.decoder, "decoder")
    display(model.joiner, "joiner")

    id2token = {}
    with open(args.tokens, encoding="utf-8") as f:
        for line in f:
            token, idx = line.rstrip("\n").rsplit(" ", 1)
            id2token[int(idx)] = token
    assert len(id2token) == model.vocab_size

    audio = read_audio(args.wav)
    start = time.perf_counter()
    features = compute_features(audio, create_fbank())
    x_lens = np.array([len(features)], dtype=np.int64)
    encoder_out, out_lens = model.run_encoder(features[None], x_lens)
    ids, _, _ = model.decode(encoder_out, out_lens)
    elapsed = time.perf_counter() - start

    text = "".join(id2token[i] for i in ids).replace("▁", " ").strip()
    print(ids)
    print(args.wav)
    print(text)
    print(f"RTF: {elapsed / (len(audio) / 16000):.3f}")


if __name__ == "__main__":
    main()
