#!/usr/bin/env python3
# Copyright      2026  Xiaomi Corp.        (authors: Fangjun Kuang)
# Copyright (c)  2026  Anthony Mercer
import argparse
from pathlib import Path

import kaldi_native_fbank as knf
import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
import time


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--encoder", type=str, required=True, help="Path to encoder.onnx"
    )
    parser.add_argument(
        "--decoder", type=str, required=True, help="Path to decoder.onnx"
    )
    parser.add_argument("--joiner", type=str, required=True, help="Path to joiner.onnx")

    parser.add_argument("--tokens", type=str, required=True, help="Path to tokens.txt")

    parser.add_argument("--wav", type=str, required=True, help="Path to test.wav")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["verbatim", "intended"],
        default="verbatim",
        help="Transcription mode to test (default: verbatim)",
    )

    return parser.parse_args()


def create_fbank():
    opts = knf.NemoFbankOptions(
        samp_freq=16000,
        frame_shift_ms=10,
        frame_length_ms=25,
        num_mel_bins=128,
        low_freq=0,
        high_freq=0,
        preemph_coeff=0.97,
    )
    return knf.OnlineNemoFbank(opts)


def compute_features(audio, fbank):
    assert len(audio.shape) == 1, audio.shape
    fbank.accept_waveform(16000, audio)
    fbank.input_finished()
    num_frames = fbank.num_frames_ready
    ans, sample_offset = fbank.get_frames(0, num_frames, is_final=True)
    assert sample_offset == 0, sample_offset
    return np.asarray(ans)


def tokens_to_text(tokens):
    """Join BPE tokens, turning byte-fallback tokens such as <0xE3> into
    UTF-8 bytes."""
    data = b""
    for t in tokens:
        if len(t) == 6 and t.startswith("<0x") and t.endswith(">"):
            data += bytes([int(t[3:5], 16)])
        else:
            data += t.encode("utf-8")
    return data.decode("utf-8", errors="replace").replace("▁", " ").strip()


def display(sess, model):
    print(f"=========={model} Input==========")
    for i in sess.get_inputs():
        print(i)
    print(f"=========={model }Output==========")
    for i in sess.get_outputs():
        print(i)


class OnnxModel:
    def __init__(
        self,
        encoder: str,
        decoder: str,
        joiner: str,
    ):
        self.mode_id = 0
        self.init_encoder(encoder)
        display(self.encoder, "encoder")
        self.init_decoder(decoder)
        display(self.decoder, "decoder")
        self.init_joiner(joiner)
        display(self.joiner, "joiner")

    def init_encoder(self, encoder):
        session_opts = ort.SessionOptions()
        session_opts.inter_op_num_threads = 1
        session_opts.intra_op_num_threads = 1

        self.encoder = ort.InferenceSession(
            encoder,
            sess_options=session_opts,
            providers=["CPUExecutionProvider"],
        )

        meta = self.encoder.get_modelmeta().custom_metadata_map
        self.normalize_type = meta["normalize_type"]
        print(meta)

        self.pred_rnn_layers = int(meta["pred_rnn_layers"])
        # The KDA prediction network keeps its state in tensors wider than
        # pred_hidden
        self.decoder_state_dim = int(meta["decoder_state_dim"])

    def init_decoder(self, decoder):
        session_opts = ort.SessionOptions()
        session_opts.inter_op_num_threads = 1
        session_opts.intra_op_num_threads = 1

        self.decoder = ort.InferenceSession(
            decoder,
            sess_options=session_opts,
            providers=["CPUExecutionProvider"],
        )

    def init_joiner(self, joiner):
        session_opts = ort.SessionOptions()
        session_opts.inter_op_num_threads = 1
        session_opts.intra_op_num_threads = 1

        self.joiner = ort.InferenceSession(
            joiner,
            sess_options=session_opts,
            providers=["CPUExecutionProvider"],
        )

    def get_decoder_state(self):
        batch_size = 1
        shape = (self.pred_rnn_layers, batch_size, self.decoder_state_dim)
        state0 = torch.zeros(shape).numpy()
        state1 = torch.zeros(shape).numpy()
        return state0, state1

    def run_encoder(self, x: np.ndarray):
        # x: (T, C)
        x = torch.from_numpy(x)
        x = x.t().unsqueeze(0)
        # x: [1, C, T]
        x_lens = torch.tensor([x.shape[-1]], dtype=torch.int64)

        encoder_out, out_len = self.encoder.run(
            [
                self.encoder.get_outputs()[0].name,
                self.encoder.get_outputs()[1].name,
            ],
            {
                self.encoder.get_inputs()[0].name: x.numpy(),
                self.encoder.get_inputs()[1].name: x_lens.numpy(),
            },
        )
        # [batch_size, dim, T]
        return encoder_out

    def run_decoder(
        self,
        token: int,
        state0: np.ndarray,
        state1: np.ndarray,
    ):
        target = torch.tensor([[token]], dtype=torch.int32).numpy()
        target_len = torch.tensor([1], dtype=torch.int32).numpy()

        (
            decoder_out,
            decoder_out_length,
            state0_next,
            state1_next,
        ) = self.decoder.run(
            [
                self.decoder.get_outputs()[0].name,
                self.decoder.get_outputs()[1].name,
                self.decoder.get_outputs()[2].name,
                self.decoder.get_outputs()[3].name,
            ],
            {
                self.decoder.get_inputs()[0].name: target,
                self.decoder.get_inputs()[1].name: target_len,
                self.decoder.get_inputs()[2].name: state0,
                self.decoder.get_inputs()[3].name: state1,
                "mode": np.asarray([self.mode_id], dtype=np.int32),
            },
        )
        return decoder_out, state0_next, state1_next

    def run_joiner(
        self,
        encoder_out: np.ndarray,
        decoder_out: np.ndarray,
    ):
        # encoder_out: [batch_size,  dim, 1]
        # decoder_out: [batch_size,  dim, 1]
        logit = self.joiner.run(
            [
                self.joiner.get_outputs()[0].name,
            ],
            {
                self.joiner.get_inputs()[0].name: encoder_out,
                self.joiner.get_inputs()[1].name: decoder_out,
            },
        )[0]
        # logit: [batch_size, 1, 1, vocab_size]
        return logit


def main():
    args = get_args()
    assert Path(args.encoder).is_file(), args.encoder
    assert Path(args.decoder).is_file(), args.decoder
    assert Path(args.joiner).is_file(), args.joiner
    assert Path(args.tokens).is_file(), args.tokens
    assert Path(args.wav).is_file(), args.wav

    print(vars(args))

    model = OnnxModel(args.encoder, args.decoder, args.joiner)

    id2token = dict()
    with open(args.tokens, encoding="utf-8") as f:
        for line in f:
            t, idx = line.split()
            id2token[int(idx)] = t
    vocab_size = len(id2token)

    fbank = create_fbank()
    audio, sample_rate = sf.read(args.wav, dtype="float32", always_2d=True)
    audio = audio[:, 0]  # only use the first channel
    if sample_rate != 16000:
        audio = librosa.resample(
            audio,
            orig_sr=sample_rate,
            target_sr=16000,
        )
        sample_rate = 16000

    audio_duration = audio.shape[0] / sample_rate
    tail_padding = np.zeros(sample_rate * 2)

    audio = np.concatenate([audio, tail_padding])

    start = time.time()
    features = compute_features(audio, fbank)
    if model.normalize_type != "":
        assert model.normalize_type == "per_feature", model.normalize_type
        features = torch.from_numpy(features)
        mean = features.mean(dim=0, keepdims=True)
        stddev = features.std(dim=0, keepdims=True) + 1e-5
        features = (features - mean) / stddev
        features = features.numpy()
    print(audio.shape)
    print("features.shape", features.shape)

    encoder_out = model.run_encoder(features)
    mode = args.mode
    print(f"Mode: {mode}")
    model.mode_id = {"verbatim": 0, "intended": 1}[mode]

    blank = len(id2token) - 1
    ans = [blank]
    state0, state1 = model.get_decoder_state()
    decoder_out, state0, state1 = model.run_decoder(ans[-1], state0, state1)

    # Greedy TDT search: a duration of 0 stays on the same frame.
    max_tokens_per_frame = 5
    tokens_this_frame = 0
    t = 0
    while t < encoder_out.shape[2]:
        encoder_out_t = encoder_out[:, :, t : t + 1]
        logits = model.run_joiner(encoder_out_t, decoder_out)
        logits = torch.from_numpy(logits).squeeze()

        token_logits = logits[:vocab_size]
        duration_logits = logits[vocab_size:]
        idx = torch.argmax(token_logits, dim=-1).item()
        skip = torch.argmax(duration_logits, dim=-1).item()

        if idx != blank:
            ans.append(idx)
            decoder_out, state0, state1 = model.run_decoder(idx, state0, state1)
            tokens_this_frame += 1

        if skip > 0:
            tokens_this_frame = 0

        if tokens_this_frame >= max_tokens_per_frame:
            tokens_this_frame = 0
            skip = 1

        if idx == blank and skip == 0:
            tokens_this_frame = 0
            skip = 1

        t += skip

    elapsed_seconds = time.time() - start
    real_time_factor = elapsed_seconds / audio_duration

    ans = ans[1:]  # remove the first blank
    tokens = [id2token[i] for i in ans]
    text = tokens_to_text(tokens)

    print(ans)
    print(args.wav)
    print(text)
    print(f"RTF: {real_time_factor}")


if __name__ == "__main__":
    main()
