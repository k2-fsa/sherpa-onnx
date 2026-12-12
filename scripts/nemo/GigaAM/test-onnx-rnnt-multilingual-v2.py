#!/usr/bin/env python3
"""Run the exported GigaAM Multilingual-v2 E2E graphs directly with ONNX Runtime.

  python test-onnx-rnnt-multilingual-v2.py --model-dir model/fp32 example.wav
  python test-onnx-rnnt-multilingual-v2.py --model-dir model/fp32 --language ba example.wav

Each file must be 20 ms to 30 s long and produces one JSON object with the text
and token IDs. The same encoder accepts Auto and explicit language hints.
"""

import argparse
import json
from pathlib import Path

import kaldi_native_fbank as knf
import librosa
import numpy as np
import onnxruntime as ort
import sentencepiece as spm
import soundfile as sf

SAMPLE_RATE = 16000


def read_audio(path):
    with sf.SoundFile(path) as wav:
        sample_rate = wav.samplerate
        if not 0.02 <= len(wav) / sample_rate <= 30:
            raise ValueError(f"{path}: expected a single clip from 20 ms to 30 s")
        audio = wav.read(dtype="float32", always_2d=True)[:, 0]
    if sample_rate != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
    return audio


def create_fbank():
    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = SAMPLE_RATE
    opts.frame_opts.frame_length_ms = 20
    opts.frame_opts.frame_shift_ms = 10
    opts.frame_opts.dither = 0
    opts.frame_opts.preemph_coeff = 0
    opts.frame_opts.remove_dc_offset = False
    opts.frame_opts.window_type = "hann"
    opts.frame_opts.round_to_power_of_two = False
    opts.frame_opts.snip_edges = True
    opts.mel_opts.num_bins = 64
    opts.mel_opts.low_freq = 0
    opts.mel_opts.high_freq = 8000
    # Use triangles linear in Hz, with HTK-spaced peaks and no area scaling.
    opts.mel_opts.is_librosa = True
    opts.mel_opts.use_slaney_mel_scale = False
    opts.mel_opts.norm = ""
    opts.use_log_floor = True
    opts.eps = 1e-9
    return knf.OnlineFbank(opts)


def compute_features(audio, fbank):
    fbank.accept_waveform(SAMPLE_RATE, audio)
    fbank.input_finished()
    return np.stack([fbank.get_frame(i) for i in range(fbank.num_frames_ready)])


class OnnxModel:
    def __init__(self, model_dir, num_threads):
        session_opts = ort.SessionOptions()
        session_opts.inter_op_num_threads = 1
        session_opts.intra_op_num_threads = num_threads
        self.encoder = ort.InferenceSession(
            str(model_dir / "encoder.onnx"),
            sess_options=session_opts,
            providers=["CPUExecutionProvider"],
        )
        self.decoder = ort.InferenceSession(
            str(model_dir / "decoder.onnx"),
            sess_options=session_opts,
            providers=["CPUExecutionProvider"],
        )
        self.joiner = ort.InferenceSession(
            str(model_dir / "joiner.onnx"),
            sess_options=session_opts,
            providers=["CPUExecutionProvider"],
        )
        meta = self.encoder.get_modelmeta().custom_metadata_map
        self.language_slots = json.loads(meta["language_slots"])
        self.language_shape = next(
            item.shape
            for item in self.encoder.get_overridable_initializers()
            if item.name == "language_vector"
        )
        self.blank = int(meta["vocab_size"])
        self.state_shape = (int(meta["pred_rnn_layers"]), 1, int(meta["pred_hidden"]))
        self.tokenizer = spm.SentencePieceProcessor(
            model_file=str(model_dir / "tokenizer.model")
        )
        if self.tokenizer.get_piece_size() != self.blank:
            raise ValueError("The tokenizer vocabulary does not match the encoder")
        self.decoder_inputs = [item.name for item in self.decoder.get_inputs()]
        self.joiner_inputs = [item.name for item in self.joiner.get_inputs()]

    def predict(self, token, hidden, cell):
        inputs = (
            np.array([[token]], dtype=np.int32),
            np.array([1], dtype=np.int32),
            hidden,
            cell,
        )
        pred, _, hidden, cell = self.decoder.run(
            None, dict(zip(self.decoder_inputs, inputs))
        )
        return pred, hidden, cell

    def decode(self, features, language_vector):
        encoded, lengths = self.encoder.run(
            None,
            {
                "audio_signal": np.ascontiguousarray(features.T[None]),
                "length": np.array([len(features)], dtype=np.int64),
                "language_vector": language_vector,
            },
        )
        pred, hidden, cell = self.predict(
            self.blank,
            np.zeros(self.state_shape, dtype=np.float32),
            np.zeros(self.state_shape, dtype=np.float32),
        )
        ids = []
        for t in range(int(lengths[0])):
            frame = np.ascontiguousarray(encoded[:, :, t : t + 1])
            for _ in range(3):
                (logits,) = self.joiner.run(
                    None, dict(zip(self.joiner_inputs, (frame, pred)))
                )
                token = int(logits.argmax())
                if token == self.blank:
                    break
                ids.append(token)
                pred, hidden, cell = self.predict(token, hidden, cell)

        return {"text": self.tokenizer.decode(ids), "token_ids": ids}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("."))
    parser.add_argument(
        "--language", default="auto", help="Language hint (default: auto)"
    )
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("wav", type=Path, nargs="+")
    args = parser.parse_args()
    model = OnnxModel(args.model_dir, args.num_threads)
    if args.language not in model.language_slots:
        parser.error(f"unknown language: {args.language!r}")
    language_vector = np.zeros(model.language_shape, dtype=np.float32)
    language_vector[0, model.language_slots[args.language]] = 1
    for path in args.wav:
        audio = read_audio(path)
        features = compute_features(audio, create_fbank())
        print(json.dumps(model.decode(features, language_vector), ensure_ascii=False))


if __name__ == "__main__":
    main()
