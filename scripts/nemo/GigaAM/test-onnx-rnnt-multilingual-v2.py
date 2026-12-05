#!/usr/bin/env python3
"""Run the exported GigaAM Multilingual-v2 E2E graphs directly with ONNX Runtime.

Run on 16 kHz mono PCM16 WAVs with numpy, onnxruntime, sentencepiece,
soundfile and kaldi-native-fbank:

  python test-onnx-rnnt-multilingual-v2.py --model-dir model/fp32 example.wav
  python test-onnx-rnnt-multilingual-v2.py --model-dir model/fp32 --language ba example.wav

The frontend uses the original model's Hann window and HTK mel settings. This
runs its greedy search with at most three tokens per encoder frame.
Each WAV produces one JSON object with the text and token IDs. Stock Sherpa
NeMo uses a different frontend and greedy limit, so its outputs can differ.

A language hint selects the corresponding encoder exported with that default.
"""

import argparse
import json
import re
from pathlib import Path

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort
import sentencepiece as spm
import soundfile as sf


def read_audio(path):
    with sf.SoundFile(path) as wav:
        if (
            wav.format not in ("WAV", "WAVEX")
            or wav.endian == "BIG"
            or (wav.samplerate, wav.channels, wav.subtype) != (16000, 1, "PCM_16")
        ):
            raise ValueError(f"{path}: expected a 16 kHz mono PCM16 WAV")
        # libsndfile can shorten the frame count to fit a truncated data chunk.
        if re.search(r"^data : \d+ \(should be ", wav.extra_info, re.MULTILINE):
            raise ValueError(f"{path}: truncated PCM data")
        sample_count = wav.frames
        if not 320 <= sample_count <= 30 * 16000:
            raise ValueError(f"{path}: expected a single clip from 20 ms to 30 s")
        audio = wav.read(frames=sample_count, dtype="float32")
    if len(audio) != sample_count:
        raise ValueError(f"{path}: truncated PCM data")
    return audio


def read_features(path):
    audio = read_audio(path)
    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = 16000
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

    fbank = knf.OnlineFbank(opts)
    fbank.accept_waveform(16000, audio)
    fbank.input_finished()
    return np.stack([fbank.get_frame(i) for i in range(fbank.num_frames_ready)])


class OnnxModel:
    def __init__(self, encoder_path, model_dir, num_threads):
        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = num_threads
        self.encoder = ort.InferenceSession(
            str(encoder_path), options, providers=["CPUExecutionProvider"]
        )
        self.decoder = ort.InferenceSession(
            str(model_dir / "decoder.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.joiner = ort.InferenceSession(
            str(model_dir / "joiner.onnx"), options, providers=["CPUExecutionProvider"]
        )
        meta = self.encoder.get_modelmeta().custom_metadata_map
        self.blank = int(meta["vocab_size"])
        self.state_shape = (int(meta["pred_rnn_layers"]), 1, int(meta["pred_hidden"]))
        self.tokenizer = spm.SentencePieceProcessor(
            model_proto=(model_dir / "tokenizer.model").read_bytes()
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

    def decode(self, features):
        encoded, lengths = self.encoder.run(
            None,
            {
                "audio_signal": np.ascontiguousarray(features.T[None]),
                "length": np.array([len(features)], dtype=np.int64),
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
        "--language", default="auto", help="Exported hint (default: auto)"
    )
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("wav", type=Path, nargs="+")
    args = parser.parse_args()
    name = (
        "encoder.onnx" if args.language == "auto" else f"encoder.{args.language}.onnx"
    )
    encoder = args.model_dir / name
    if not encoder.is_file():
        parser.error(f"encoder for {args.language!r} is missing: {encoder}")
    model = OnnxModel(encoder, args.model_dir, args.num_threads)
    for path in args.wav:
        features = read_features(path)
        print(json.dumps(model.decode(features), ensure_ascii=False))


if __name__ == "__main__":
    main()
