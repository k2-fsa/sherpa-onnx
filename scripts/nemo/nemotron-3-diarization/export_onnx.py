#!/usr/bin/env python3
#
# Copyright (c)  2026  Xiaomi Corporation
# Copyright (c)  2026  Pingfeng Luo

"""Export the pinned NVIDIA Nemotron 3 Diarization checkpoint to ONNX."""

import argparse
import hashlib
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from huggingface_hub import snapshot_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForAudioFrameClassification, AutoProcessor

MODEL_ID = "nvidia/Nemotron-3-Diarization"
REVISION = "f667ed73aee57d40cc39428eb768b4fd87a0a29e"
FILES = {
    "config.json": "dd795ec07ffa09acf18d231aa3fa8642aa5c521760953754e02559a7413b6873",
    "processor_config.json": "91726746788a024a2f0f2f699a6c3667f0d74e6a0e9288fc44fe3018e23af68e",
    "model.safetensors": "c074d86335b3b794f8fa5edc25594558f128bdb3914d27806a3a5a2e44963cb6",
}
INPUTS = [
    "frontend/preemphasized",
    "chunk_mel_length",
    "context_embeds",
    "context_length",
]
OUTPUTS = ["logits", "embeds", "silence"]


def load_checkpoint(directory):
    """Use the same verified files for online and air-gapped exports."""
    if directory is None:
        directory = Path(
            snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=list(FILES))
        )
    for name, digest in FILES.items():
        with (directory / name).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError(f"{name} does not match {MODEL_ID}@{REVISION}")
    processor = AutoProcessor.from_pretrained(directory, local_files_only=True)
    model = AutoModelForAudioFrameClassification.from_pretrained(
        directory,
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="eager",
        dtype=torch.float32,
    ).eval()
    return model, processor


class NemotronStep(torch.nn.Module):
    """One window with caller-owned speaker cache, FIFO and waveform history."""

    def __init__(self, model, extractor):
        super().__init__()
        self.encoder = model.model
        self.classifier = model.classifier
        self.factor = model.config.audio_config.subsampling_factor
        self.n_fft = extractor.n_fft
        self.hop = extractor.hop_length
        self.register_buffer(
            "window", torch.hann_window(extractor.win_length, periodic=False)
        )
        self.register_buffer("mel_filters", extractor.mel_filters)
        self.register_buffer("silence", model.silence_embeds.detach().reshape(-1))

    def features(self, samples, valid_frames):
        # C++ already centered the window and applied continuous preemphasis.
        spectrum = torch.stft(
            samples,
            self.n_fft,
            hop_length=self.hop,
            win_length=self.window.numel(),
            window=self.window,
            center=False,
            return_complex=False,
        )
        power = spectrum.square().sum(-1)
        mel = torch.log(self.mel_filters @ power + 2**-24).transpose(1, 2)
        # Keep the final masked STFT frame: skipping it changes the upsampler
        # at an exact multiple of the stacking factor.
        valid = torch.arange(mel.shape[1], device=mel.device) < valid_frames
        return mel * valid[None, :, None]

    def forward(self, samples, valid_frames, context, context_length):
        features = self.features(samples, valid_frames)
        # The official embedder zero-pads the last incomplete group of 8.
        chunk = self.encoder.audio_tower.embedder(features)
        embeddings = torch.cat((context, chunk), dim=1)
        positions = torch.arange(embeddings.shape[1], device=samples.device)[None, :]
        valid = (valid_frames + self.factor - 1) // self.factor
        hidden = self.encoder(
            inputs_embeds=embeddings,
            position_ids=positions,
            attention_mask=positions < context_length + valid,
        )
        return self.classifier(hidden.last_hidden_state), embeddings, self.silence


def metadata(config, extractor, precision):
    audio = config.audio_config
    return {
        "model_type": "nemotron_3_diarization",
        "version": 1,
        "source": MODEL_ID,
        "model_revision": REVISION,
        "precision": precision,
        "sample_rate": extractor.sampling_rate,
        "n_fft": extractor.n_fft,
        "win_length": extractor.win_length,
        "hop_length": extractor.hop_length,
        "preemphasis": extractor.preemphasis,
        "num_mel_bins": audio.num_mel_bins,
        "num_speakers": config.head_config.num_speakers,
        "hidden_size": audio.hidden_size,
        "subsampling_factor": audio.subsampling_factor,
        "chunk_length": config.chunk_length,
        "chunk_right_context": config.chunk_right_context,
        "fifo_length": config.fifo_length,
        "speaker_cache_length": config.streaming_config.speaker_cache_length,
        "speaker_cache_update_period": config.speaker_cache_update_period,
        "activity_threshold": 0.5,
    }


def example_inputs(step, frames, valid, cached):
    samples = torch.randn(1, (frames - 1) * step.hop + step.n_fft) * 0.1
    context = torch.randn(1, cached, step.silence.numel())
    return samples, torch.tensor(valid), context, torch.tensor(cached)


def verify(path, step, precision):
    """Exercise dynamic time, empty history and a masked tail before publishing."""
    onnx.checker.check_model(str(path))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for frames, valid, cached in [(32, 32, 0), (17, 16, 3), (6, 5, 1)]:
        args = example_inputs(step, frames, valid, cached)
        inputs = {name: value.numpy() for name, value in zip(INPUTS, args)}
        outputs = session.run(OUTPUTS, inputs)
        for name, actual, expected in zip(OUTPUTS, outputs, step(*args)):
            if actual.shape != tuple(expected.shape) or not np.isfinite(actual).all():
                raise ValueError(
                    f"Invalid {name} for {frames} frames and {cached} cached"
                )
            if precision == "fp32" or name == "silence":
                if name == "logits":
                    actual = torch.from_numpy(actual).sigmoid().numpy()
                    expected = expected.sigmoid()
                np.testing.assert_allclose(
                    actual, expected.numpy(), atol=1e-4, rtol=0, err_msg=name
                )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-dir", type=Path, help="Local copy of the pinned NVIDIA snapshot"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("nemotron-3-diarization.onnx")
    )
    parser.add_argument("--precision", choices=("fp32", "int8"), default="fp32")
    args = parser.parse_args()
    torch.manual_seed(0)
    model, processor = load_checkpoint(args.checkpoint_dir)
    extractor = processor.feature_extractor
    step = NemotronStep(model, extractor).eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        path = Path(tmp) / "fp32.onnx"
        torch.onnx.export(
            step,
            example_inputs(step, 104, 104, 7),
            str(path),
            input_names=INPUTS,
            output_names=OUTPUTS,
            dynamic_axes={
                INPUTS[0]: {1: "samples"},
                INPUTS[2]: {1: "context"},
                "logits": {1: "frames"},
                "embeds": {1: "encoder_frames"},
            },
            opset_version=17,
            dynamo=False,
        )
        if args.precision == "int8":
            quantized = Path(tmp) / "int8.onnx"
            quantize_dynamic(
                str(path),
                str(quantized),
                op_types_to_quantize=["MatMul"],
                weight_type=QuantType.QInt8,
            )
            path = quantized
        graph = onnx.load(path)
        props = metadata(model.config, extractor, args.precision)
        properties = {key: str(value) for key, value in props.items()}
        onnx.helper.set_model_props(graph, properties)
        onnx.save(graph, path)
        del graph
        verify(path, step, args.precision)
        path.replace(args.output)
    print(f"Exported {MODEL_ID}@{REVISION} ({args.precision}) to {args.output}")


if __name__ == "__main__":
    main()
