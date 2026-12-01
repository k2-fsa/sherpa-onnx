#!/usr/bin/env python3
"""Export the GigaAM Multilingual-v2 E2E head for Sherpa's offline NeMo decoder."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import onnx
import torch
from gigaam.model import GigaAMDualASR
from gigaam.utils import onnx_converter
from omegaconf import OmegaConf
from safetensors.torch import load_file
from torch import Tensor

LANGUAGE_INPUT = "language_vector"
ENCODER_DATA = "encoder.weights.data"
MODEL_NOTICE = """GigaAM Multilingual-v2 E2E, exported to ONNX for sherpa-onnx.

Original model and checkpoint: Copyright (c) 2026 Giga, MIT. See LICENSE.
https://huggingface.co/ai-sage/GigaAM-Multilingual-v2

The upstream GigaAM encoder credits code adapted from Xiaomi Corp.,
Daniel Povey, and Zengwei Yao under Apache License 2.0.
https://github.com/salute-developers/GigaAM/blob/e9bbf2e773eedd217c6f0d3b89b9728c41332b7d/gigaam/encoder.py
Apache License 2.0: https://www.apache.org/licenses/LICENSE-2.0
"""


class EncoderWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, audio_signal: Tensor, length: Tensor, language_vector: Tensor):
        language_vector = language_vector.expand(length.shape[0], -1)
        encoded, encoded_len = self.model.forward_for_export(
            audio_signal, length, language_vector
        )
        return encoded, encoded_len.to(torch.int64)


class DecoderWrapper(torch.nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, x: Tensor, unused_x_len: Tensor, h: Tensor, c: Tensor):
        embed = self.decoder.embed(x)
        prediction, (h, c) = self.decoder.lstm(embed.transpose(0, 1), (h, c))
        return prediction.permute(1, 2, 0), unused_x_len + 1, h, c


def load_model(source, config):
    for decoding in config["decodings"].values():
        decoding["model_path"] = str(source / Path(decoding["model_path"]).name)
    model = GigaAMDualASR(OmegaConf.create(config))
    weights = load_file(source / "model.safetensors", device="cpu")
    model.load_state_dict(
        {name.removeprefix("model."): tensor for name, tensor in weights.items()},
        strict=True,
    )
    return model.float().eval()


def export_graphs(model, directory, language_slots):
    decoder = model.heads["e2e"].decoder
    joiner = model.heads["e2e"].joint
    tokenizer = model.decodings["e2e"].tokenizer.model
    vocab_size = tokenizer.vocab_size()
    if decoder.blank_id != vocab_size or decoder.embed.num_embeddings != vocab_size + 1:
        raise ValueError("Expected the RNN-T blank immediately after the E2E vocabulary.")

    with (directory / "tokens.txt").open("w", encoding="utf-8") as tokens:
        for index in range(vocab_size):
            tokens.write(f"{tokenizer.id_to_piece(index)} {index}\n")
        tokens.write(f"<blk> {vocab_size}\n")

    mel = model.preprocessor.featurizer[0]
    np.savez(
        directory / "mel.npz",
        window=mel.spectrogram.window.numpy(),
        filterbank=mel.mel_scale.fb.numpy(),
    )

    with model.encoder.onnx_export_mode():
        onnx_converter(
            model_name="encoder",
            out_dir=str(directory),
            module=EncoderWrapper(model),
            inputs=(
                torch.randn(2, model.encoder.feat_in, 96),
                torch.tensor([96, 71], dtype=torch.int64),
                torch.zeros(1, language_slots),
            ),
            input_names=["audio_signal", "length", LANGUAGE_INPUT],
            output_names=["encoded", "encoded_len"],
            dynamic_axes={
                "audio_signal": {0: "batch_size", 2: "seq_len"},
                "length": {0: "batch_size"},
                "encoded": {0: "batch_size", 2: "frames"},
                "encoded_len": {0: "batch_size"},
            },
        )

    label, hidden_h, hidden_c = decoder.input_example(batch_size=1)
    onnx_converter(
        model_name="decoder",
        out_dir=str(directory),
        module=DecoderWrapper(decoder),
        inputs=(
            label.to(torch.int32),
            torch.zeros(1, dtype=torch.int32),
            hidden_h,
            hidden_c,
        ),
        input_names=["x", "unused_x_len.1", "h.1", "c.1"],
        output_names=["dec", "unused_x_len", "h", "c"],
        dynamic_axes={},
    )
    onnx_converter(
        model_name="joiner",
        out_dir=str(directory),
        module=joiner,
        dynamic_axes=joiner.dynamic_axes(),
    )
    return {
        "vocab_size": str(vocab_size),
        "pred_rnn_layers": str(decoder.lstm.num_layers),
        "pred_hidden": str(decoder.pred_hidden),
        "normalize_type": "",
        "subsampling_factor": str(model.encoder.subsampling_factor),
        "model_type": "EncDecRNNTBPEModel",
        "version": "4",
        "model_author": "https://github.com/salute-developers/GigaAM",
        "license": "https://huggingface.co/ai-sage/GigaAM-Multilingual-v2/blob/c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8/LICENSE",
        "language": "Multilingual",
        "comment": "GigaAM Multilingual-v2 E2E",
        "is_giga_am": "1",
        "feat_dim": str(model.encoder.feat_in),
    }


def language_initializer(index, slots):
    vector = [0.0] * slots
    vector[index] = 1.0
    return onnx.helper.make_tensor(LANGUAGE_INPUT, onnx.TensorProto.FLOAT, [1, slots], vector)


def write_package(source, encoder, output, metadata, hints, slots):
    output.mkdir()
    for name in ("decoder.onnx", "joiner.onnx", "tokens.txt", "mel.npz", "tokenizer.model"):
        shutil.copyfile(source / name, output / name)

    graph = onnx.load(encoder)
    onnx.helper.set_model_props(graph, {**metadata, "language_hint": "auto"})
    # ORT excludes overridable initializers from its regular input list. Stock
    # Sherpa supplies only audio_signal and length and uses this inline default.
    graph.graph.initializer.append(language_initializer(0, slots))
    auto = output / "encoder.onnx"
    onnx.save_model(
        graph,
        auto,
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=ENCODER_DATA,
        size_threshold=1024,
    )
    del graph
    onnx.checker.check_model(str(auto))

    # Reload only the graph so writing additional defaults keeps all encoder
    # weights shared and referenced by a path relative to the encoder files.
    graph = onnx.load(auto, load_external_data=False)
    default = next(
        tensor for tensor in graph.graph.initializer if tensor.name == LANGUAGE_INPUT
    )
    for language, index in hints.items():
        default.CopyFrom(language_initializer(index, slots))
        onnx.helper.set_model_props(graph, {**metadata, "language_hint": language})
        path = output / f"encoder.{language}.onnx"
        onnx.save_model(graph, path)
        onnx.checker.check_model(str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path, help="Local HF checkpoint")
    parser.add_argument(
        "--output-dir", required=True, type=Path, help="New directory for FP32 and INT8 packages"
    )
    parser.add_argument(
        "--language",
        action="append",
        default=[],
        metavar="CODE",
        help="Add an encoder variant with this default hint; repeat for more languages",
    )
    parser.add_argument("--int8", action="store_true", help="Also export an INT8 encoder")
    args = parser.parse_args()
    source = args.model_dir.resolve()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error("--output-dir must be a new directory")
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))["cfg"]
    conditioning = config["language_conditioning"]
    languages = {code: index for index, code in enumerate(conditioning["languages"], 1)}
    hints = {}
    for language in args.language:
        if language == "auto":
            continue
        if language not in languages:
            parser.error(f"unknown language {language!r}; choose from auto, {', '.join(languages)}")
        hints[language] = languages[language]

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        temp = Path(temp)
        package = temp / "package"
        package.mkdir()
        model = load_model(source, config)
        slots = conditioning["num_slots"]
        shutil.copyfile(source / "e2e_tokenizer.model", temp / "tokenizer.model")
        metadata = export_graphs(model, temp, slots)
        del model
        write_package(temp, temp / "encoder.onnx", package / "fp32", metadata, hints, slots)

        if args.int8:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            quantized = temp / "encoder.quantized.onnx"
            quantize_dynamic(
                temp / "encoder.onnx",
                quantized,
                op_types_to_quantize=["MatMul"],
                per_channel=True,
                weight_type=QuantType.QInt8,
                use_external_data_format=True,
            )
            write_package(temp, quantized, package / "int8", metadata, hints, slots)

        for directory in (package, *package.iterdir()):
            shutil.copyfile(source / "LICENSE", directory / "LICENSE")
            apache = source / "LICENSE-APACHE-2.0"
            if apache.is_file():
                shutil.copyfile(apache, directory / apache.name)
            (directory / "NOTICE").write_text(MODEL_NOTICE, encoding="utf-8")
        package.rename(output)
    print(f"Saved encoder, decoder, joiner and tokens to {output}")


if __name__ == "__main__":
    main()
