#!/usr/bin/env python3
import os

import gigaam
import onnx
import torch
from gigaam.utils import onnx_converter
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import Tensor

"""
GigaAM-v4 RNNT has two heads on top of one Zapformer encoder:
  - e2e: text with punctuation and capitalization (Russian and English)
  - raw: lowercase text without punctuation
This script exports the e2e head.

The preprocessor is the same as in v3:
{'_target_': 'gigaam.preprocess.FeatureExtractor', 'sample_rate': 16000,
'features': 64, 'win_length': 320, 'hop_length': 160, 'n_fft': 320,
'mel_scale': 'htk', 'mel_norm': None, 'center': False, 'lowfreq': 0, 'highfreq': 8000}

{'in_channels': 64, 'frontend_channels': '16,32,64', 'downsampling_factor': '1,2,1',
'encoder_dim': '768,1024,768', 'num_encoder_layers': '4,11,4',
'query_head_dim': '32,32,32', 'value_head_dim': '32,32,32', 'num_heads': '12,16,12',
'feedforward_multiple': '4,4,4', 'conv_params': '5,0,5', 'activation': 'SiLU',
'causal_frontend': True, 'chunk_size': [-1, 4, 8, 16],
'window_size': [[-1, -1], [32, 0], [32, 0], [32, 0]],
'_target_': 'gigaam.encoder.ZapformerEncoder', 'dual_mode': True, 'flash_attn': False}

{'_target_': 'gigaam.decoder.RNNTHead',
'decoder': {'pred_hidden': 320, 'num_classes': 1025, 'pred_rnn_layers': 1},
'joint': {'enc_hidden': 768, 'pred_hidden': 320, 'joint_hidden': 320, 'num_classes': 1025}}
"""


def add_meta_data(filename: str, meta_data: dict[str, str]):
    """Add meta data to an ONNX model. It is changed in-place.

    Args:
      filename:
        Filename of the ONNX model to be changed.
      meta_data:
        Key-value pairs.
    """
    model = onnx.load(filename)
    while len(model.metadata_props):
        model.metadata_props.pop()

    for key, value in meta_data.items():
        meta = model.metadata_props.add()
        meta.key = key
        meta.value = str(value)

    onnx.save(model, filename)


class EncoderWrapper(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, audio_signal: Tensor, length: Tensor):
        # Full-context (offline) mode of the dual-mode Zapformer encoder
        out, out_len = self.m.encoder(audio_signal, length)

        return out, out_len.to(torch.int64)

    def to_onnx(self, dir_path: str = "."):
        audio_signal = torch.randn(2, self.m.encoder.feat_in, 300)
        length = torch.tensor([300, 211], dtype=torch.int64)

        with self.m.encoder.onnx_export_mode():
            onnx_converter(
                model_name=f"{self.m.cfg.model_name}_encoder",
                out_dir=dir_path,
                module=self,
                inputs=(audio_signal, length),
                input_names=["audio_signal", "length"],
                output_names=["encoded", "encoded_len"],
                dynamic_axes={
                    "audio_signal": {0: "batch_size", 2: "seq_len"},
                    "length": {0: "batch_size"},
                    "encoded": {0: "batch_size", 2: "frames"},
                    "encoded_len": {0: "batch_size"},
                },
            )


class DecoderWrapper(torch.nn.Module):
    def __init__(self, m, head):
        super().__init__()
        self.m = m
        self.head = head

    def forward(self, x: Tensor, unused_x_len: Tensor, h: Tensor, c: Tensor):
        emb = self.head.decoder.embed(x)
        g, (h, c) = self.head.decoder.lstm(emb.transpose(0, 1), (h, c))
        return g.permute(1, 2, 0), unused_x_len + 1, h, c

    def to_onnx(self, dir_path: str = "."):
        label, hidden_h, hidden_c = self.head.decoder.input_example(batch_size=1)
        label = label.to(torch.int32)
        label_len = torch.zeros(1, dtype=torch.int32)

        onnx_converter(
            model_name=f"{self.m.cfg.model_name}_decoder",
            out_dir=dir_path,
            module=self,
            dynamic_axes={},
            inputs=(label, label_len, hidden_h, hidden_c),
            input_names=["x", "unused_x_len.1", "h.1", "c.1"],
            output_names=["dec", "unused_x_len", "h", "c"],
        )


def main() -> None:
    model_name = "v4_rnnt"
    model = gigaam.load_model(model_name, fp16_encoder=False, device="cpu")
    model = model.float().eval()
    assert model.language_embedding is None

    head = model.heads["e2e"]
    num_classes = head.decoder.embed.num_embeddings

    # <blk> is the last token
    sp = model.decodings["e2e"].tokenizer.model
    assert sp.vocab_size() + 1 == num_classes, (sp.vocab_size(), num_classes)
    with open("./tokens.txt", "w", encoding="utf-8") as f:
        for i in range(sp.vocab_size()):
            f.write(f"{sp.id_to_piece(i)} {i}\n")

        f.write(f"<blk> {i+1}\n")
        print("Saved to tokens.txt")

    EncoderWrapper(model).to_onnx(".")
    DecoderWrapper(model, head).to_onnx(".")

    onnx_converter(
        model_name=f"{model_name}_joint",
        out_dir=".",
        module=head.joint,
        dynamic_axes=head.joint.dynamic_axes(),
    )
    meta_data = {
        # vocab_size does not include the blank
        # we will increase vocab_size by 1 in the c++ code
        "vocab_size": num_classes - 1,
        "pred_rnn_layers": head.decoder.lstm.num_layers,
        "pred_hidden": head.decoder.pred_hidden,
        "normalize_type": "",
        "subsampling_factor": 4,
        "model_type": "EncDecRNNTBPEModel",
        "version": "4",
        "model_author": "https://github.com/salute-developers/GigaAM",
        "license": "https://github.com/salute-developers/GigaAM/blob/main/LICENSE",
        "language": "Russian, English",
        "comment": "v4 e2e",
        "is_giga_am": 1,
    }

    add_meta_data(f"./{model_name}_encoder.onnx", meta_data)
    quantize_dynamic(
        model_input=f"./{model_name}_encoder.onnx",
        model_output="./encoder.int8.onnx",
        weight_type=QuantType.QUInt8,
    )
    os.rename(f"./{model_name}_decoder.onnx", "decoder.onnx")
    os.rename(f"./{model_name}_joint.onnx", "joiner.onnx")
    os.remove(f"./{model_name}_encoder.onnx")


if __name__ == "__main__":
    main()
