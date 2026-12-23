import sys
import types
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from click.testing import CliRunner

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "sherpa_onnx"


def test_oov_line_keeps_its_extra_info(tmp_path, monkeypatch):
    def load(name, path):
        spec = spec_from_file_location(name, path)
        module = module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    monkeypatch.setitem(sys.modules, "sentencepiece", types.ModuleType("sentencepiece"))
    pypinyin = types.ModuleType("pypinyin")
    pypinyin.pinyin = lambda text: []
    monkeypatch.setitem(sys.modules, "pypinyin", pypinyin)
    monkeypatch.setitem(
        sys.modules, "pypinyin.contrib", types.ModuleType("pypinyin.contrib")
    )
    tone_convert = types.ModuleType("pypinyin.contrib.tone_convert")
    tone_convert.to_initials = lambda x, strict=False: ""
    tone_convert.to_finals_tone = lambda x, strict=False: ""
    monkeypatch.setitem(sys.modules, "pypinyin.contrib.tone_convert", tone_convert)

    pkg = types.ModuleType("sherpa_onnx")
    pkg.__path__ = [str(PKG)]
    monkeypatch.setitem(sys.modules, "sherpa_onnx", pkg)
    utils = load("sherpa_onnx.utils", PKG / "utils.py")
    pkg.text2token = utils.text2token
    cli = load("sherpa_onnx.cli", PKG / "cli.py")

    tokens = tmp_path / "tokens.txt"
    tokens.write_text("你 1\n好 2\n", encoding="utf8")
    inp = tmp_path / "input.txt"
    inp.write_text("hello :1.0\n你好 :2.0\n", encoding="utf8")
    out = tmp_path / "output.txt"

    result = CliRunner().invoke(
        cli.cli,
        [
            "text2token",
            str(inp),
            str(out),
            "--tokens",
            str(tokens),
            "--tokens-type",
            "cjkchar",
        ],
    )
    assert result.exit_code == 0, result.output
    assert out.read_text(encoding="utf8") == "你 好 :2.0\n"
