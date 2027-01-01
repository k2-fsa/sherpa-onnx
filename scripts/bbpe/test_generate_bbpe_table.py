import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).with_name("generate_bbpe_table.py")


def load_module():
    spec = importlib.util.spec_from_file_location("generate_bbpe_table", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_id2token_keeps_space_for_byte_32(tmp_path, monkeypatch):
    module = load_module()
    monkeypatch.chdir(tmp_path)
    module.main()

    text = (tmp_path / "bbpe.cc").read_text(encoding="utf-8")
    id2token = text.split("GetByteBpeTableId2Token()", 1)[1]

    assert id2token.count("{32,") == 1
    assert '{32, " "},' in id2token
    assert f'{{32, "{module.BPE_UNK}"}},' not in id2token
