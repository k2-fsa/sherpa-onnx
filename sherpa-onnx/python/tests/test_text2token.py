# sherpa-onnx/python/tests/test_text2token.py
#
# Copyright (c)  2023  Xiaomi Corporation
#
# To run this single test, use
#
#  ctest --verbose -R  test_text2token_py

import tempfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import sentencepiece  # noqa: F401
    has_sentencepiece = True
except ImportError:
    has_sentencepiece = False

try:
    from click.testing import CliRunner

    has_click = True
except ImportError:
    has_click = False

import sherpa_onnx

d = "/tmp/sherpa-test-data"
# Please refer to
# https://github.com/pkufool/sherpa-test-data
# to download test data for testing


@unittest.skipUnless(has_sentencepiece, "sentencepiece is not installed")
class TestText2Token(unittest.TestCase):
    def test_literal_space_in_token_table(self):
        # GigaAM CTC writes a literal space followed by the separator and ID.
        with TemporaryDirectory() as directory:
            tokens = Path(directory) / "tokens.txt"
            tokens.write_text("  0\nм 1\nи 2\nр 3\n<blk> 4\n", encoding="utf-8")
            self.assertEqual(
                sherpa_onnx.text2token(["мир"], str(tokens)), [["м", "и", "р"]]
            )
            self.assertEqual(
                sherpa_onnx.text2token(["мир"], str(tokens), output_ids=True),
                [[1, 2, 3]],
            )

    def test_invalid_single_field_token(self):
        with TemporaryDirectory() as directory:
            tokens = Path(directory) / "tokens.txt"
            tokens.write_text("invalid\nм 1\n", encoding="utf-8")
            with self.assertRaises(AssertionError):
                sherpa_onnx.text2token(["м"], str(tokens))

    def test_bpe(self):
        tokens = f"{d}/text2token/tokens_en.txt"
        bpe_model = f"{d}/text2token/bpe_en.model"

        if not Path(tokens).is_file() or not Path(bpe_model).is_file():
            print(
                f"No test data found, skipping test_bpe().\n"
                f"You can download the test data by: \n"
                f"git clone https://github.com/pkufool/sherpa-test-data.git /tmp/sherpa-test-data"
            )
            return

        texts = ["HELLO WORLD", "I LOVE YOU"]
        encoded_texts = sherpa_onnx.text2token(
            texts,
            tokens=tokens,
            tokens_type="bpe",
            bpe_model=bpe_model,
        )
        assert encoded_texts == [
            ["▁HE", "LL", "O", "▁WORLD"],
            ["▁I", "▁LOVE", "▁YOU"],
        ], encoded_texts

        encoded_ids = sherpa_onnx.text2token(
            texts,
            tokens=tokens,
            tokens_type="bpe",
            bpe_model=bpe_model,
            output_ids=True,
        )
        assert encoded_ids == [[22, 58, 24, 425], [19, 370, 47]], encoded_ids

    def test_cjkchar(self):
        tokens = f"{d}/text2token/tokens_cn.txt"

        if not Path(tokens).is_file():
            print(
                f"No test data found, skipping test_cjkchar().\n"
                f"You can download the test data by: \n"
                f"git clone https://github.com/pkufool/sherpa-test-data.git /tmp/sherpa-test-data"
            )
            return

        texts = ["世界人民大团结", "中国 VS 美国"]
        encoded_texts = sherpa_onnx.text2token(
            texts, tokens=tokens, tokens_type="cjkchar"
        )
        assert encoded_texts == [
            ["世", "界", "人", "民", "大", "团", "结"],
            ["中", "国", "V", "S", "美", "国"],
        ], encoded_texts
        encoded_ids = sherpa_onnx.text2token(
            texts,
            tokens=tokens,
            tokens_type="cjkchar",
            output_ids=True,
        )
        assert encoded_ids == [
            [379, 380, 72, 874, 93, 1251, 489],
            [262, 147, 3423, 2476, 21, 147],
        ], encoded_ids

    def test_cjkchar_bpe(self):
        tokens = f"{d}/text2token/tokens_mix.txt"
        bpe_model = f"{d}/text2token/bpe_mix.model"

        if not Path(tokens).is_file() or not Path(bpe_model).is_file():
            print(
                f"No test data found, skipping test_cjkchar_bpe().\n"
                f"You can download the test data by: \n"
                f"git clone https://github.com/pkufool/sherpa-test-data.git /tmp/sherpa-test-data"
            )
            return

        texts = ["世界人民 GOES TOGETHER", "中国 GOES WITH 美国"]
        encoded_texts = sherpa_onnx.text2token(
            texts,
            tokens=tokens,
            tokens_type="cjkchar+bpe",
            bpe_model=bpe_model,
        )
        assert encoded_texts == [
            ["世", "界", "人", "民", "▁GO", "ES", "▁TOGETHER"],
            ["中", "国", "▁GO", "ES", "▁WITH", "美", "国"],
        ], encoded_texts
        encoded_ids = sherpa_onnx.text2token(
            texts,
            tokens=tokens,
            tokens_type="cjkchar+bpe",
            bpe_model=bpe_model,
            output_ids=True,
        )
        assert encoded_ids == [
            [1368, 1392, 557, 680, 275, 178, 475],
            [685, 736, 275, 178, 179, 921, 736],
        ], encoded_ids

    def test_phone_ppinyin(self):
        tokens = f"{d}/text2token/tokens_phone_ppinyin.txt"
        lexicon = f"{d}/text2token/en.phone"

        if not Path(tokens).is_file() or not Path(lexicon).is_file():
            print(
                f"No test data found, skipping test_phone_ppinyin().\n"
                f"You can download the test data by: \n"
                f"git clone https://github.com/pkufool/sherpa-test-data.git /tmp/sherpa-test-data"
            )
            return

        texts = ["世界人民 GOES TOGETHER", "中国 GOES WITH 美国"]
        encoded_texts = sherpa_onnx.text2token(
            texts,
            tokens=tokens,
            tokens_type="phone+ppinyin",
            lexicon=lexicon,
        )
        assert encoded_texts == [
            [
                "sh",
                "ì",
                "j",
                "iè",
                "r",
                "én",
                "m",
                "ín",
                "G",
                "OW1",
                "Z",
                "T",
                "AH0",
                "G",
                "EH1",
                "DH",
                "ER0",
            ],
            [
                "zh",
                "ōng",
                "g",
                "uó",
                "G",
                "OW1",
                "Z",
                "W",
                "IH1",
                "DH",
                "m",
                "ěi",
                "g",
                "uó",
            ],
        ], encoded_texts

        encoded_ids = sherpa_onnx.text2token(
            texts,
            tokens=tokens,
            tokens_type="phone+ppinyin",
            lexicon=lexicon,
            output_ids=True,
        )
        assert encoded_ids == [
            [
                139,
                203,
                127,
                107,
                137,
                200,
                130,
                207,
                35,
                50,
                70,
                59,
                9,
                35,
                26,
                24,
                28,
            ],
            [182, 241, 87, 163, 35, 50, 70, 68, 38, 24, 130, 231, 87, 163],
        ], encoded_ids

    @unittest.skipUnless(has_click, "click is not installed")
    def test_cli_keeps_extra_info_of_each_line(self):
        from sherpa_onnx.cli import cli

        with tempfile.TemporaryDirectory() as tmp:
            tokens = Path(tmp) / "tokens.txt"
            tokens.write_text("你 1\n好 2\n世 3\n界 4\n", encoding="utf-8")

            # 再见 cannot be encoded with tokens.txt, so its line is skipped
            input_file = Path(tmp) / "input.txt"
            input_file.write_text(
                "你好 :2.0 #0.6 @你好\n再见 :3.0 @再见\n世界 #0.3 @世界\n",
                encoding="utf-8",
            )
            output_file = Path(tmp) / "output.txt"

            result = CliRunner().invoke(
                cli,
                [
                    "text2token",
                    "--tokens",
                    str(tokens),
                    "--tokens-type",
                    "cjkchar",
                    str(input_file),
                    str(output_file),
                ],
            )
            assert result.exit_code == 0, result.output

            lines = output_file.read_text(encoding="utf-8").splitlines()
            assert lines == [
                "你 好 :2.0 #0.6 @你好",
                "世 界 #0.3 @世界",
            ], lines


if __name__ == "__main__":
    unittest.main()
