# Copyright (c)  2023  Xiaomi Corporation
import re

from pathlib import Path
from typing import List, Optional, Union


def text2token(
    texts: List[str],
    tokens: str,
    tokens_type: str = "cjkchar",
    bpe_model: Optional[str] = None,
    lexicon: Optional[str] = None,
    output_ids: bool = False,
) -> List[List[Union[str, int]]]:
    """
    Encode the given texts (a list of string) to a list of a list of tokens.

    Args:
      texts:
        The given contexts list (a list of string).
      tokens:
        The path of the tokens.txt.
      tokens_type:
        The valid values are cjkchar, bpe, cjkchar+bpe, fpinyin, ppinyin, phone+ppinyin.
        fpinyin means full pinyin, each cjkchar has a pinyin(with tone).
        ppinyin means partial pinyin, it splits pinyin into initial and final,
        phone means English phonemes in CMU dictionary format.
      bpe_model:
        The path of the bpe model. Only required when tokens_type is bpe or
        cjkchar+bpe.
      lexicon:
        The path of the lexicon.txt. Only required when tokens_type is phone+ppinyin.
      output_ids:
        True to output token ids otherwise tokens.
    Returns:
      Return the encoded texts, it is a list of a list of token ids if output_ids
      is True, or it is a list of list of tokens.
    """
    encoded_texts = _text2token(
        texts,
        tokens=tokens,
        tokens_type=tokens_type,
        bpe_model=bpe_model,
        lexicon=lexicon,
        output_ids=output_ids,
    )
    return [text for text in encoded_texts if text is not None]


def _text2token(
    texts: List[str],
    tokens: str,
    tokens_type: str = "cjkchar",
    bpe_model: Optional[str] = None,
    lexicon: Optional[str] = None,
    output_ids: bool = False,
) -> List[Optional[List[Union[str, int]]]]:
    """
    Same as :func:`text2token`, except that a text that cannot be encoded
    is represented by None instead of being dropped, so the i-th entry of the
    returned list always corresponds to texts[i].
    """
    try:
        import sentencepiece as spm
    except ImportError:
        print("Please run")
        print("  pip install sentencepiece")
        print("before you continue")
        raise

    try:
        from pypinyin import pinyin
        from pypinyin.contrib.tone_convert import to_initials, to_finals_tone
    except ImportError:
        print("Please run")
        print("  pip install pypinyin")
        print("before you continue")
        raise

    assert Path(tokens).is_file(), f"File not exists, {tokens}"
    tokens_table = {}
    with open(tokens, "r", encoding="utf-8") as f:
        for line in f:
            toks = line.strip().split()
            # As in SymbolTable, splitting a literal space leaves only its ID.
            if len(toks) == 1 and toks[0].isdigit():
                toks.insert(0, " ")
            assert len(toks) == 2, len(toks)
            assert toks[0] not in tokens_table, f"Duplicate token: {toks} "
            tokens_table[toks[0]] = int(toks[1])

    if "bpe" in tokens_type:
        assert Path(bpe_model).is_file(), f"File not exists, {bpe_model}"
        sp = spm.SentencePieceProcessor()
        sp.load(bpe_model)

    phone_table = {}
    if tokens_type == "phone+ppinyin":
        assert (
            lexicon and Path(lexicon).is_file()
        ), f"File not exists, {lexicon}"
        with open(lexicon, "r", encoding="utf-8") as f:
            for line in f:
                toks = line.strip().split()
                assert len(toks) >= 2, len(toks)
                word = toks[0]
                phones = toks[1:]
                phone_table[word] = phones

    texts_list: List[Optional[List[str]]] = []

    def to_pinyin(txt: str, out_type: str) -> List[str]:
        assert out_type in ["ppinyin", "fpinyin"], f"given {out_type}"
        py = [x[0] for x in pinyin(txt)]
        if "ppinyin" == out_type:
            res = []
            for x in py:
                initial = to_initials(x, strict=False)
                final = to_finals_tone(x, strict=False)
                if initial == "" and final == "":
                    res.append(x)
                else:
                    if initial:
                        res.append(initial)
                    if final:
                        res.append(final)
            return res
        else:
            return py

    if tokens_type == "cjkchar":
        texts_list = [list("".join(text.split())) for text in texts]
    elif tokens_type == "bpe":
        texts_list = sp.encode(texts, out_type=str)
    elif tokens_type == "ppinyin" or tokens_type == "fpinyin":
        for txt in texts:
            texts_list.append(to_pinyin(txt, tokens_type))
    elif tokens_type == "phone+ppinyin":
        # CJK(China Japan Korea) unicode range is [U+4E00, U+9FFF], ref:
        # https://en.wikipedia.org/wiki/CJK_Unified_Ideographs_(Unicode_block)
        pattern = re.compile(r"^[\u4e00-\u9fff]+$")
        for text in texts:
            words = text.strip().split()
            text_list = []
            skip_text = False
            for w in words:
                if w in phone_table:
                    text_list += phone_table[w]
                else:
                    if pattern.fullmatch(w) is None:
                        print(
                            f"Word {w} not in lexicon and it is not a CJK character, "
                            f"skipping text: {text}."
                        )
                        skip_text = True
                        break
                    else:
                        text_list += to_pinyin(w, "ppinyin")
            texts_list.append(None if skip_text else text_list)
    else:
        assert (
            tokens_type == "cjkchar+bpe"
        ), f"Supported tokens_type are cjkchar, bpe, cjkchar+bpe, ppinyin, fpinyin, phone+ppinyin given {tokens_type}"

        # CJK(China Japan Korea) unicode range is [U+4E00, U+9FFF], ref:
        # https://en.wikipedia.org/wiki/CJK_Unified_Ideographs_(Unicode_block)
        pattern = re.compile(r"([\u4e00-\u9fff])")
        for text in texts:
            # Example:
            #   txt   = "你好 ITS'S OKAY 的"
            #   chars = ["你", "好", " ITS'S OKAY ", "的"]
            chars = pattern.split(text)
            mix_chars = [w for w in chars if len(w.strip()) > 0]
            text_list = []
            for ch_or_w in mix_chars:
                # ch_or_w is a single CJK character(i.e., "你"), do nothing.
                if pattern.fullmatch(ch_or_w) is not None:
                    text_list.append(ch_or_w)
                # ch_or_w contains non-CJK characters(i.e., " IT'S OKAY "),
                # encode ch_or_w using bpe_model.
                else:
                    text_list += sp.encode_as_pieces(ch_or_w)
            texts_list.append(text_list)

    result: List[Optional[List[Union[int, str]]]] = []
    for text in texts_list:
        if text is None:
            result.append(None)
            continue
        text_list = []
        contain_oov = False
        for txt in text:
            if txt in tokens_table:
                text_list.append(tokens_table[txt] if output_ids else txt)
            else:
                print(
                    f"Can't find token {txt} in token table, check your "
                    f"tokens.txt see if {txt} in it. skipping text : {text}."
                )
                contain_oov = True
                break
        result.append(None if contain_oov else text_list)
    return result
