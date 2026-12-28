#!/usr/bin/env python3
#
# Copyright (c)  2026  zengyw
#
"""Save one test recording and print its source for the model README."""

import io
import subprocess
import sys
import tarfile
from pathlib import Path

import soundfile as sf
import soxr

FLEURS = """
af_za am_et ar_eg as_in az_az be_by bg_bg bn_in bs_ba ckb_iq cs_cz da_dk
el_gr et_ee fa_ir fi_fi gu_in he_il hi_in hr_hr hu_hu hy_am id_id is_is
it_it ka_ge kk_kz km_kh kn_in ky_kg lo_la lt_lt lv_lv mk_mk ml_in mn_mn
mr_in ms_my my_mm nb_no nl_nl or_in pa_in pl_pl pt_br ro_ro ru_ru sk_sk
sl_si sr_rs sv_se ta_in te_in tg_tj th_th tr_tr uk_ua ur_pk uz_uz vi_vn
""".split()
LOCALES = {s.split("_")[0]: s for s in FLEURS}
BASE = "https://huggingface.co/datasets"


def source(language):
    if language == "si":
        return (
            f"{BASE}/keshan/multispeaker-tts-sinhala/resolve/"
            "d8458d504dd9f497ef5a009976c253c97e6270a0/data.tar.gz",
            "[Google and Path to Nirvana, OpenSLR 30](https://www.openslr.org/30/) "
            "([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/))",
        )

    lang = language.split("-")[0].split("_")[0]
    if language == "ku-Kurmanji":
        lang = "kmr"
    elif language == "no-Nynorsk":
        lang = "nn-NO"

    if lang in ("ba", "kmr", "nn-NO", "sq", "tk", "tt"):
        return (
            f"{BASE}/fsicoli/common_voice_17_0/resolve/"
            "8262c16bf297c87a9cd88c51997c4758ed7a8ba2/"
            f"audio/{lang}/test/{lang}_test_0.tar",
            "Mozilla Common Voice 17.0 ([CC0](https://creativecommons.org/publicdomain/zero/1.0/))",
        )

    lang = {"ku": "ckb", "no": "nb"}.get(lang, lang)
    return (
        f"{BASE}/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/"
        f"data/{LOCALES[lang]}/audio/test.tar.gz",
        "Google FLEURS ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))",
    )


def main():
    language, filename = sys.argv[1:]
    url, credit = source(language)
    # Only the first recording is needed from the pinned archive.
    data = subprocess.check_output(
        [
            "curl",
            "-fsSL",
            "--retry",
            "3",
            "--range",
            "0-1572863",
            "--max-filesize",
            "1572864",
            url,
        ]
    )
    with tarfile.open(fileobj=io.BytesIO(data), mode="r|*") as archive:
        entry = next(
            f for f in archive if f.isfile() and f.name.endswith((".wav", ".mp3"))
        )
        audio, rate = sf.read(
            io.BytesIO(archive.extractfile(entry).read()), dtype="float32"
        )

    if rate != 16000:
        audio = soxr.resample(audio, rate, 16000)
    sf.write(filename, audio, 16000, subtype="PCM_16")
    print(
        f"Test audio converted to 16 kHz PCM from [{Path(entry.name).name}]({url}), {credit}."
    )


if __name__ == "__main__":
    main()
