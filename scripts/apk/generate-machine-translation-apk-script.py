#!/usr/bin/env python3

from dataclasses import dataclass
from pathlib import Path
from typing import List

import jinja2


@dataclass
class TranslationModel:
    model_id: str
    model_dir: str
    archive: str
    apk_name: str


def get_models() -> List[TranslationModel]:
    return [
        TranslationModel(
            model_id="voxnexus-mt-0.6b-int4",
            model_dir="sherpa-onnx-voxnexus-mt-0.6b-int4",
            archive="sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2",
            apk_name="sherpa-onnx-voxnexus-mt-0.6b-int4",
        ),
    ]


def main():
    script_dir = Path(__file__).parent
    template_path = script_dir / "build-apk-machine-translation.sh.in"
    output_path = script_dir / "build-apk-machine-translation.sh"
    environment = jinja2.Environment()
    template = environment.from_string(template_path.read_text())
    output_path.write_text(template.render(model_list=get_models()))


if __name__ == "__main__":
    main()
