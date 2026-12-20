#!/usr/bin/env python3

"""Translate one text into several languages with the Python API.

Edit ``create_translator()`` to select the model and ``main()`` to select the
languages. Download and extract the example model with:

  .. code-block:: bash

      wget https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
      tar xvf sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
      python3 ./python-api-examples/offline-machine-translation.py

The archive contains external weights when required; keep all extracted files
in the model directory. Visit
https://github.com/k2-fsa/sherpa-onnx/releases/tag/mt-models for other
published machine translation models.
"""

from pathlib import Path
import sys
import time

import sherpa_onnx


def create_translator():
    """Create and validate a machine translation model."""
    model_dir = Path("sherpa-onnx-voxnexus-mt-0.6b-int4")
    encoder = model_dir / "encoder.onnx"
    decoder = model_dir / "decoder.onnx"
    tokenizer = model_dir / "tokenizer.json"

    for path in (encoder, decoder, tokenizer):
        if not path.is_file():
            raise FileNotFoundError(f"Model file does not exist: {path}")

    model_config = sherpa_onnx.OfflineMachineTranslationModelConfig(
        voxnexus=sherpa_onnx.OfflineMachineTranslationVoxNexusModelConfig(
            encoder=str(encoder),
            decoder=str(decoder),
            tokenizer=str(tokenizer),
        ),
        num_threads=1,
    )
    config = sherpa_onnx.OfflineMachineTranslationConfig(
        model=model_config,
        source_language="en",
        target_language="zh",
    )

    print("Validating machine translation configuration...", flush=True)
    if not config.validate():
        raise RuntimeError(f"Invalid machine translation config: {config}")

    print("Loading machine translation model...", flush=True)
    start = time.perf_counter()
    translator = sherpa_onnx.OfflineMachineTranslation(config)
    elapsed = time.perf_counter() - start
    print(f"Model loaded in {elapsed:.3f} s", flush=True)

    return translator


def translate(translator, stream, source_text, source_language, target_language):
    """Translate ``source_text`` with a reusable stream."""
    stream.set_source_text(source_text)
    stream.set_option("source_language", source_language)
    stream.set_option("target_language", target_language)

    def report_progress(chunk, progress):
        print(
            f"  Progress: {progress:.0%}; "
            f"{chunk.input_tokens} input tokens; "
            f"{chunk.generated_tokens} generated tokens",
            file=sys.stderr,
        )
        return True

    start = time.perf_counter()
    result = translator.translate_stream(stream, callback=report_progress)
    elapsed = time.perf_counter() - start

    print(f"\n{source_language} -> {target_language}")

    source_bytes = source_text.encode("utf-8")
    for chunk in result.chunks:
        source_chunk = source_bytes[chunk.source_begin : chunk.source_end].decode(
            "utf-8"
        )
        print(f"Source chunk: {source_chunk}")
        print(f"Target chunk: {chunk.text}")

    print(f"Complete: {result.complete}")
    print(f"Input tokens: {result.input_tokens}")
    print(f"Generated tokens: {result.generated_tokens}")
    print(f"Translation time: {elapsed:.3f} s")
    if elapsed > 0:
        print(
            "Input/output tokens per second: "
            f"{result.input_tokens / elapsed:.2f} / "
            f"{result.generated_tokens / elapsed:.2f}"
        )

    if result.error:
        print(f"Translation error: {result.error}", file=sys.stderr)

    return result


def main():
    source_language = "en"
    target_languages = ["zh", "de", "fr", "ja"]
    source_text = " ".join(
        r"""
        Most of us take life for granted. We know that one day we must die, but
        usually we picture that day as far in the future. When we are in buoyant
        health, death is all but unimaginable. We seldom think of it. The days
        stretch out in an endless vista. So we go about our petty tasks, hardly
        aware of our listless attitude toward life.
        """.split()
    )

    try:
        translator = create_translator()
    except (FileNotFoundError, RuntimeError) as e:
        print(e, file=sys.stderr)
        return 1

    stream = translator.create_stream()
    results = []
    for target_language in target_languages:
        results.append(
            translate(
                translator,
                stream,
                source_text,
                source_language,
                target_language,
            )
        )

    return 0 if all(result.complete for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
