#!/usr/bin/env python3

import argparse
import json
import sys
import wave
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import sherpa_onnx

DEFAULT_TAIL_PADDING = 0.66
INT32_MAX = np.iinfo(np.int32).max


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run without arguments for the WenetSpeech inline keyword demo. "
            "With arguments, print one JSON array for all input files. "
            "Each detection's start and end are the first and last token "
            "timestamps in seconds, relative to the start of that file."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=r"""
Download a model from https://github.com/k2-fsa/sherpa-onnx/releases/tag/kws-models

wget https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2
tar xvf sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2
model=./sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01

python3 ./python-api-examples/keyword-spotter.py \
  --tokens="$model/tokens.txt" \
  --encoder="$model/encoder-epoch-12-avg-2-chunk-16-left-64.onnx" \
  --decoder="$model/decoder-epoch-12-avg-2-chunk-16-left-64.onnx" \
  --joiner="$model/joiner-epoch-12-avg-2-chunk-16-left-64.onnx" \
  --keywords-file="$model/test_wavs/test_keywords.txt" \
  --tail-padding=1.0 \
  --output=results.json \
  "$model/test_wavs/3.wav" "$model/test_wavs/4.wav"
""",
    )
    parser.add_argument("--tokens", required=True, help="Path to tokens.txt")
    parser.add_argument("--encoder", required=True, help="Transducer encoder model")
    parser.add_argument("--decoder", required=True, help="Transducer decoder model")
    parser.add_argument("--joiner", required=True, help="Transducer joiner model")
    parser.add_argument(
        "--keywords-file", required=True, help="One tokenized keyword per line"
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=2,
        help="Number of CPU threads (default %(default)s)",
    )
    parser.add_argument(
        "--keywords-score",
        type=float,
        default=1.0,
        help="Per-token boost (default %(default)s)",
    )
    parser.add_argument(
        "--keywords-threshold",
        type=float,
        default=0.25,
        help="Minimum mean token probability (default %(default)s)",
    )
    parser.add_argument(
        "--num-trailing-blanks",
        type=int,
        metavar="N",
        default=1,
        help="Require more than N consecutive blank frames after the keyword "
        "(default N=%(default)s). Larger values delay detection.",
    )
    parser.add_argument(
        "--tail-padding",
        type=float,
        metavar="SECONDS",
        default=DEFAULT_TAIL_PADDING,
        help="Append silence to each file (default %(default)s seconds). "
        "Use 0 to disable padding. A keyword at the end may need extra silence "
        "to complete the final encoder chunk and satisfy --num-trailing-blanks.",
    )
    parser.add_argument(
        "--audio-list",
        type=Path,
        help="UTF-8 list of WAV paths, relative to the list file. Blank lines "
        "and lines starting with # are ignored. Listed files are processed first.",
    )
    parser.add_argument(
        "--output", type=Path, help="Also write the JSON results to this file"
    )
    parser.add_argument("sound_files", nargs="*", help="Mono 16-bit PCM WAV files")
    return parser


def read_wave(wave_filename: str) -> Tuple[np.ndarray, int]:
    """Read mono 16-bit PCM samples as normalized floats and the sample rate."""
    with wave.open(wave_filename) as f:
        if f.getnchannels() != 1 or f.getsampwidth() != 2:
            raise ValueError(f"Expected a mono 16-bit WAV file, got '{wave_filename}'")
        samples = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
        return samples.astype(np.float32) / 32768, f.getframerate()


def read_audio_list(filename: Path) -> List[str]:
    """Resolve relative WAV paths against the list's directory."""
    base_dir = filename.resolve().parent
    files = []
    with filename.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                files.append(str(base_dir / line))
    return files


def process_file(
    kws: sherpa_onnx.KeywordSpotter,
    wave_filename: str,
    keywords: Optional[str] = None,
    tail_padding: float = DEFAULT_TAIL_PADDING,
) -> List[dict]:
    """Collect all detections for a recording, including those in the last chunk.

    Args:
        kws: A spotter reused across recordings.
        wave_filename: Path to a mono 16-bit PCM WAV file.
        keywords: Optional slash-separated extra keywords for this stream.
        tail_padding: Seconds of silence to append before finishing input.

    Returns:
        Detections in order with the keyword, tokens, and first and last token
        timestamps in seconds from the beginning of the recording.
    """
    samples, sample_rate = read_wave(wave_filename)
    # accept_waveform takes a signed 32-bit sample count per call.
    if tail_padding > INT32_MAX / sample_rate:
        raise ValueError(
            f"--tail-padding is too large for '{wave_filename}' at {sample_rate} Hz"
        )
    padding_samples = int(tail_padding * sample_rate)

    s = kws.create_stream(keywords)
    s.accept_waveform(sample_rate, samples)
    if padding_samples:
        s.accept_waveform(sample_rate, np.zeros(padding_samples, dtype=np.float32))
    s.input_finished()

    detections = []
    while kws.is_ready(s):
        kws.decode_stream(s)
        # The final chunk can contain more than one detection.
        while True:
            keyword = kws.get_result(s)
            if not keyword:
                break
            timestamps = kws.timestamps(s)
            if not timestamps:
                raise ValueError(
                    "No token timestamps returned. Check the sherpa-onnx version."
                )
            detections.append(
                {
                    "keyword": keyword,
                    "start": round(timestamps[0], 3),
                    "end": round(timestamps[-1], 3),
                    "tokens": kws.tokens(s),
                }
            )
            kws.reset_stream(s)
    return detections


def run_demo():
    model = "./sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01"
    kws = sherpa_onnx.KeywordSpotter(
        tokens=f"{model}/tokens.txt",
        encoder=f"{model}/encoder-epoch-12-avg-2-chunk-16-left-64.onnx",
        decoder=f"{model}/decoder-epoch-12-avg-2-chunk-16-left-64.onnx",
        joiner=f"{model}/joiner-epoch-12-avg-2-chunk-16-left-64.onnx",
        keywords_file=f"{model}/test_wavs/test_keywords.txt",
    )
    for title, keywords in [
        ("Use pre-defined keywords", None),
        ("Use pre-defined keywords + add a new keyword", "y ǎn y uán @演员"),
        (
            "Use pre-defined keywords + add 2 new keywords",
            "y ǎn y uán @演员/zh ī m íng @知名",
        ),
    ]:
        print(f"----------{title}----------")
        for hit in process_file(kws, f"{model}/test_wavs/3.wav", keywords):
            print(f"Detected {hit['keyword']}")


def main():
    if len(sys.argv) == 1:
        run_demo()
        return

    parser = get_parser()
    args = parser.parse_args()
    if args.num_threads <= 0:
        parser.error("--num-threads must be positive")
    if not 0 <= args.num_trailing_blanks <= INT32_MAX:
        parser.error(f"--num-trailing-blanks must be between 0 and {INT32_MAX}")
    if not np.isfinite(args.tail_padding) or args.tail_padding < 0:
        parser.error("--tail-padding must be finite and nonnegative")

    try:
        files = read_audio_list(args.audio_list) if args.audio_list else []
        files.extend(args.sound_files)
        if not files:
            parser.error("Supply at least one WAV file or a nonempty --audio-list")

        inputs = [
            args.tokens,
            args.encoder,
            args.decoder,
            args.joiner,
            args.keywords_file,
            *files,
        ]
        if args.audio_list:
            inputs.append(args.audio_list)
        check_output = args.output and args.output.exists()
        for path in inputs:
            if not Path(path).is_file():
                parser.error(f"File '{path}' does not exist")
            if check_output and args.output.samefile(path):
                parser.error(f"--output would overwrite input '{path}'")

        kws = sherpa_onnx.KeywordSpotter(
            tokens=args.tokens,
            encoder=args.encoder,
            decoder=args.decoder,
            joiner=args.joiner,
            keywords_file=args.keywords_file,
            num_threads=args.num_threads,
            keywords_score=args.keywords_score,
            keywords_threshold=args.keywords_threshold,
            num_trailing_blanks=args.num_trailing_blanks,
        )
        results = [
            {
                "file": f,
                "keywords": process_file(kws, f, tail_padding=args.tail_padding),
            }
            for f in files
        ]
        output = json.dumps(results, ensure_ascii=False, indent=2)
        print(output)
        if args.output:
            args.output.write_text(output + "\n", encoding="utf-8")
            print(f"Results saved to {args.output}", file=sys.stderr)
    except (OSError, ValueError, wave.Error, EOFError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
