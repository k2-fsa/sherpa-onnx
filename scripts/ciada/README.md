# Ciada for sherpa-onnx-fa

[Ciada](https://github.com/moglearn/ciada) is a neural forced aligner. It is an
alternative to the [MFA models](../mfa/README.md) in the forced-alignment
support of [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). You select it
with `--model-type=ciada`. Its license is Apache 2.0.

There is one model for all languages. The phones in the lexicon are IPA. The
model reads them by their features (place, manner, voicing, ...), so there is no
fixed phone set, and a lexicon for a new language needs no training.

## Get the model

```bash
wget https://github.com/moglearn/ciada/releases/download/v0.3.1/ciada-v0.3.1.tar.bz2
tar xvf ciada-v0.3.1.tar.bz2
```

[run.sh](./run.sh) makes this file from the Python package `ciada`.

| File | What it does | Size |
|---|---|---|
| `speech.onnx` | zipformer CTC model with IPA units | 9.8 MB |
| `listen.onnx` | describes every step of 5 ms | 2.4 MB |
| `pairs.onnx` | scores the changes between the phones of the lexicon. Its metadata contains the phone features | 1.1 MB |

## Usage

The phones in the lexicon are IPA. The English lexicons in the MFA packages work
as they are. [english-mfa-v3.1.0](https://github.com/k2-fsa/sherpa-onnx/releases/tag/fa-models)
also has the recording that is used here:

```bash
sherpa-onnx-fa \
  --model-type=ciada \
  --model-dir=./ciada-v0.3.1 \
  --lexicon=./english-mfa-v3.1.0/lexicon.txt \
  --wav=./english-mfa-v3.1.0/en.wav \
  --text="ask not what your country can do for you, ask what you can do for your country." \
  --out=./en.TextGrid
```

[forced-alignment-ciada.py](../../python-api-examples/forced-alignment-ciada.py)
does the same with the Python API.

For other languages, use any lexicon in the same format, e.g.,

```
petit p ə t i
déjeuner d e ʒ œ n e
déjeuner d e ʒ œ n e ʁ
```

A word may have several lines. The aligner picks the one that is said in the
recording. The first line is the usual pronunciation, and another one must fit
the recording clearly better.

A word that is not in the lexicon still gets a time. Its phones are the ones
that the speech model hears between its neighbors.

Text in Chinese or Japanese can be split into words of the lexicon with spaces.
Otherwise it is cut into characters.

## What is not supported

The Python package can do these things, and the C++ code cannot yet:

  - Recordings of more than 12 minutes, or a bit less if the speech is very fast.
    You get an error. Please cut them at a pause. The memory grows with the
    length: 0.4 GB for 1 minute, 1.1 GB for 6 minutes, 2 GB for 10 minutes.
  - Speech that is not in the text. All of the text is aligned to all of the
    recording, so other speech moves the words next to it, and half a minute of
    it can move many. Please cut it out first.
  - Removing the echo of a room before the alignment.
  - Languages whose script leaves vowels out, e.g., Arabic and Hebrew. A lexicon
    with the vowels in it works.
