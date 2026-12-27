// This example decodes an audio file with Cohere Transcribe v2 Nano.
// Run ./run.sh to download the model, build, and run the example.
// Model documentation:
// https://k2-fsa.github.io/sherpa/onnx/cohere_transcribe/index.html
//
// v2 supports explicit language codes or "auto" for language detection, and
// transcript modes "verbatim" (default) and "clean". v1 requires an explicit
// language code and does not support transcript modes. UsePunct and
// UseInverseTextNormalization are supported only by v1; do not set them for v2.
package main

import (
	"log"
	"strings"

	sherpa "github.com/k2-fsa/sherpa-onnx-go/v2/sherpa_onnx"
)

func main() {
	log.SetFlags(log.LstdFlags | log.Lmicroseconds)

	config := sherpa.OfflineRecognizerConfig{}

	config.ModelConfig.CohereTranscribe.Encoder = "./sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-encoder.int8.onnx"
	config.ModelConfig.CohereTranscribe.Decoder = "./sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-decoder.int8.onnx"
	config.ModelConfig.Tokens = "./sherpa-onnx-cohere-transcribe-2.0-nano-int8/tokens.txt"

	waveFilename := "./sherpa-onnx-cohere-transcribe-2.0-nano-int8/test_wavs/en_us-1671__row_000110.wav"

	wave := sherpa.ReadWave(waveFilename)
	if wave == nil {
		log.Fatalf("Failed to read %v", waveFilename)
	}

	log.Println("Initializing recognizer (may take several seconds)")
	recognizer := sherpa.NewOfflineRecognizer(&config)
	log.Println("Recognizer created!")
	defer sherpa.DeleteOfflineRecognizer(recognizer)

	log.Println("Start decoding!")
	stream := sherpa.NewOfflineStream(recognizer)
	defer sherpa.DeleteOfflineStream(stream)

	stream.SetOption("language", "en")
	// For v2, replace "en" above with "auto" to detect the spoken language:
	// stream.SetOption("language", "auto")
	// v1 requires an explicit language code such as "en" or "zh".

	// For v2, uncomment this line to remove fillers and repetitions.
	// The default mode is "verbatim", preserving fillers and repetitions.
	// stream.SetOption("transcript_mode", "clean")

	stream.AcceptWaveform(wave.SampleRate, wave.Samples)

	recognizer.Decode(stream)
	log.Println("Decoding done!")
	result := stream.GetResult()

	log.Println("Text: " + strings.ToLower(result.Text))
}
