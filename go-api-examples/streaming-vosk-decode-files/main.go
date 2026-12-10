package main

import (
	"fmt"
	"log"
	"time"

	sherpa "github.com/k2-fsa/sherpa-onnx-go/v2/sherpa_onnx"
)

func main() {
	modelDir := "./vosk-model-small-en-us-0.15-onnx-int8"
	waveFilename := modelDir + "/test_wavs/en.wav"
	wave := sherpa.ReadWave(waveFilename)
	if wave == nil {
		log.Fatalf("Failed to read %s", waveFilename)
	}

	config := sherpa.OnlineRecognizerConfig{
		ModelConfig: sherpa.OnlineModelConfig{
			Kaldi:      sherpa.KaldiModelConfig{ModelDir: modelDir},
			NumThreads: 1,
		},
	}

	start := time.Now()
	recognizer := sherpa.NewOnlineRecognizer(&config)
	if recognizer == nil {
		log.Fatal("Failed to create online recognizer")
	}
	defer sherpa.DeleteOnlineRecognizer(recognizer)

	stream := sherpa.NewOnlineStream(recognizer)
	defer sherpa.DeleteOnlineStream(stream)
	const samplesPerChunk = 3200
	for offset := 0; offset < len(wave.Samples); offset += samplesPerChunk {
		end := offset + samplesPerChunk
		if end > len(wave.Samples) {
			end = len(wave.Samples)
		}
		stream.AcceptWaveform(wave.SampleRate, wave.Samples[offset:end])
		for recognizer.IsReady(stream) {
			recognizer.Decode(stream)
		}
	}

	stream.InputFinished()
	for recognizer.IsReady(stream) {
		recognizer.Decode(stream)
	}
	result := recognizer.GetResult(stream)
	elapsed := time.Since(start).Seconds()
	duration := float64(len(wave.Samples)) / float64(wave.SampleRate)

	fmt.Printf("Filename: %s\n", waveFilename)
	fmt.Printf("Text: %s\n", result.Text)
	fmt.Printf("Audio duration: %.3f s\n", duration)
	fmt.Printf("Elapsed seconds: %.3f s\n", elapsed)
	fmt.Printf("Real time factor (RTF): %.3f\n", elapsed/duration)
}
