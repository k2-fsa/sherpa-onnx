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

	config := sherpa.OfflineRecognizerConfig{
		ModelConfig: sherpa.OfflineModelConfig{
			Kaldi:      sherpa.KaldiModelConfig{ModelDir: modelDir},
			NumThreads: 1,
		},
	}

	start := time.Now()
	recognizer := sherpa.NewOfflineRecognizer(&config)
	if recognizer == nil {
		log.Fatal("Failed to create offline recognizer")
	}
	defer sherpa.DeleteOfflineRecognizer(recognizer)

	stream := sherpa.NewOfflineStream(recognizer)
	defer sherpa.DeleteOfflineStream(stream)
	stream.AcceptWaveform(wave.SampleRate, wave.Samples)
	recognizer.Decode(stream)
	result := stream.GetResult()
	elapsed := time.Since(start).Seconds()
	duration := float64(len(wave.Samples)) / float64(wave.SampleRate)

	fmt.Printf("Filename: %s\n", waveFilename)
	fmt.Printf("Text: %s\n", result.Text)
	fmt.Printf("Audio duration: %.3f s\n", duration)
	fmt.Printf("Elapsed seconds: %.3f s\n", elapsed)
	fmt.Printf("Real time factor (RTF): %.3f\n", elapsed/duration)
}
