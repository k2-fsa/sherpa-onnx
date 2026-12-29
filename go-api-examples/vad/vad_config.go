package main

import (
	"log"
	"os"

	sherpa "github.com/k2-fsa/sherpa-onnx-go/v2/sherpa_onnx"
)

// Download one of these VAD models into the current directory:
// https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
// https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx
// https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx
func createVad() *sherpa.VoiceActivityDetector {
	config := sherpa.VadModelConfig{NumThreads: 1, Provider: "cpu", Debug: 1}
	if _, err := os.Stat("./silero_vad.onnx"); err == nil {
		config.SileroVad = sherpa.SileroVadModelConfig{
			Model: "./silero_vad.onnx", Threshold: 0.5,
			MinSilenceDuration: 0.5, MinSpeechDuration: 0.25, MaxSpeechDuration: 10,
		}
	} else if _, err := os.Stat("./ten-vad.onnx"); err == nil {
		config.TenVad = sherpa.TenVadModelConfig{
			Model: "./ten-vad.onnx", Threshold: 0.5,
			MinSilenceDuration: 0.5, MinSpeechDuration: 0.25, MaxSpeechDuration: 10,
		}
	} else if _, err := os.Stat("./fire_red_vad.onnx"); err == nil {
		config.FireRedVad = sherpa.FireRedVadModelConfig{
			Model: "./fire_red_vad.onnx", Threshold: 0.5,
			MinSilenceDuration: 0.5, MinSpeechDuration: 0.25, MaxSpeechDuration: 10,
		}
	} else {
		log.Fatal("Please download silero_vad.onnx, ten-vad.onnx, or fire_red_vad.onnx; see vad_config.go for URLs")
	}
	vad := sherpa.NewVoiceActivityDetector(&config, 30)
	if vad == nil {
		log.Fatal("Failed to create VAD")
	}
	return vad
}
