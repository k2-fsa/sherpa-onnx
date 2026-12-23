package main

import (
	"log"

	sherpa "github.com/k2-fsa/sherpa-onnx-go/v2/sherpa_onnx"
)

// processVadFile feeds 0.2-second chunks at the file's actual sample rate.
func processVadFile(vad *sherpa.VoiceActivityDetector, stream *sherpa.OnlineStream, filename string, process func()) {
	wave := sherpa.ReadWave(filename)
	if wave == nil || wave.SampleRate <= 0 || len(wave.Samples) == 0 {
		log.Fatalf("Failed to read audio: %s", filename)
	}
	chunkSize := wave.SampleRate / 5
	if chunkSize < 1 {
		chunkSize = 1
	}
	for start := 0; start < len(wave.Samples); start += chunkSize {
		end := start + chunkSize
		if end > len(wave.Samples) {
			end = len(wave.Samples)
		}
		stream.AcceptWaveform(wave.SampleRate, wave.Samples[start:end])
		process()
	}
	vad.FlushWithStream(stream)
	process()
}
