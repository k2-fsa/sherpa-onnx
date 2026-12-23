// Recognize a WAV file with SenseVoice and Silero, TEN, or FireRed VAD.
// Run: ./run.sh [audio.wav]. The default file is lei-jun-test.wav.
// VAD model URLs are in vad_config.go. Download SenseVoice from:
// https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
package main

import (
	"fmt"
	"log"
	"os"

	sherpa "github.com/k2-fsa/sherpa-onnx-go/v2/sherpa_onnx"
)

func main() {
	vad := createVad()
	defer sherpa.DeleteVoiceActivityDetector(vad)
	stream := vad.CreateStream()
	if stream == nil {
		log.Fatal("Failed to create VAD stream")
	}
	defer sherpa.DeleteOnlineStream(stream)

	config := sherpa.OfflineRecognizerConfig{}
	config.ModelConfig.SenseVoice.Model = "./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/model.int8.onnx"
	config.ModelConfig.SenseVoice.Language = "auto"
	config.ModelConfig.SenseVoice.UseInverseTextNormalization = 1
	config.ModelConfig.Tokens = "./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/tokens.txt"
	config.ModelConfig.NumThreads = 1
	config.ModelConfig.Provider = "cpu"
	recognizer := sherpa.NewOfflineRecognizer(&config)
	if recognizer == nil {
		log.Fatal("Failed to create SenseVoice recognizer")
	}
	defer sherpa.DeleteOfflineRecognizer(recognizer)

	drain := func() {
		for !vad.IsEmptyWithStream(stream) {
			segment := vad.FrontWithStream(stream)
			vad.PopWithStream(stream)
			decode(recognizer, segment, vad.SampleRate())
		}
	}
	process := func() {
		for vad.IsReady(stream) {
			vad.Process(stream)
			drain()
		}
		drain()
	}
	filename := "./lei-jun-test.wav"
	if len(os.Args) > 1 {
		filename = os.Args[1]
	}
	processVadFile(vad, stream, filename, process)
}

func decode(recognizer *sherpa.OfflineRecognizer, segment *sherpa.SpeechSegment, sampleRate int) {
	stream := sherpa.NewOfflineStream(recognizer)
	defer sherpa.DeleteOfflineStream(stream)
	stream.AcceptWaveform(sampleRate, segment.Samples)
	recognizer.Decode(stream)
	fmt.Printf("%.3f -- %.3f: %s\n", float64(segment.Start)/float64(sampleRate),
		float64(segment.Start+int64(len(segment.Samples)))/float64(sampleRate), stream.GetResult().Text)
}
