// Segment microphone or WAV audio with Silero, TEN, or FireRed VAD and save speech segments.
// Run: ./run.sh [audio.wav]. Omit audio.wav to use a microphone.
// Model download URLs are in vad_config.go.
package main

import (
	"fmt"
	"log"
	"os"

	"github.com/gen2brain/malgo"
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

	printed := false
	k := 0
	drain := func() {
		speech := vad.IsSpeechWithStream(stream)
		if len(os.Args) == 1 && speech && !printed {
			log.Print("Detected speech")
		}
		printed = speech
		for !vad.IsEmptyWithStream(stream) {
			segment := vad.FrontWithStream(stream)
			vad.PopWithStream(stream)
			duration := float32(len(segment.Samples)) / float32(vad.SampleRate())
			audio := sherpa.GeneratedAudio{Samples: segment.Samples, SampleRate: vad.SampleRate()}
			filename := fmt.Sprintf("seg-%d-%.2f-seconds.wav", k, duration)
			if !audio.Save(filename) {
				log.Fatalf("Failed to save %s", filename)
			}
			log.Printf("Saved %s", filename)
			k++
		}
	}
	process := func() {
		for vad.IsReady(stream) {
			vad.Process(stream)
			drain()
		}
		drain()
	}
	if len(os.Args) > 1 {
		processVadFile(vad, stream, os.Args[1], process)
		return
	}

	ctx, err := malgo.InitContext(nil, malgo.ContextConfig{}, nil)
	chk(err)
	defer func() {
		_ = ctx.Uninit()
		ctx.Free()
	}()
	deviceConfig := malgo.DefaultDeviceConfig(malgo.Capture)
	deviceConfig.Capture.Format = malgo.FormatS16
	deviceConfig.Capture.Channels = 1
	deviceConfig.SampleRate = uint32(vad.SampleRate())
	deviceConfig.Alsa.NoMMap = 1
	device, err := malgo.InitDevice(ctx.Context, deviceConfig, malgo.DeviceCallbacks{
		Data: func(_, input []byte, frameCount uint32) {
			stream.AcceptWaveform(int(deviceConfig.SampleRate), samplesInt16ToFloat(input))
			process()
		},
	})
	chk(err)
	chk(device.Start())
	fmt.Println("Started. Please speak. Press Enter to stop")
	fmt.Scanln()
	device.Uninit()
	vad.FlushWithStream(stream)
	process()
}

func chk(err error) {
	if err != nil {
		panic(err)
	}
}

func samplesInt16ToFloat(samples []byte) []float32 {
	out := make([]float32, len(samples)/2)
	for i := range out {
		s16 := int16(samples[2*i]) | int16(samples[2*i+1])<<8
		out[i] = float32(s16) / 32768
	}
	return out
}
