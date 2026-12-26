// Segment microphone or WAV audio using Silero, TEN, or FireRed VAD, then run Paraformer recognition.
// Run: ./run.sh [audio.wav]. Omit audio.wav to use a microphone.
// Model download URLs are in vad_config.go and run.sh.
package main

import (
	"fmt"
	"log"
	"os"
	"os/signal"
	"strings"
	"sync"

	portaudio "github.com/csukuangfj/portaudio-go"
	sherpa "github.com/k2-fsa/sherpa-onnx-go/v2/sherpa_onnx"
)

func main() {
	log.SetFlags(log.LstdFlags | log.Lmicroseconds)

	vad := createVad()
	defer sherpa.DeleteVoiceActivityDetector(vad)
	vadStream := vad.CreateStream()
	if vadStream == nil {
		log.Fatal("Failed to create VAD stream")
	}
	defer sherpa.DeleteOnlineStream(vadStream)

	// 2. Create ASR recognizer

	c := sherpa.OfflineRecognizerConfig{}
	c.FeatConfig.SampleRate = 16000
	c.FeatConfig.FeatureDim = 80

	// Please download the model from
	// https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-trilingual-zh-cantonese-en.tar.bz2
	c.ModelConfig.Paraformer.Model = "./sherpa-onnx-paraformer-trilingual-zh-cantonese-en/model.int8.onnx"
	c.ModelConfig.Tokens = "./sherpa-onnx-paraformer-trilingual-zh-cantonese-en/tokens.txt"
	c.ModelConfig.NumThreads = 2
	c.ModelConfig.Debug = 1
	c.ModelConfig.Provider = "cpu"

	recognizer := sherpa.NewOfflineRecognizer(&c)
	if recognizer == nil {
		log.Fatal("Failed to create ASR recognizer")
	}
	defer sherpa.DeleteOfflineRecognizer(recognizer)

	var pending sync.WaitGroup
	printed := false
	k := 0
	drain := func() {
		if vad.IsSpeechWithStream(vadStream) && !printed {
			printed = true
			if len(os.Args) == 1 {
				log.Print("Detected speech\n")
			}
		}

		if !vad.IsSpeechWithStream(vadStream) {
			printed = false
		}

		for !vad.IsEmptyWithStream(vadStream) {
			speechSegment := vad.FrontWithStream(vadStream)
			vad.PopWithStream(vadStream)

			duration := float32(len(speechSegment.Samples)) / float32(vad.SampleRate())

			audio := &sherpa.Wave{}
			audio.Samples = speechSegment.Samples
			audio.SampleRate = vad.SampleRate()

			pending.Add(1)
			go func(audio *sherpa.Wave, id int) {
				defer pending.Done()
				decode(recognizer, audio, id)
			}(audio, k)

			k += 1

			log.Printf("Duration: %.2f seconds\n", duration)
		}
	}
	process := func() {
		for vad.IsReady(vadStream) {
			vad.Process(vadStream)
			drain()
		}
		drain()
	}
	if len(os.Args) > 1 {
		processVadFile(vad, vadStream, os.Args[1], process)
		pending.Wait()
		return
	}

	err := portaudio.Initialize()
	if err != nil {
		log.Fatalf("Unable to initialize portaudio: %v\n", err)
	}
	defer portaudio.Terminate()

	default_device, err := portaudio.DefaultInputDevice()
	if err != nil {
		log.Fatal("Failed to get default input device: %v\n", err)
	}
	log.Printf("Selected default input device: %s\n", default_device.Name)
	param := portaudio.StreamParameters{}
	param.Input.Device = default_device
	param.Input.Channels = 1
	param.Input.Latency = default_device.DefaultHighInputLatency

	param.SampleRate = float64(vad.SampleRate())
	param.FramesPerBuffer = 0
	param.Flags = portaudio.ClipOff

	// you can choose another value for 0.1 if you want
	samplesPerCall := int32(param.SampleRate * 0.1) // 0.1 second
	samples := make([]float32, samplesPerCall)

	s, err := portaudio.OpenStream(param, samples)
	if err != nil {
		log.Fatalf("Failed to open the stream")
	}

	defer s.Close()
	chk(s.Start())

	log.Print("Started! Please speak. Press Ctrl+C to stop")
	stop := make(chan os.Signal, 1)
	signal.Notify(stop, os.Interrupt)
	defer signal.Stop(stop)
recording:
	for {
		select {
		case <-stop:
			break recording
		default:
			chk(s.Read())
			vadStream.AcceptWaveform(int(param.SampleRate), samples)
			process()
		}
	}
	vad.FlushWithStream(vadStream)
	process()

	chk(s.Stop())
	pending.Wait()
}

func decode(recognizer *sherpa.OfflineRecognizer, audio *sherpa.Wave, id int) {
	stream := sherpa.NewOfflineStream(recognizer)
	defer sherpa.DeleteOfflineStream(stream)
	stream.AcceptWaveform(audio.SampleRate, audio.Samples)
	recognizer.Decode(stream)
	result := stream.GetResult()
	text := strings.ToLower(result.Text)
	text = strings.Trim(text, " ")
	log.Println(text)

	duration := float32(len(audio.Samples)) / float32(audio.SampleRate)

	filename := fmt.Sprintf("seg-%d-%.2f-seconds.wav", id, duration)
	ok := audio.Save(filename)
	if !ok {
		log.Fatalf("Failed to save %s", filename)
	}
	log.Printf("Saved to %s", filename)
	log.Print("----------\n")
}

func chk(err error) {
	if err != nil {
		panic(err)
	}
}
