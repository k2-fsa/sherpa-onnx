// Copyright (c) 2026 Xiaomi Corporation
//
// Offline machine translation with the Go API.
//
// Download and extract the INT4 model before running this example:
//
//	wget https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
//	tar xvf sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
//	rm sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
//	go run .
//
// Other model packages are listed at
// https://github.com/k2-fsa/sherpa-onnx/releases/tag/mt-models. The weights
// are governed by the VoxNexus MT Community License 1.0
// (https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B/blob/main/LICENSE) and
// Google's Gemma Terms of Use (https://ai.google.dev/gemma/terms). Read the
// LICENSE, GEMMA_TERMS, and NOTICE files before using or redistributing the
// model, and keep the extracted files together because the encoder and decoder
// read shared_weights.data from the model directory.
package main

import (
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strings"
	"time"

	sherpa "github.com/k2-fsa/sherpa-onnx-go/v2/sherpa_onnx"
)

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() error {
	modelDir := "sherpa-onnx-voxnexus-mt-0.6b-int4"
	encoder := filepath.Join(modelDir, "encoder.onnx")
	decoder := filepath.Join(modelDir, "decoder.onnx")
	tokenizer := filepath.Join(modelDir, "tokenizer.json")
	for _, path := range []string{encoder, decoder, tokenizer} {
		if _, err := os.Stat(path); err != nil {
			return fmt.Errorf("model file %q is not available: %w", path, err)
		}
	}

	var config sherpa.OfflineMachineTranslationConfig
	config.Model.VoxNexus.Encoder = encoder
	config.Model.VoxNexus.Decoder = decoder
	config.Model.VoxNexus.Tokenizer = tokenizer
	config.Model.NumThreads = 1
	config.Model.Provider = "cpu"
	config.SourceLanguage = "en"
	config.TargetLanguage = "zh" // Default target; each request overrides it.

	fmt.Println("Loading the machine translation model...")
	start := time.Now()
	mt := sherpa.NewOfflineMachineTranslation(&config)
	if mt == nil {
		return fmt.Errorf("failed to create the machine translation model; check the model files and language pair")
	}
	defer sherpa.DeleteOfflineMachineTranslation(mt)
	fmt.Printf("Model loaded in %.3f s\n", time.Since(start).Seconds())

	stream := mt.CreateStream()
	if stream == nil {
		return fmt.Errorf("failed to create a text stream")
	}
	defer sherpa.DeleteOfflineTextStream(stream)

	sourceText := "Most of us take life for granted. We know that one day we must die, " +
		"but usually we picture that day as far in the future. When we are in " +
		"buoyant health, death is all but unimaginable. We seldom think of it. " +
		"The days stretch out in an endless vista. So we go about our petty " +
		"tasks, hardly aware of our listless attitude toward life."
	targetLanguages := []string{"zh", "de", "fr", "ja"}
	for _, targetLanguage := range targetLanguages {
		fmt.Printf("\n===== %s -> %s =====\n", config.SourceLanguage, targetLanguage)
		stream.SetSourceText(sourceText)
		stream.SetOption("source_language", config.SourceLanguage)
		stream.SetOption("target_language", targetLanguage)
		if !stream.HasOption("target_language") {
			return fmt.Errorf("failed to set the target_language stream option")
		}

		start := time.Now()
		mt.TranslateStream(stream, func(chunk sherpa.OfflineTranslationChunkResult, progress float32) bool {
			fmt.Printf("Chunk %.0f%% [%d:%d]\nSource: %s\nTarget: %s\nFinish reason: %s, token IDs: %d\n",
				progress*100, chunk.SourceBegin, chunk.SourceEnd, chunk.SourceText, chunk.Text,
				chunk.FinishReason, len(chunk.TokenIDs))
			return true
		})
		elapsed := time.Since(start).Seconds()
		result := stream.GetResult()
		if result == nil {
			return fmt.Errorf("failed to get the translation result")
		}
		fmt.Printf("Source language: %s\nTarget language: %s\nTranslation: %s\n",
			result.SourceLanguage, result.TargetLanguage, result.Text)
		fmt.Printf("Complete: %t\nCancelled: %t\nInput tokens: %d\nGenerated tokens: %d\nTranslation time: %.3f s\n",
			result.Complete, result.Cancelled, result.InputTokens, result.GeneratedTokens, elapsed)
		if elapsed > 0 {
			fmt.Printf("Input/output tokens per second: %.2f / %.2f\n",
				float64(result.InputTokens)/elapsed, float64(result.GeneratedTokens)/elapsed)
		}

		if result.Error != "" {
			return fmt.Errorf("translation error: %s", result.Error)
		}
		if !result.Complete || result.Cancelled {
			return fmt.Errorf("translation did not complete for %s -> %s", config.SourceLanguage, targetLanguage)
		}
		if strings.TrimSpace(result.Text) == "" {
			return fmt.Errorf("translation returned empty text for %s -> %s", config.SourceLanguage, targetLanguage)
		}
	}
	return nil
}
