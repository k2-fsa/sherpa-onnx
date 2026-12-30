// Download sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2 from
// https://github.com/k2-fsa/sherpa-onnx/releases/tag/mt-models and extract
// it here. Keep shared_weights.data next to both ONNX graphs.
//
// The weights are not covered by sherpa-onnx's Apache-2.0 license.
// Read LICENSE, GEMMA_TERMS and NOTICE before use or redistribution.
// Commercial use has additional registration and licensing requirements.
// VoxNexus MT Community License 1.0: https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B/blob/main/LICENSE
// Gemma Terms of Use: https://ai.google.dev/gemma/terms
package main

import (
	"fmt"
	"log"
	"strings"

	sherpa "github.com/k2-fsa/sherpa-onnx-go/v2/sherpa_onnx"
)

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() error {
	var config sherpa.OfflineMachineTranslationConfig
	config.Model.VoxNexus.Encoder = "./sherpa-onnx-voxnexus-mt-0.6b-int4/encoder.onnx"
	config.Model.VoxNexus.Decoder = "./sherpa-onnx-voxnexus-mt-0.6b-int4/decoder.onnx"
	config.Model.VoxNexus.Tokenizer = "./sherpa-onnx-voxnexus-mt-0.6b-int4/tokenizer.json"
	config.Model.NumThreads = 1
	config.Model.Provider = "cpu"
	config.SourceLanguage = "en"
	config.TargetLanguage = "zh"

	mt := sherpa.NewOfflineMachineTranslation(&config)
	if mt == nil {
		return fmt.Errorf("failed to load VoxNexus")
	}
	defer sherpa.DeleteOfflineMachineTranslation(mt)

	stream := mt.CreateStream()
	if stream == nil {
		return fmt.Errorf("failed to create a text stream")
	}
	defer sherpa.DeleteOfflineTextStream(stream)

	for _, text := range []string{"How are you today?", "It is a beautiful day."} {
		stream.SetSourceText(text)
		stream.SetOption("max_new_tokens", "64")
		mt.TranslateStream(stream, func(chunk sherpa.OfflineTranslationChunkResult, progress float32) bool {
			fmt.Printf("%.0f%% %s -> %s (%s)\n", progress*100, chunk.SourceText, chunk.Text, chunk.FinishReason)
			return true
		})
		result := stream.GetResult()
		if result == nil {
			return fmt.Errorf("missing translation result")
		}
		fmt.Printf("Complete: %t, input tokens: %d, generated tokens: %d\n",
			result.Complete, result.InputTokens, result.GeneratedTokens)
		if !result.Complete || result.Error != "" || strings.TrimSpace(result.Text) == "" {
			return fmt.Errorf("translation failed for %q: %s", text, result.Error)
		}
		fmt.Println("Translation:", result.Text)
	}
	return nil
}
