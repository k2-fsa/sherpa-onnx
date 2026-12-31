// To use the CATT (Encoder-Only) diacritization model:
//
//	curl -SL -O https://github.com/abjadai/catt/releases/download/v2/eo_model_onnx.zip
//	unzip eo_model_onnx.zip -d catt_eo_model_onnx
//	rm eo_model_onnx.zip
package main

import (
	sherpa "github.com/k2-fsa/sherpa-onnx-go/v2/sherpa_onnx"
	"log"
)

func main() {
	log.SetFlags(log.LstdFlags | log.Lmicroseconds)

	config := sherpa.OfflineDiacritizationConfig{}
	config.Model.CattEncoder = "./catt_eo_model_onnx/encoder.onnx"
	config.Model.CattDecoder = "./catt_eo_model_onnx/decoder.onnx"
	config.Model.NumThreads = 1
	config.Model.Provider = "cpu"

	diacrt := sherpa.NewOfflineDiacritization(&config)
	if diacrt == nil {
		log.Fatal("Failed to create the diacritization model. Please check your config")
	}
	defer sherpa.DeleteOfflineDiacritization(diacrt)

	textArray := []string{
		"وقالت مجلة نيوزويك الأمريكية التحديث الجديد ل إنستجرام يمكن أن يساهم في إيقاف وكشف الحسابات المزورة بسهولة شديدة",
		"اللغة العربية من أقدم اللغات السامية",
	}
	log.Println("----------")
	for _, text := range textArray {
		newText := diacrt.AddDiacritics(text)
		log.Printf("Input text: %v", text)
		log.Printf("Output text: %v", newText)
		log.Println("----------")
	}
}
