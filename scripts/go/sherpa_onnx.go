/*
Speech recognition with [Next-gen Kaldi].

[sherpa-onnx] is an open-source speech recognition framework for [Next-gen Kaldi].
It depends only on [onnxruntime], supporting both streaming and non-streaming
speech recognition.

It does not need to access the network during recognition and everything
runs locally.

It supports a variety of platforms, such as Linux (x86_64, aarch64, arm),
Windows (x86_64, x86, arm64), macOS (x86_64, arm64), etc.

Usage examples:

 1. Real-time speech recognition from a microphone

    Please see
    https://github.com/k2-fsa/sherpa-onnx/tree/master/go-api-examples/real-time-speech-recognition-from-microphone

 2. Decode files using a non-streaming model

    Please see
    https://github.com/k2-fsa/sherpa-onnx/tree/master/go-api-examples/non-streaming-decode-files

 3. Decode files using a streaming model

    Please see
    https://github.com/k2-fsa/sherpa-onnx/tree/master/go-api-examples/streaming-decode-files

 4. Convert text to speech using a non-streaming model

    Please see
    https://github.com/k2-fsa/sherpa-onnx/tree/master/go-api-examples/non-streaming-tts

[sherpa-onnx]: https://github.com/k2-fsa/sherpa-onnx
[onnxruntime]: https://github.com/microsoft/onnxruntime
[Next-gen Kaldi]: https://github.com/k2-fsa/
*/
package sherpa_onnx

// #include <stdlib.h>
// #include "c-api.h"
// extern int32_t _cgoGeneratedAudioCallback(float *samples,int32_t n,void *arg);
// extern int32_t _cgoGeneratedAudioProgressCallback(float *samples, int32_t n, float p, void *arg);
// extern int32_t _cgoTranslationCallback(SherpaOnnxOfflineTranslationChunkResult *, float, void *);
// static inline int32_t translationCallback(
//     const SherpaOnnxOfflineTranslationChunkResult *chunk, float progress, void *arg) {
//   return _cgoTranslationCallback((SherpaOnnxOfflineTranslationChunkResult *)chunk, progress, arg);
// }
// static inline void translateWithCallback(const SherpaOnnxOfflineMachineTranslation *mt,
//                                          const SherpaOnnxOfflineTextStream *s, void *arg) {
//   SherpaOnnxOfflineMachineTranslationTranslateStream(mt, s, translationCallback, arg);
// }
import "C"
import (
	"encoding/json"
	"runtime/cgo"
	"unsafe"
)

// Configuration for online/streaming transducer models
//
// Please refer to
// https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/index.html
// to download pre-trained models
type OnlineTransducerModelConfig struct {
	Encoder string // Path to the encoder model, e.g., encoder.onnx or encoder.int8.onnx
	Decoder string // Path to the decoder model.
	Joiner  string // Path to the joiner model.
}

// Configuration for online/streaming paraformer models
//
// Please refer to
// https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-paraformer/index.html
// to download pre-trained models
type OnlineParaformerModelConfig struct {
	Encoder string // Path to the encoder model, e.g., encoder.onnx or encoder.int8.onnx
	Decoder string // Path to the decoder model.
}

// Please refer to
// https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-ctc/index.html
// to download pre-trained models
type OnlineZipformer2CtcModelConfig struct {
	Model string // Path to the onnx model
}

type OnlineNemoCtcModelConfig struct {
	Model string // Path to the onnx model
}

type OnlineToneCtcModelConfig struct {
	Model string // Path to the onnx model
}

// Configuration for an exported Kaldi nnet3 model, such as Vosk ONNX.
type KaldiModelConfig struct {
	ModelDir string // Directory containing the exported Kaldi model files
}

// Configuration for online/streaming models
//
// Please refer to
// https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/index.html
// https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-paraformer/index.html
// to download pre-trained models
type OnlineModelConfig struct {
	Transducer    OnlineTransducerModelConfig
	Paraformer    OnlineParaformerModelConfig
	Zipformer2Ctc OnlineZipformer2CtcModelConfig
	NemoCtc       OnlineNemoCtcModelConfig
	ToneCtc       OnlineToneCtcModelConfig
	Tokens        string // Path to tokens.txt
	NumThreads    int    // Number of threads to use for neural network computation
	Provider      string // Optional. Valid values are: cpu, cuda, coreml
	Debug         int    // 1 to show model meta information while loading it.
	ModelType     string // Optional. You can specify it for faster model initialization
	ModelingUnit  string // Optional. cjkchar, bpe, cjkchar+bpe
	BpeVocab      string // Optional.
	TokensBuf     string // Optional.
	TokensBufSize int    // Optional.
	Kaldi         KaldiModelConfig
}

// Configuration for the feature extractor
type FeatureConfig struct {
	// Sample rate expected by the model. It is 16000 for all
	// pre-trained models provided by us
	SampleRate int
	// Feature dimension expected by the model. It is 80 for all
	// pre-trained models provided by us
	FeatureDim int
}

type OnlineCtcFstDecoderConfig struct {
	Graph     string
	MaxActive int
}

type OfflineCtcFstDecoderConfig struct {
	Graph     string
	MaxActive int
}

type HomophoneReplacerConfig struct {
	DictDir  string // unused
	Lexicon  string
	RuleFsts string
}

// Configuration for the online/streaming recognizer.
type OnlineRecognizerConfig struct {
	FeatConfig  FeatureConfig
	ModelConfig OnlineModelConfig

	// Valid decoding methods: greedy_search, modified_beam_search
	DecodingMethod string

	// Used only when DecodingMethod is modified_beam_search. It specifies
	// the maximum number of paths to keep during the search
	MaxActivePaths int

	EnableEndpoint int // 1 to enable endpoint detection.

	// Please see
	// https://k2-fsa.github.io/sherpa/ncnn/endpoint.html
	// for the meaning of Rule1MinTrailingSilence, Rule2MinTrailingSilence
	// and Rule3MinUtteranceLength.
	Rule1MinTrailingSilence float32
	Rule2MinTrailingSilence float32
	Rule3MinUtteranceLength float32
	HotwordsFile            string
	HotwordsScore           float32
	BlankPenalty            float32
	CtcFstDecoderConfig     OnlineCtcFstDecoderConfig
	RuleFsts                string
	RuleFars                string
	HotwordsBuf             string
	HotwordsBufSize         int
	Hr                      HomophoneReplacerConfig
}

// It contains the recognition result for a online stream.
type OnlineRecognizerResult struct {
	Text       string
	Tokens     []string
	Timestamps []float32
	Json       string
}

// The online recognizer class. It wraps a pointer from C.
type OnlineRecognizer struct {
	impl *C.struct_SherpaOnnxOnlineRecognizer
}

// The online stream class. It wraps a pointer from C.
type OnlineStream struct {
	impl *C.struct_SherpaOnnxOnlineStream
}

// Free the internal pointer inside the recognizer to avoid memory leak.
func DeleteOnlineRecognizer(recognizer *OnlineRecognizer) {
	C.SherpaOnnxDestroyOnlineRecognizer(recognizer.impl)
	recognizer.impl = nil
}

// The user is responsible to invoke [DeleteOnlineRecognizer]() to free
// the returned recognizer to avoid memory leak
func NewOnlineRecognizer(config *OnlineRecognizerConfig) *OnlineRecognizer {
	c := C.struct_SherpaOnnxOnlineRecognizerConfig{}
	c.feat_config.sample_rate = C.int(config.FeatConfig.SampleRate)
	c.feat_config.feature_dim = C.int(config.FeatConfig.FeatureDim)

	c.model_config.transducer.encoder = C.CString(config.ModelConfig.Transducer.Encoder)
	defer C.free(unsafe.Pointer(c.model_config.transducer.encoder))

	c.model_config.transducer.decoder = C.CString(config.ModelConfig.Transducer.Decoder)
	defer C.free(unsafe.Pointer(c.model_config.transducer.decoder))

	c.model_config.transducer.joiner = C.CString(config.ModelConfig.Transducer.Joiner)
	defer C.free(unsafe.Pointer(c.model_config.transducer.joiner))

	c.model_config.paraformer.encoder = C.CString(config.ModelConfig.Paraformer.Encoder)
	defer C.free(unsafe.Pointer(c.model_config.paraformer.encoder))

	c.model_config.paraformer.decoder = C.CString(config.ModelConfig.Paraformer.Decoder)
	defer C.free(unsafe.Pointer(c.model_config.paraformer.decoder))

	c.model_config.zipformer2_ctc.model = C.CString(config.ModelConfig.Zipformer2Ctc.Model)
	defer C.free(unsafe.Pointer(c.model_config.zipformer2_ctc.model))

	c.model_config.nemo_ctc.model = C.CString(config.ModelConfig.NemoCtc.Model)
	defer C.free(unsafe.Pointer(c.model_config.nemo_ctc.model))

	c.model_config.t_one_ctc.model = C.CString(config.ModelConfig.ToneCtc.Model)
	defer C.free(unsafe.Pointer(c.model_config.t_one_ctc.model))

	c.model_config.tokens = C.CString(config.ModelConfig.Tokens)
	defer C.free(unsafe.Pointer(c.model_config.tokens))

	c.model_config.tokens_buf = C.CString(config.ModelConfig.TokensBuf)
	defer C.free(unsafe.Pointer(c.model_config.tokens_buf))

	c.model_config.tokens_buf_size = C.int(config.ModelConfig.TokensBufSize)

	c.model_config.kaldi.model_dir = C.CString(config.ModelConfig.Kaldi.ModelDir)
	defer C.free(unsafe.Pointer(c.model_config.kaldi.model_dir))

	c.model_config.num_threads = C.int(config.ModelConfig.NumThreads)

	c.model_config.provider = C.CString(config.ModelConfig.Provider)
	defer C.free(unsafe.Pointer(c.model_config.provider))

	c.model_config.debug = C.int(config.ModelConfig.Debug)

	c.model_config.model_type = C.CString(config.ModelConfig.ModelType)
	defer C.free(unsafe.Pointer(c.model_config.model_type))

	c.model_config.modeling_unit = C.CString(config.ModelConfig.ModelingUnit)
	defer C.free(unsafe.Pointer(c.model_config.modeling_unit))

	c.model_config.bpe_vocab = C.CString(config.ModelConfig.BpeVocab)
	defer C.free(unsafe.Pointer(c.model_config.bpe_vocab))

	c.decoding_method = C.CString(config.DecodingMethod)
	defer C.free(unsafe.Pointer(c.decoding_method))

	c.max_active_paths = C.int(config.MaxActivePaths)
	c.enable_endpoint = C.int(config.EnableEndpoint)
	c.rule1_min_trailing_silence = C.float(config.Rule1MinTrailingSilence)
	c.rule2_min_trailing_silence = C.float(config.Rule2MinTrailingSilence)
	c.rule3_min_utterance_length = C.float(config.Rule3MinUtteranceLength)

	c.hotwords_file = C.CString(config.HotwordsFile)
	defer C.free(unsafe.Pointer(c.hotwords_file))

	c.hotwords_buf = C.CString(config.HotwordsBuf)
	defer C.free(unsafe.Pointer(c.hotwords_buf))

	c.hotwords_buf_size = C.int(config.HotwordsBufSize)

	c.hotwords_score = C.float(config.HotwordsScore)
	c.blank_penalty = C.float(config.BlankPenalty)

	c.rule_fsts = C.CString(config.RuleFsts)
	defer C.free(unsafe.Pointer(c.rule_fsts))

	c.rule_fars = C.CString(config.RuleFars)
	defer C.free(unsafe.Pointer(c.rule_fars))

	c.ctc_fst_decoder_config.graph = C.CString(config.CtcFstDecoderConfig.Graph)
	defer C.free(unsafe.Pointer(c.ctc_fst_decoder_config.graph))
	c.ctc_fst_decoder_config.max_active = C.int(config.CtcFstDecoderConfig.MaxActive)

	c.hr.lexicon = C.CString(config.Hr.Lexicon)
	defer C.free(unsafe.Pointer(c.hr.lexicon))

	c.hr.rule_fsts = C.CString(config.Hr.RuleFsts)
	defer C.free(unsafe.Pointer(c.hr.rule_fsts))

	impl := C.SherpaOnnxCreateOnlineRecognizer(&c)
	if impl == nil {
		return nil
	}
	recognizer := &OnlineRecognizer{}
	recognizer.impl = impl
	return recognizer
}

// Delete the internal pointer inside the stream to avoid memory leak.
func DeleteOnlineStream(stream *OnlineStream) {
	C.SherpaOnnxDestroyOnlineStream(stream.impl)
	stream.impl = nil
}

// The user is responsible to invoke [DeleteOnlineStream]() to free
// the returned stream to avoid memory leak
func NewOnlineStream(recognizer *OnlineRecognizer) *OnlineStream {
	stream := &OnlineStream{}
	stream.impl = C.SherpaOnnxCreateOnlineStream(recognizer.impl)
	return stream
}

// Input audio samples for the stream.
//
// sampleRate is the actual sample rate of the input audio samples. If it
// is different from the sample rate expected by the feature extractor, we will
// do resampling inside.
//
// samples contains audio samples. Each sample is in the range [-1, 1]
func (s *OnlineStream) AcceptWaveform(sampleRate int, samples []float32) {
	if len(samples) == 0 {
		return
	}
	C.SherpaOnnxOnlineStreamAcceptWaveform(s.impl, C.int(sampleRate), (*C.float)(&samples[0]), C.int(len(samples)))
}

// Signal that there will be no incoming audio samples.
// After calling this function, you cannot call [OnlineStream.AcceptWaveform] any longer.
//
// The main purpose of this function is to flush the remaining audio samples
// buffered inside for feature extraction.
func (s *OnlineStream) InputFinished() {
	C.SherpaOnnxOnlineStreamInputFinished(s.impl)
}

// Set a key-value option on the online stream.
// This provides a generic mechanism for passing per-stream runtime parameters
// to the recognizer (e.g., "is_final" for streaming Paraformer).
func (s *OnlineStream) SetOption(key string, value string) {
	cKey := C.CString(key)
	defer C.free(unsafe.Pointer(cKey))
	cValue := C.CString(value)
	defer C.free(unsafe.Pointer(cValue))
	C.SherpaOnnxOnlineStreamSetOption(s.impl, cKey, cValue)
}

// Get a key-value option from the online stream.
// Returns an empty string if the option is not set.
func (s *OnlineStream) GetOption(key string) string {
	cKey := C.CString(key)
	defer C.free(unsafe.Pointer(cKey))
	return C.GoString(C.SherpaOnnxOnlineStreamGetOption(s.impl, cKey))
}

// Check whether the given option exists in the online stream.
// Return true if the option exists. Return false otherwise.
func (s *OnlineStream) HasOption(key string) bool {
	cKey := C.CString(key)
	defer C.free(unsafe.Pointer(cKey))
	return C.SherpaOnnxOnlineStreamHasOption(s.impl, cKey) == 1
}

// Check whether the stream has enough feature frames for decoding.
// Return true if this stream is ready for decoding. Return false otherwise.
//
// You will usually use it like below:
//
//	for recognizer.IsReady(s) {
//	   recognizer.Decode(s)
//	}
func (recognizer *OnlineRecognizer) IsReady(s *OnlineStream) bool {
	return C.SherpaOnnxIsOnlineStreamReady(recognizer.impl, s.impl) == 1
}

// Return true if an endpoint is detected.
//
// You usually use it like below:
//
//	if recognizer.IsEndpoint(s) {
//	   // do your own stuff after detecting an endpoint
//
//	   recognizer.Reset(s)
//	}
func (recognizer *OnlineRecognizer) IsEndpoint(s *OnlineStream) bool {
	return C.SherpaOnnxOnlineStreamIsEndpoint(recognizer.impl, s.impl) == 1
}

// After calling this function, the internal neural network model states
// are reset and IsEndpoint(s) would return false. GetResult(s) would also
// return an empty string.
func (recognizer *OnlineRecognizer) Reset(s *OnlineStream) {
	C.SherpaOnnxOnlineStreamReset(recognizer.impl, s.impl)
}

// Decode the stream. Before calling this function, you have to ensure
// that recognizer.IsReady(s) returns true. Otherwise, you will be SAD.
//
// You usually use it like below:
//
//	for recognizer.IsReady(s) {
//	  recognizer.Decode(s)
//	}
func (recognizer *OnlineRecognizer) Decode(s *OnlineStream) {
	C.SherpaOnnxDecodeOnlineStream(recognizer.impl, s.impl)
}

// Decode multiple streams in parallel, i.e., in batch.
// You have to ensure that each stream is ready for decoding. Otherwise,
// you will be SAD.
func (recognizer *OnlineRecognizer) DecodeStreams(s []*OnlineStream) {
	ss := make([]*C.struct_SherpaOnnxOnlineStream, len(s))
	for i, v := range s {
		ss[i] = v.impl
	}

	C.SherpaOnnxDecodeMultipleOnlineStreams(recognizer.impl, &ss[0], C.int(len(s)))
}

// Get the current result of stream since the last invoke of Reset()
func (recognizer *OnlineRecognizer) GetResult(s *OnlineStream) *OnlineRecognizerResult {
	p := C.SherpaOnnxGetOnlineStreamResult(recognizer.impl, s.impl)
	defer C.SherpaOnnxDestroyOnlineRecognizerResult(p)
	n := int(p.count)
	result := &OnlineRecognizerResult{}
	result.Text = C.GoString(p.text)
	result.Json = C.GoString(p.json)
	if n > 0 {
		result.Tokens = make([]string, n)
		tokens := unsafe.Slice(p.tokens_arr, n)
		for i := 0; i < n; i++ {
			result.Tokens[i] = C.GoString(tokens[i])
		}
	}
	if p.timestamps != nil && n > 0 {
		result.Timestamps = make([]float32, n)
		timestamps := unsafe.Slice(p.timestamps, n)
		for i := 0; i < n; i++ {
			result.Timestamps[i] = float32(timestamps[i])
		}
	}

	return result
}

// Configuration for offline/non-streaming transducer.
//
// Please refer to
// https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-transducer/index.html
// to download pre-trained models
type OfflineTransducerModelConfig struct {
	Encoder string // Path to the encoder model, i.e., encoder.onnx or encoder.int8.onnx
	Decoder string // Path to the decoder model
	Joiner  string // Path to the joiner model
}

// Configuration for offline/non-streaming paraformer.
//
// please refer to
// https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-paraformer/index.html
// to download pre-trained models
type OfflineParaformerModelConfig struct {
	Model string // Path to the model, e.g., model.onnx or model.int8.onnx
}

// Configuration for offline/non-streaming NeMo CTC models.
//
// Please refer to
// https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-ctc/index.html
// to download pre-trained models
type OfflineNemoEncDecCtcModelConfig struct {
	Model string // Path to the model, e.g., model.onnx or model.int8.onnx
}

type OfflineZipformerCtcModelConfig struct {
	Model string // Path to the model, e.g., model.onnx or model.int8.onnx
}

type OfflineWenetCtcModelConfig struct {
	Model string // Path to the model, e.g., model.onnx or model.int8.onnx
}

type OfflineOmnilingualAsrCtcModelConfig struct {
	Model string // Path to the model, e.g., model.onnx or model.int8.onnx
}

type OfflineMedAsrCtcModelConfig struct {
	Model string // Path to the model, e.g., model.onnx or model.int8.onnx
}

type OfflineFireRedAsrCtcModelConfig struct {
	Model string // Path to the model, e.g., model.onnx or model.int8.onnx
}

type OfflineDolphinModelConfig struct {
	Model string // Path to the model, e.g., model.onnx or model.int8.onnx
}

type OfflineWhisperModelConfig struct {
	Encoder                 string
	Decoder                 string
	Language                string
	Task                    string
	TailPaddings            int
	EnableTokenTimestamps   int
	EnableSegmentTimestamps int
}

type OfflineCanaryModelConfig struct {
	Encoder string
	Decoder string
	SrcLang string
	TgtLang string
	UsePnc  int
}

type OfflineCohereTranscribeModelConfig struct {
	Encoder                     string
	Decoder                     string
	Language                    string
	UsePunct                    int
	UseInverseTextNormalization int
}

type OfflineW2vBertCtcModelConfig struct {
	Model string // Path to the model, e.g., model.onnx or model.int8.onnx
}

type OfflineFireRedAsrModelConfig struct {
	Encoder string
	Decoder string
}

type OfflineFunASRNanoModelConfig struct {
	EncoderAdaptor              string
	LLM                         string
	Embedding                   string
	Tokenizer                   string
	SystemPrompt                string
	UserPrompt                  string
	MaxNewTokens                int
	Temperature                 float32
	TopP                        float32
	Seed                        int
	Language                    string
	UseInverseTextNormalization int
	Hotwords                    string
}

// For Moonshine v1, you need 4 models:
//   - preprocessor, encoder, uncached_decoder, cached_decoder
//
// For Moonshine v2, you need 2 models:
//   - encoder, merged_decoder
type OfflineMoonshineModelConfig struct {
	Preprocessor    string
	Encoder         string
	UncachedDecoder string
	CachedDecoder   string
	MergedDecoder   string
}

type OfflineQwen3ASRModelConfig struct {
	ConvFrontend string
	Encoder      string
	Decoder      string
	Tokenizer    string
	MaxTotalLen  int
	MaxNewTokens int
	Temperature  float32
	TopP         float32
	Seed         int
	Hotwords     string
}

type OfflineTdnnModelConfig struct {
	Model string
}

type OfflineSenseVoiceModelConfig struct {
	Model                       string
	Language                    string
	UseInverseTextNormalization int
}

// Configuration for offline LM.
type OfflineLMConfig struct {
	Model string  // Path to the model
	Scale float32 // scale for LM score
}

type OfflineModelConfig struct {
	Transducer       OfflineTransducerModelConfig
	Paraformer       OfflineParaformerModelConfig
	NemoCTC          OfflineNemoEncDecCtcModelConfig
	Whisper          OfflineWhisperModelConfig
	Tdnn             OfflineTdnnModelConfig
	SenseVoice       OfflineSenseVoiceModelConfig
	Moonshine        OfflineMoonshineModelConfig
	FireRedAsr       OfflineFireRedAsrModelConfig
	FunAsrNano       OfflineFunASRNanoModelConfig
	Dolphin          OfflineDolphinModelConfig
	ZipformerCtc     OfflineZipformerCtcModelConfig
	Canary           OfflineCanaryModelConfig
	WenetCtc         OfflineWenetCtcModelConfig
	Omnilingual      OfflineOmnilingualAsrCtcModelConfig
	MedAsr           OfflineMedAsrCtcModelConfig
	FireRedAsrCtc    OfflineFireRedAsrCtcModelConfig
	Qwen3ASR         OfflineQwen3ASRModelConfig
	CohereTranscribe OfflineCohereTranscribeModelConfig
	W2vBertCtc       OfflineW2vBertCtcModelConfig
	Tokens           string // Path to tokens.txt
	TokensBuf        string // Optional. In-memory content of tokens.txt
	TokensBufSize    int    // Optional. Size of TokensBuf in bytes

	// Number of threads to use for neural network computation
	NumThreads int

	// 1 to print model meta information while loading
	Debug int

	// Optional. Valid values: cpu, cuda, coreml
	Provider string

	// Optional. Specify it for faster model initialization.
	ModelType string

	ModelingUnit  string // Optional. cjkchar, bpe, cjkchar+bpe
	BpeVocab      string // Optional.
	TeleSpeechCtc string // Optional.
	Kaldi         KaldiModelConfig
}

// Configuration for the offline/non-streaming recognizer.
type OfflineRecognizerConfig struct {
	FeatConfig  FeatureConfig
	ModelConfig OfflineModelConfig
	LmConfig    OfflineLMConfig

	// Valid decoding method: greedy_search, modified_beam_search
	DecodingMethod string

	// Used only when DecodingMethod is modified_beam_search.
	MaxActivePaths      int
	HotwordsFile        string
	HotwordsScore       float32
	BlankPenalty        float32
	RuleFsts            string
	RuleFars            string
	Hr                  HomophoneReplacerConfig
	CtcFstDecoderConfig OfflineCtcFstDecoderConfig
}

// It wraps a pointer from C
type OfflineRecognizer struct {
	impl *C.struct_SherpaOnnxOfflineRecognizer
}

// It wraps a pointer from C
type OfflineStream struct {
	impl *C.struct_SherpaOnnxOfflineStream
}

// It contains recognition result of an offline stream.
type OfflineRecognizerResult struct {
	Text       string
	Tokens     []string
	Timestamps []float32
	Durations  []float32
	YsLogProbs []float32
	Lang       string
	Emotion    string
	Event      string
}

func newCOfflineRecognizerConfig(config *OfflineRecognizerConfig) *C.struct_SherpaOnnxOfflineRecognizerConfig {
	c := C.struct_SherpaOnnxOfflineRecognizerConfig{}
	c.feat_config.sample_rate = C.int(config.FeatConfig.SampleRate)
	c.feat_config.feature_dim = C.int(config.FeatConfig.FeatureDim)

	c.model_config.transducer.encoder = C.CString(config.ModelConfig.Transducer.Encoder)
	c.model_config.transducer.decoder = C.CString(config.ModelConfig.Transducer.Decoder)
	c.model_config.transducer.joiner = C.CString(config.ModelConfig.Transducer.Joiner)

	c.model_config.paraformer.model = C.CString(config.ModelConfig.Paraformer.Model)

	c.model_config.nemo_ctc.model = C.CString(config.ModelConfig.NemoCTC.Model)

	c.model_config.whisper.encoder = C.CString(config.ModelConfig.Whisper.Encoder)
	c.model_config.whisper.decoder = C.CString(config.ModelConfig.Whisper.Decoder)
	c.model_config.whisper.language = C.CString(config.ModelConfig.Whisper.Language)
	c.model_config.whisper.task = C.CString(config.ModelConfig.Whisper.Task)
	c.model_config.whisper.tail_paddings = C.int(config.ModelConfig.Whisper.TailPaddings)
	c.model_config.whisper.enable_token_timestamps = C.int(config.ModelConfig.Whisper.EnableTokenTimestamps)
	c.model_config.whisper.enable_segment_timestamps = C.int(config.ModelConfig.Whisper.EnableSegmentTimestamps)

	c.model_config.tdnn.model = C.CString(config.ModelConfig.Tdnn.Model)

	c.model_config.sense_voice.model = C.CString(config.ModelConfig.SenseVoice.Model)
	c.model_config.sense_voice.language = C.CString(config.ModelConfig.SenseVoice.Language)
	c.model_config.sense_voice.use_itn = C.int(config.ModelConfig.SenseVoice.UseInverseTextNormalization)

	c.model_config.moonshine.preprocessor = C.CString(config.ModelConfig.Moonshine.Preprocessor)
	c.model_config.moonshine.encoder = C.CString(config.ModelConfig.Moonshine.Encoder)
	c.model_config.moonshine.uncached_decoder = C.CString(config.ModelConfig.Moonshine.UncachedDecoder)
	c.model_config.moonshine.cached_decoder = C.CString(config.ModelConfig.Moonshine.CachedDecoder)
	c.model_config.moonshine.merged_decoder = C.CString(config.ModelConfig.Moonshine.MergedDecoder)

	c.model_config.fire_red_asr.encoder = C.CString(config.ModelConfig.FireRedAsr.Encoder)
	c.model_config.fire_red_asr.decoder = C.CString(config.ModelConfig.FireRedAsr.Decoder)

	c.model_config.funasr_nano.encoder_adaptor = C.CString(config.ModelConfig.FunAsrNano.EncoderAdaptor)
	c.model_config.funasr_nano.llm = C.CString(config.ModelConfig.FunAsrNano.LLM)
	c.model_config.funasr_nano.embedding = C.CString(config.ModelConfig.FunAsrNano.Embedding)
	c.model_config.funasr_nano.tokenizer = C.CString(config.ModelConfig.FunAsrNano.Tokenizer)
	c.model_config.funasr_nano.system_prompt = C.CString(config.ModelConfig.FunAsrNano.SystemPrompt)
	c.model_config.funasr_nano.user_prompt = C.CString(config.ModelConfig.FunAsrNano.UserPrompt)
	c.model_config.funasr_nano.max_new_tokens = C.int(config.ModelConfig.FunAsrNano.MaxNewTokens)
	c.model_config.funasr_nano.temperature = C.float(config.ModelConfig.FunAsrNano.Temperature)
	c.model_config.funasr_nano.top_p = C.float(config.ModelConfig.FunAsrNano.TopP)
	c.model_config.funasr_nano.seed = C.int(config.ModelConfig.FunAsrNano.Seed)
	c.model_config.funasr_nano.language = C.CString(config.ModelConfig.FunAsrNano.Language)
	c.model_config.funasr_nano.itn = C.int(config.ModelConfig.FunAsrNano.UseInverseTextNormalization)
	c.model_config.funasr_nano.hotwords = C.CString(config.ModelConfig.FunAsrNano.Hotwords)

	c.model_config.dolphin.model = C.CString(config.ModelConfig.Dolphin.Model)
	c.model_config.zipformer_ctc.model = C.CString(config.ModelConfig.ZipformerCtc.Model)

	c.model_config.canary.encoder = C.CString(config.ModelConfig.Canary.Encoder)
	c.model_config.canary.decoder = C.CString(config.ModelConfig.Canary.Decoder)
	c.model_config.canary.src_lang = C.CString(config.ModelConfig.Canary.SrcLang)
	c.model_config.canary.tgt_lang = C.CString(config.ModelConfig.Canary.TgtLang)
	c.model_config.canary.use_pnc = C.int(config.ModelConfig.Canary.UsePnc)

	c.model_config.cohere_transcribe.encoder = C.CString(config.ModelConfig.CohereTranscribe.Encoder)
	c.model_config.cohere_transcribe.decoder = C.CString(config.ModelConfig.CohereTranscribe.Decoder)
	c.model_config.cohere_transcribe.language = C.CString(config.ModelConfig.CohereTranscribe.Language)
	c.model_config.cohere_transcribe.use_punct = C.int(config.ModelConfig.CohereTranscribe.UsePunct)
	c.model_config.cohere_transcribe.use_itn = C.int(config.ModelConfig.CohereTranscribe.UseInverseTextNormalization)

	c.model_config.wenet_ctc.model = C.CString(config.ModelConfig.WenetCtc.Model)

	c.model_config.omnilingual.model = C.CString(config.ModelConfig.Omnilingual.Model)
	c.model_config.medasr.model = C.CString(config.ModelConfig.MedAsr.Model)
	c.model_config.fire_red_asr_ctc.model = C.CString(config.ModelConfig.FireRedAsrCtc.Model)

	c.model_config.qwen3_asr.conv_frontend = C.CString(config.ModelConfig.Qwen3ASR.ConvFrontend)
	c.model_config.qwen3_asr.encoder = C.CString(config.ModelConfig.Qwen3ASR.Encoder)
	c.model_config.qwen3_asr.decoder = C.CString(config.ModelConfig.Qwen3ASR.Decoder)
	c.model_config.qwen3_asr.tokenizer = C.CString(config.ModelConfig.Qwen3ASR.Tokenizer)
	c.model_config.qwen3_asr.max_total_len = C.int(config.ModelConfig.Qwen3ASR.MaxTotalLen)
	c.model_config.qwen3_asr.max_new_tokens = C.int(config.ModelConfig.Qwen3ASR.MaxNewTokens)
	c.model_config.qwen3_asr.temperature = C.float(config.ModelConfig.Qwen3ASR.Temperature)
	c.model_config.qwen3_asr.top_p = C.float(config.ModelConfig.Qwen3ASR.TopP)
	c.model_config.qwen3_asr.seed = C.int(config.ModelConfig.Qwen3ASR.Seed)
	c.model_config.qwen3_asr.hotwords = C.CString(config.ModelConfig.Qwen3ASR.Hotwords)

	c.model_config.w2v_bert_ctc.model = C.CString(config.ModelConfig.W2vBertCtc.Model)

	c.model_config.tokens = C.CString(config.ModelConfig.Tokens)

	c.model_config.tokens_buf = C.CString(config.ModelConfig.TokensBuf)

	c.model_config.tokens_buf_size = C.int(config.ModelConfig.TokensBufSize)

	c.model_config.num_threads = C.int(config.ModelConfig.NumThreads)

	c.model_config.debug = C.int(config.ModelConfig.Debug)

	c.model_config.provider = C.CString(config.ModelConfig.Provider)

	c.model_config.model_type = C.CString(config.ModelConfig.ModelType)

	c.model_config.modeling_unit = C.CString(config.ModelConfig.ModelingUnit)

	c.model_config.bpe_vocab = C.CString(config.ModelConfig.BpeVocab)

	c.model_config.telespeech_ctc = C.CString(config.ModelConfig.TeleSpeechCtc)
	c.model_config.kaldi.model_dir = C.CString(config.ModelConfig.Kaldi.ModelDir)

	c.lm_config.model = C.CString(config.LmConfig.Model)
	c.lm_config.scale = C.float(config.LmConfig.Scale)

	c.decoding_method = C.CString(config.DecodingMethod)

	c.max_active_paths = C.int(config.MaxActivePaths)

	c.hotwords_file = C.CString(config.HotwordsFile)
	c.hotwords_score = C.float(config.HotwordsScore)

	c.blank_penalty = C.float(config.BlankPenalty)

	c.rule_fsts = C.CString(config.RuleFsts)
	c.rule_fars = C.CString(config.RuleFars)

	c.hr.lexicon = C.CString(config.Hr.Lexicon)
	c.hr.rule_fsts = C.CString(config.Hr.RuleFsts)

	c.ctc_fst_decoder_config.graph = C.CString(config.CtcFstDecoderConfig.Graph)
	c.ctc_fst_decoder_config.max_active = C.int(config.CtcFstDecoderConfig.MaxActive)
	return &c
}
func freeCOfflineRecognizerConfig(c *C.struct_SherpaOnnxOfflineRecognizerConfig) {
	stringFields := []*(*C.char){
		&c.model_config.transducer.encoder,
		&c.model_config.transducer.decoder,
		&c.model_config.transducer.joiner,
		&c.model_config.paraformer.model,
		&c.model_config.nemo_ctc.model,
		&c.model_config.whisper.encoder,
		&c.model_config.whisper.decoder,
		&c.model_config.whisper.language,
		&c.model_config.whisper.task,
		&c.model_config.tdnn.model,
		&c.model_config.sense_voice.model,
		&c.model_config.sense_voice.language,
		&c.model_config.moonshine.preprocessor,
		&c.model_config.moonshine.encoder,
		&c.model_config.moonshine.uncached_decoder,
		&c.model_config.moonshine.cached_decoder,
		&c.model_config.moonshine.merged_decoder,
		&c.model_config.fire_red_asr.encoder,
		&c.model_config.fire_red_asr.decoder,
		&c.model_config.funasr_nano.encoder_adaptor,
		&c.model_config.funasr_nano.llm,
		&c.model_config.funasr_nano.embedding,
		&c.model_config.funasr_nano.tokenizer,
		&c.model_config.funasr_nano.system_prompt,
		&c.model_config.funasr_nano.user_prompt,
		&c.model_config.funasr_nano.language,
		&c.model_config.funasr_nano.hotwords,
		&c.model_config.dolphin.model,
		&c.model_config.zipformer_ctc.model,
		&c.model_config.canary.encoder,
		&c.model_config.canary.decoder,
		&c.model_config.canary.src_lang,
		&c.model_config.canary.tgt_lang,
		&c.model_config.cohere_transcribe.encoder,
		&c.model_config.cohere_transcribe.decoder,
		&c.model_config.cohere_transcribe.language,
		&c.model_config.wenet_ctc.model,
		&c.model_config.medasr.model,
		&c.model_config.fire_red_asr_ctc.model,
		&c.model_config.qwen3_asr.conv_frontend,
		&c.model_config.qwen3_asr.encoder,
		&c.model_config.qwen3_asr.decoder,
		&c.model_config.qwen3_asr.tokenizer,
		&c.model_config.qwen3_asr.hotwords,
		&c.model_config.w2v_bert_ctc.model,
		&c.model_config.omnilingual.model,
		&c.model_config.tokens,
		&c.model_config.tokens_buf,
		&c.model_config.provider,
		&c.model_config.model_type,
		&c.model_config.modeling_unit,
		&c.model_config.bpe_vocab,
		&c.model_config.telespeech_ctc,
		&c.model_config.kaldi.model_dir,
		&c.lm_config.model,
		&c.decoding_method,
		&c.hotwords_file,
		&c.rule_fsts,
		&c.rule_fars,
		&c.hr.lexicon,
		&c.hr.rule_fsts,
		&c.ctc_fst_decoder_config.graph,
	}

	for _, field := range stringFields {
		if *field != nil {
			C.free(unsafe.Pointer(*field))
			*field = nil
		}
	}
}

// Frees the internal pointer of the recognition to avoid memory leak.
func DeleteOfflineRecognizer(recognizer *OfflineRecognizer) {
	C.SherpaOnnxDestroyOfflineRecognizer(recognizer.impl)
	recognizer.impl = nil
}

// The user is responsible to invoke [DeleteOfflineRecognizer]() to free
// the returned recognizer to avoid memory leak
func NewOfflineRecognizer(config *OfflineRecognizerConfig) *OfflineRecognizer {
	c := newCOfflineRecognizerConfig(config)
	defer freeCOfflineRecognizerConfig(c)

	impl := C.SherpaOnnxCreateOfflineRecognizer(c)
	if impl == nil {
		return nil
	}
	recognizer := &OfflineRecognizer{}
	recognizer.impl = impl

	return recognizer
}

// Set new config to replace
func (r *OfflineRecognizer) SetConfig(config *OfflineRecognizerConfig) {
	c := newCOfflineRecognizerConfig(config)
	defer freeCOfflineRecognizerConfig(c)

	C.SherpaOnnxOfflineRecognizerSetConfig(r.impl, c)
}

// Frees the internal pointer of the stream to avoid memory leak.
func DeleteOfflineStream(stream *OfflineStream) {
	C.SherpaOnnxDestroyOfflineStream(stream.impl)
	stream.impl = nil
}

// The user is responsible to invoke [DeleteOfflineStream]() to free
// the returned stream to avoid memory leak
func NewOfflineStream(recognizer *OfflineRecognizer) *OfflineStream {
	stream := &OfflineStream{}
	stream.impl = C.SherpaOnnxCreateOfflineStream(recognizer.impl)
	return stream
}

// Input audio samples for the offline stream.
// Please only call it once. That is, input all samples at once.
//
// sampleRate is the sample rate of the input audio samples. If it is different
// from the value expected by the feature extractor, we will do resampling inside.
//
// samples contains the actual audio samples. Each sample is in the range [-1, 1].
func (s *OfflineStream) AcceptWaveform(sampleRate int, samples []float32) {
	C.SherpaOnnxAcceptWaveformOffline(s.impl, C.int(sampleRate), (*C.float)(&samples[0]), C.int(len(samples)))
}

// Set a key-value option on the offline stream.
// This provides a generic mechanism for passing per-stream runtime parameters
// to the recognizer (e.g., "task", "prompt").
func (s *OfflineStream) SetOption(key string, value string) {
	cKey := C.CString(key)
	defer C.free(unsafe.Pointer(cKey))
	cValue := C.CString(value)
	defer C.free(unsafe.Pointer(cValue))
	C.SherpaOnnxOfflineStreamSetOption(s.impl, cKey, cValue)
}

// Get a key-value option from the offline stream.
// Returns an empty string if the option is not set.
func (s *OfflineStream) GetOption(key string) string {
	cKey := C.CString(key)
	defer C.free(unsafe.Pointer(cKey))
	return C.GoString(C.SherpaOnnxOfflineStreamGetOption(s.impl, cKey))
}

// Check whether the given option exists in the offline stream.
// Return true if the option exists. Return false otherwise.
func (s *OfflineStream) HasOption(key string) bool {
	cKey := C.CString(key)
	defer C.free(unsafe.Pointer(cKey))
	return C.SherpaOnnxOfflineStreamHasOption(s.impl, cKey) == 1
}

// Decode the offline stream.
func (recognizer *OfflineRecognizer) Decode(s *OfflineStream) {
	C.SherpaOnnxDecodeOfflineStream(recognizer.impl, s.impl)
}

// Decode multiple streams in parallel, i.e., in batch.
func (recognizer *OfflineRecognizer) DecodeStreams(s []*OfflineStream) {
	ss := make([]*C.struct_SherpaOnnxOfflineStream, len(s))
	for i, v := range s {
		ss[i] = v.impl
	}

	C.SherpaOnnxDecodeMultipleOfflineStreams(recognizer.impl, &ss[0], C.int(len(s)))
}

// Get the recognition result of the offline stream.
func (s *OfflineStream) GetResult() *OfflineRecognizerResult {
	p := C.SherpaOnnxGetOfflineStreamResult(s.impl)
	defer C.SherpaOnnxDestroyOfflineRecognizerResult(p)
	n := int(p.count)
	result := &OfflineRecognizerResult{}
	result.Text = C.GoString(p.text)
	result.Lang = C.GoString(p.lang)
	result.Emotion = C.GoString(p.emotion)
	result.Event = C.GoString(p.event)
	if n == 0 {
		return result
	}
	result.Tokens = make([]string, n)
	tokens := unsafe.Slice(p.tokens_arr, n)
	for i := 0; i < n; i++ {
		result.Tokens[i] = C.GoString(tokens[i])
	}
	if p.timestamps != nil {
		result.Timestamps = make([]float32, n)
		timestamps := unsafe.Slice(p.timestamps, n)
		for i := 0; i < n; i++ {
			result.Timestamps[i] = float32(timestamps[i])
		}
	}
	if p.durations != nil {
		result.Durations = make([]float32, n)
		durations := unsafe.Slice(p.durations, n)
		for i := 0; i < n; i++ {
			result.Durations[i] = float32(durations[i])
		}
	}
	if p.ys_log_probs != nil {
		result.YsLogProbs = make([]float32, n)
		ys_log_probs := unsafe.Slice(p.ys_log_probs, n)
		for i := 0; i < n; i++ {
			result.YsLogProbs[i] = float32(ys_log_probs[i])
		}
	}
	return result
}

// Configuration for offline/non-streaming text-to-speech (TTS).
//
// Please refer to
// https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/index.html
// to download pre-trained models
type OfflineTtsVitsModelConfig struct {
	Model       string  // Path to the VITS onnx model
	Lexicon     string  // Path to lexicon.txt
	Tokens      string  // Path to tokens.txt
	DataDir     string  // Deprecated. Ignored. Use Lexicon or phoneme_codepoints instead.
	NoiseScale  float32 // noise scale for vits models. Please use 0.667 in general
	NoiseScaleW float32 // noise scale for vits models. Please use 0.8 in general
	LengthScale float32 // Please use 1.0 in general. Smaller -> Faster speech speed. Larger -> Slower speech speed
	DictDir     string  // unused
}

type OfflineTtsMatchaModelConfig struct {
	AcousticModel string  // Path to the acoustic model for MatchaTTS
	Vocoder       string  // Path to the vocoder model for MatchaTTS
	Lexicon       string  // Path to lexicon.txt
	Tokens        string  // Path to tokens.txt
	DataDir       string  // Deprecated. Ignored. Use Lexicon or PhonemeCodepoints instead.
	NoiseScale    float32 // noise scale for matcha models. Please use 1.0 in general
	LengthScale   float32 // Please use 1.0 in general. Smaller -> Faster speech speed. Larger -> Slower speech speed
	DictDir       string  // unused
}

type OfflineTtsKokoroModelConfig struct {
	Model       string  // Path to the model for kokoro
	Voices      string  // Path to the voices.bin for kokoro
	Tokens      string  // Path to tokens.txt
	DataDir     string  // Deprecated. Ignored. Use Lexicon or phoneme_codepoints instead.
	DictDir     string  // unused
	Lexicon     string  // Path to lexicon files
	Lang        string  // Example: es for Spanish, fr-fr for French. Can be empty
	LengthScale float32 // Please use 1.0 in general. Smaller -> Faster speech speed. Larger -> Slower speech speed
}

type OfflineTtsKittenModelConfig struct {
	Model       string  // Path to the model for kitten
	Voices      string  // Path to the voices.bin for kitten
	Tokens      string  // Path to tokens.txt
	DataDir     string  // Deprecated. Ignored. Use Lexicon or PhonemeCodepoints instead.
	LengthScale float32 // Please use 1.0 in general. Smaller -> Faster speech speed. Larger -> Slower speech speed
	Lexicon     string  // Path to lexicon.txt
}

type OfflineTtsPocketModelConfig struct {
	LmFlow                      string // lm_flow
	LmMain                      string // lm_main
	Encoder                     string // encoder
	Decoder                     string // decoder
	TextConditioner             string // text_conditioner
	VocabJson                   string // vocab_json
	TokenScoresJson             string // token_scores_json
	VoiceEmbeddingCacheCapacity int    // voice_embedding_cache_capacity
}

type OfflineTtsZipvoiceModelConfig struct {
	Tokens  string // Path to tokens.txt for ZipVoice
	Encoder string // Path to text encoder (e.g. encoder.onnx)
	Decoder string // Path to flow-matching decoder (e.g. fm_decoder.onnx)
	DataDir string // Deprecated. Ignored. Use Lexicon or Tokens instead. (ZipVoice does not support PhonemeCodepoints.)
	Lexicon string // Path to lexicon.txt (needed for zh)
	Vocoder string // Path to vocoder (e.g. vocos_24khz.onnx)

	FeatScale     float32 // Feature scale
	TShift        float32 // t-shift (<1 shifts to smaller t)
	TargetRms     float32 // Target RMS for speech normalization
	GuidanceScale float32 // CFG scale
}

type OfflineTtsSupertonicModelConfig struct {
	DurationPredictor string // Path to duration_predictor.onnx
	TextEncoder       string // Path to text_encoder.onnx
	VectorEstimator   string // Path to vector_estimator.onnx
	Vocoder           string // Path to vocoder.onnx
	TtsJson           string // Path to tts.json
	UnicodeIndexer    string // Path to unicode_indexer.bin
	VoiceStyle        string // Path to voice.bin
}

type OfflineTtsModelConfig struct {
	Vits       OfflineTtsVitsModelConfig
	Matcha     OfflineTtsMatchaModelConfig
	Kokoro     OfflineTtsKokoroModelConfig
	Kitten     OfflineTtsKittenModelConfig
	Zipvoice   OfflineTtsZipvoiceModelConfig
	Pocket     OfflineTtsPocketModelConfig
	Supertonic OfflineTtsSupertonicModelConfig

	// Number of threads to use for neural network computation
	NumThreads int

	// 1 to print model meta information while loading
	Debug int

	// Optional. Valid values: cpu, cuda, coreml
	Provider string
}

type OfflineTtsConfig struct {
	Model           OfflineTtsModelConfig
	RuleFsts        string
	RuleFars        string
	MaxNumSentences int
	SilenceScale    float32
}

type GeneratedAudio struct {
	// Normalized samples in the range [-1, 1]
	Samples []float32

	SampleRate int
}

type GenerationConfig struct {
	SilenceScale float32
	Speed        float32
	Sid          int

	ReferenceAudio      []float32
	ReferenceSampleRate int
	ReferenceText       string

	NumSteps int

	// Opaque JSON passed directly to C
	Extra json.RawMessage

	// Pre-phonemized input as Unicode codepoints. Each inner slice is one
	// sentence. When set, it is used in place of the text argument; leave
	// empty to use text with a lexicon.
	//
	// Phonemize the text yourself, e.g., with
	// https://github.com/csukuangfj/piper-phonemize-go
	//
	// Mutually exclusive with Tokens.
	PhonemeCodepoints [][]int32

	// Pre-tokenized input, e.g., Chinese pinyin like "zhong1". Each inner
	// slice is one sentence.
	//
	// Mutually exclusive with PhonemeCodepoints.
	Tokens [][]string
}

// The offline tts class. It wraps a pointer from C.
type OfflineTts struct {
	impl *C.struct_SherpaOnnxOfflineTts
}

type sherpaOnnxGeneratedAudioCallbackWithArg func(samples []float32) bool

//export _cgoGeneratedAudioCallback
func _cgoGeneratedAudioCallback(
	samples *C.float,
	n C.int32_t,
	arg unsafe.Pointer,
) C.int32_t {

	h := *(*cgo.Handle)(arg)
	cb := h.Value().(sherpaOnnxGeneratedAudioCallbackWithArg)

	nn := int(n)
	arr := unsafe.Slice(
		(*float32)(unsafe.Pointer(samples)),
		nn,
	)

	all := make([]float32, nn)
	copy(all, arr)

	// Prevent panics from crossing the C boundary
	var ret bool
	func() {
		defer func() {
			if r := recover(); r != nil {
				ret = false
			}
		}()
		ret = cb(all)
	}()

	if ret {
		return 1
	}
	return 0
}

type sherpaOnnxGeneratedAudioProgressCallbackWithArg func(samples []float32, p float32) bool

//export _cgoGeneratedAudioProgressCallback
func _cgoGeneratedAudioProgressCallback(
	samples *C.float,
	n C.int32_t,
	p C.float,
	arg unsafe.Pointer,
) C.int32_t {

	h := *(*cgo.Handle)(arg)
	cb := h.Value().(sherpaOnnxGeneratedAudioProgressCallbackWithArg)

	nn := int(n)
	arr := unsafe.Slice(
		(*float32)(unsafe.Pointer(samples)),
		nn,
	)

	all := make([]float32, nn)
	copy(all, arr)

	// Prevent panics from crossing the C boundary
	var ret bool
	func() {
		defer func() {
			if r := recover(); r != nil {
				ret = false
			}
		}()
		ret = cb(all, float32(p))
	}()

	if ret {
		return 1
	}
	return 0
}

// Free the internal pointer inside the tts to avoid memory leak.
func DeleteOfflineTts(tts *OfflineTts) {
	C.SherpaOnnxDestroyOfflineTts(tts.impl)
	tts.impl = nil
}

// The user is responsible to invoke [DeleteOfflineTts]() to free
// the returned tts to avoid memory leak
func NewOfflineTts(config *OfflineTtsConfig) *OfflineTts {
	c := C.struct_SherpaOnnxOfflineTtsConfig{}

	c.rule_fsts = C.CString(config.RuleFsts)
	defer C.free(unsafe.Pointer(c.rule_fsts))

	c.rule_fars = C.CString(config.RuleFars)
	defer C.free(unsafe.Pointer(c.rule_fars))

	c.max_num_sentences = C.int(config.MaxNumSentences)
	c.silence_scale = C.float(config.SilenceScale)

	// vits
	c.model.vits.model = C.CString(config.Model.Vits.Model)
	defer C.free(unsafe.Pointer(c.model.vits.model))

	c.model.vits.lexicon = C.CString(config.Model.Vits.Lexicon)
	defer C.free(unsafe.Pointer(c.model.vits.lexicon))

	c.model.vits.tokens = C.CString(config.Model.Vits.Tokens)
	defer C.free(unsafe.Pointer(c.model.vits.tokens))

	c.model.vits.data_dir = C.CString(config.Model.Vits.DataDir)
	defer C.free(unsafe.Pointer(c.model.vits.data_dir))

	c.model.vits.noise_scale = C.float(config.Model.Vits.NoiseScale)
	c.model.vits.noise_scale_w = C.float(config.Model.Vits.NoiseScaleW)
	c.model.vits.length_scale = C.float(config.Model.Vits.LengthScale)

	// matcha
	c.model.matcha.acoustic_model = C.CString(config.Model.Matcha.AcousticModel)
	defer C.free(unsafe.Pointer(c.model.matcha.acoustic_model))

	c.model.matcha.vocoder = C.CString(config.Model.Matcha.Vocoder)
	defer C.free(unsafe.Pointer(c.model.matcha.vocoder))

	c.model.matcha.lexicon = C.CString(config.Model.Matcha.Lexicon)
	defer C.free(unsafe.Pointer(c.model.matcha.lexicon))

	c.model.matcha.tokens = C.CString(config.Model.Matcha.Tokens)
	defer C.free(unsafe.Pointer(c.model.matcha.tokens))

	c.model.matcha.data_dir = C.CString(config.Model.Matcha.DataDir)
	defer C.free(unsafe.Pointer(c.model.matcha.data_dir))

	c.model.matcha.noise_scale = C.float(config.Model.Matcha.NoiseScale)
	c.model.matcha.length_scale = C.float(config.Model.Matcha.LengthScale)

	// kokoro
	c.model.kokoro.model = C.CString(config.Model.Kokoro.Model)
	defer C.free(unsafe.Pointer(c.model.kokoro.model))

	c.model.kokoro.voices = C.CString(config.Model.Kokoro.Voices)
	defer C.free(unsafe.Pointer(c.model.kokoro.voices))

	c.model.kokoro.tokens = C.CString(config.Model.Kokoro.Tokens)
	defer C.free(unsafe.Pointer(c.model.kokoro.tokens))

	c.model.kokoro.data_dir = C.CString(config.Model.Kokoro.DataDir)
	defer C.free(unsafe.Pointer(c.model.kokoro.data_dir))

	c.model.kokoro.lexicon = C.CString(config.Model.Kokoro.Lexicon)
	defer C.free(unsafe.Pointer(c.model.kokoro.lexicon))

	c.model.kokoro.lang = C.CString(config.Model.Kokoro.Lang)
	defer C.free(unsafe.Pointer(c.model.kokoro.lang))

	c.model.kokoro.length_scale = C.float(config.Model.Kokoro.LengthScale)

	// kitten
	c.model.kitten.model = C.CString(config.Model.Kitten.Model)
	defer C.free(unsafe.Pointer(c.model.kitten.model))

	c.model.kitten.voices = C.CString(config.Model.Kitten.Voices)
	defer C.free(unsafe.Pointer(c.model.kitten.voices))

	c.model.kitten.tokens = C.CString(config.Model.Kitten.Tokens)
	defer C.free(unsafe.Pointer(c.model.kitten.tokens))

	c.model.kitten.data_dir = C.CString(config.Model.Kitten.DataDir)
	defer C.free(unsafe.Pointer(c.model.kitten.data_dir))

	c.model.kitten.length_scale = C.float(config.Model.Kitten.LengthScale)

	c.model.kitten.lexicon = C.CString(config.Model.Kitten.Lexicon)
	defer C.free(unsafe.Pointer(c.model.kitten.lexicon))

	// zipvoice
	c.model.zipvoice.tokens = C.CString(config.Model.Zipvoice.Tokens)
	defer C.free(unsafe.Pointer(c.model.zipvoice.tokens))

	c.model.zipvoice.encoder = C.CString(config.Model.Zipvoice.Encoder)
	defer C.free(unsafe.Pointer(c.model.zipvoice.encoder))

	c.model.zipvoice.decoder = C.CString(config.Model.Zipvoice.Decoder)
	defer C.free(unsafe.Pointer(c.model.zipvoice.decoder))

	c.model.zipvoice.vocoder = C.CString(config.Model.Zipvoice.Vocoder)
	defer C.free(unsafe.Pointer(c.model.zipvoice.vocoder))

	c.model.zipvoice.data_dir = C.CString(config.Model.Zipvoice.DataDir)
	defer C.free(unsafe.Pointer(c.model.zipvoice.data_dir))

	c.model.zipvoice.lexicon = C.CString(config.Model.Zipvoice.Lexicon)
	defer C.free(unsafe.Pointer(c.model.zipvoice.lexicon))

	c.model.zipvoice.feat_scale = C.float(config.Model.Zipvoice.FeatScale)
	c.model.zipvoice.t_shift = C.float(config.Model.Zipvoice.TShift)
	c.model.zipvoice.target_rms = C.float(config.Model.Zipvoice.TargetRms)
	c.model.zipvoice.guidance_scale = C.float(config.Model.Zipvoice.GuidanceScale)

	// pocket
	c.model.pocket.lm_flow = C.CString(config.Model.Pocket.LmFlow)
	defer C.free(unsafe.Pointer(c.model.pocket.lm_flow))

	c.model.pocket.lm_main = C.CString(config.Model.Pocket.LmMain)
	defer C.free(unsafe.Pointer(c.model.pocket.lm_main))

	c.model.pocket.encoder = C.CString(config.Model.Pocket.Encoder)
	defer C.free(unsafe.Pointer(c.model.pocket.encoder))

	c.model.pocket.decoder = C.CString(config.Model.Pocket.Decoder)
	defer C.free(unsafe.Pointer(c.model.pocket.decoder))

	c.model.pocket.text_conditioner = C.CString(config.Model.Pocket.TextConditioner)
	defer C.free(unsafe.Pointer(c.model.pocket.text_conditioner))

	c.model.pocket.vocab_json = C.CString(config.Model.Pocket.VocabJson)
	defer C.free(unsafe.Pointer(c.model.pocket.vocab_json))

	c.model.pocket.token_scores_json = C.CString(config.Model.Pocket.TokenScoresJson)
	defer C.free(unsafe.Pointer(c.model.pocket.token_scores_json))

	c.model.pocket.voice_embedding_cache_capacity = C.int(config.Model.Pocket.VoiceEmbeddingCacheCapacity)

	// supertonic
	c.model.supertonic.duration_predictor = C.CString(config.Model.Supertonic.DurationPredictor)
	defer C.free(unsafe.Pointer(c.model.supertonic.duration_predictor))

	c.model.supertonic.text_encoder = C.CString(config.Model.Supertonic.TextEncoder)
	defer C.free(unsafe.Pointer(c.model.supertonic.text_encoder))

	c.model.supertonic.vector_estimator = C.CString(config.Model.Supertonic.VectorEstimator)
	defer C.free(unsafe.Pointer(c.model.supertonic.vector_estimator))

	c.model.supertonic.vocoder = C.CString(config.Model.Supertonic.Vocoder)
	defer C.free(unsafe.Pointer(c.model.supertonic.vocoder))

	c.model.supertonic.tts_json = C.CString(config.Model.Supertonic.TtsJson)
	defer C.free(unsafe.Pointer(c.model.supertonic.tts_json))

	c.model.supertonic.unicode_indexer = C.CString(config.Model.Supertonic.UnicodeIndexer)
	defer C.free(unsafe.Pointer(c.model.supertonic.unicode_indexer))

	c.model.supertonic.voice_style = C.CString(config.Model.Supertonic.VoiceStyle)
	defer C.free(unsafe.Pointer(c.model.supertonic.voice_style))

	c.model.num_threads = C.int(config.Model.NumThreads)
	c.model.debug = C.int(config.Model.Debug)

	c.model.provider = C.CString(config.Model.Provider)
	defer C.free(unsafe.Pointer(c.model.provider))

	impl := C.SherpaOnnxCreateOfflineTts(&c)
	if impl == nil {
		return nil
	}
	tts := &OfflineTts{}
	tts.impl = impl
	return tts
}

func (tts *OfflineTts) NumSpeakers() int {
	return int(C.SherpaOnnxOfflineTtsNumSpeakers(tts.impl))
}

func (tts *OfflineTts) SampleRate() int {
	return int(C.SherpaOnnxOfflineTtsSampleRate(tts.impl))
}

// Lang returns the language/voice of the model, e.g., "en-us".
// It returns an empty string if such information is not available.
func (tts *OfflineTts) Lang() string {
	p := C.SherpaOnnxOfflineTtsLang(tts.impl)
	if p == nil {
		return ""
	}
	defer C.SherpaOnnxDestroyOfflineTtsLang(p)
	return C.GoString(p)
}

func (tts *OfflineTts) Generate(text string, sid int, speed float32) *GeneratedAudio {
	s := C.CString(text)
	defer C.free(unsafe.Pointer(s))

	var cCfg C.struct_SherpaOnnxGenerationConfig
	cCfg.sid = C.int(sid)
	cCfg.speed = C.float(speed)

	audio := C.SherpaOnnxOfflineTtsGenerateWithConfig(tts.impl, s, &cCfg, nil, nil)

	if audio == nil {
		return nil
	}

	defer C.SherpaOnnxDestroyOfflineTtsGeneratedAudio(audio)

	ans := &GeneratedAudio{}
	ans.SampleRate = int(audio.sample_rate)
	n := int(audio.n)
	ans.Samples = make([]float32, n)

	// see https://stackoverflow.com/questions/48756732/what-does-1-30c-yourtype-do-exactly-in-cgo
	// :n:n means 0:n:n, means low:high:capacity
	samples := unsafe.Slice(
		(*float32)(unsafe.Pointer(audio.samples)),
		n,
	)

	copy(ans.Samples, samples)

	return ans
}

// Deprecated: Use GenerateWithConfig() instead.
func (tts *OfflineTts) GenerateWithZipvoice(
	text, promptText string,
	promptSamples []float32,
	promptSampleRate int,
	speed float32,
	numSteps int,
) *GeneratedAudio {
	cfg := &GenerationConfig{
		Speed:               speed,
		NumSteps:            numSteps,
		ReferenceAudio:      promptSamples,
		ReferenceSampleRate: promptSampleRate,
		ReferenceText:       promptText,
	}
	return tts.GenerateWithConfig(text, cfg, nil)
}

func (tts *OfflineTts) GenerateWithCallback(
	text string,
	sid int,
	speed float32,
	cb sherpaOnnxGeneratedAudioCallbackWithArg,
) *GeneratedAudio {
	cfg := &GenerationConfig{
		Speed: speed,
		Sid:   sid,
	}

	var pcb sherpaOnnxGeneratedAudioProgressCallbackWithArg
	if cb != nil {
		pcb = func(samples []float32, _ float32) bool {
			return cb(samples)
		}
	}

	return tts.GenerateWithConfig(text, cfg, pcb)
}

func (tts *OfflineTts) GenerateWithProgressCallback(
	text string,
	sid int,
	speed float32,
	cb sherpaOnnxGeneratedAudioProgressCallbackWithArg,
) *GeneratedAudio {
	s := C.CString(text)
	defer C.free(unsafe.Pointer(s))

	var cCfg C.struct_SherpaOnnxGenerationConfig
	cCfg.sid = C.int(sid)
	cCfg.speed = C.float(speed)

	var audio *C.struct_SherpaOnnxGeneratedAudio

	if cb != nil {
		h := cgo.NewHandle(cb)
		defer h.Delete()

		audio = C.SherpaOnnxOfflineTtsGenerateWithConfig(
			tts.impl,
			s,
			&cCfg,
			C.SherpaOnnxGeneratedAudioProgressCallbackWithArg(
				C._cgoGeneratedAudioProgressCallback,
			),
			unsafe.Pointer(&h),
		)
	} else {
		audio = C.SherpaOnnxOfflineTtsGenerateWithConfig(
			tts.impl,
			s,
			&cCfg,
			nil,
			nil,
		)
	}

	if audio == nil {
		return nil
	}
	defer C.SherpaOnnxDestroyOfflineTtsGeneratedAudio(audio)

	n := int(audio.n)
	samples := unsafe.Slice(
		(*float32)(unsafe.Pointer(audio.samples)),
		n,
	)

	ans := &GeneratedAudio{
		SampleRate: int(audio.sample_rate),
		Samples:    make([]float32, n),
	}
	copy(ans.Samples, samples)

	return ans
}

func (tts *OfflineTts) GenerateWithConfig(
	text string,
	cfg *GenerationConfig,
	cb sherpaOnnxGeneratedAudioProgressCallbackWithArg,
) *GeneratedAudio {
	if cfg == nil {
		cfg = &GenerationConfig{}
	}

	cText := C.CString(text)
	defer C.free(unsafe.Pointer(cText))

	var cCfg C.struct_SherpaOnnxGenerationConfig
	cCfg.silence_scale = C.float(cfg.SilenceScale)
	cCfg.speed = C.float(cfg.Speed)
	cCfg.sid = C.int(cfg.Sid)
	cCfg.num_steps = C.int(cfg.NumSteps)

	var cReferenceAudio *C.float
	if len(cfg.ReferenceAudio) > 0 {
		cReferenceAudio = (*C.float)(C.malloc(C.size_t(len(cfg.ReferenceAudio)) * C.size_t(unsafe.Sizeof(C.float(0)))))
		slice := unsafe.Slice((*C.float)(unsafe.Pointer(cReferenceAudio)), len(cfg.ReferenceAudio))
		for i, v := range cfg.ReferenceAudio {
			slice[i] = C.float(v)
		}
		cCfg.reference_audio = cReferenceAudio
		cCfg.reference_audio_len = C.int(len(cfg.ReferenceAudio))
		cCfg.reference_sample_rate = C.int(cfg.ReferenceSampleRate)
		defer C.free(unsafe.Pointer(cReferenceAudio)) // free after use
	}

	// Reference text
	if cfg.ReferenceText != "" {
		cCfg.reference_text = C.CString(cfg.ReferenceText)
		defer C.free(unsafe.Pointer(cCfg.reference_text))
	}

	var cExtra *C.char

	if len(cfg.Extra) > 0 {
		cExtra = C.CString(string(cfg.Extra)) // copy Go slice to C memory
		defer C.free(unsafe.Pointer(cExtra))  // free after use
	}

	cCfg.extra = cExtra

	// Flatten PhonemeCodepoints; the C API takes a flat array plus the
	// length of each sentence. The arrays are allocated in C memory to
	// follow the cgo pointer rules and are freed after use.
	if len(cfg.PhonemeCodepoints) > 0 {
		numCodepoints := 0
		for _, sentence := range cfg.PhonemeCodepoints {
			numCodepoints += len(sentence)
		}
		if numCodepoints > 0 {
			cFlatCodepoints := (*C.int32_t)(C.malloc(C.size_t(numCodepoints) * C.size_t(unsafe.Sizeof(C.int32_t(0)))))
			defer C.free(unsafe.Pointer(cFlatCodepoints))
			cCodepointLens := (*C.int32_t)(C.malloc(C.size_t(len(cfg.PhonemeCodepoints)) * C.size_t(unsafe.Sizeof(C.int32_t(0)))))
			defer C.free(unsafe.Pointer(cCodepointLens))

			flat := unsafe.Slice(cFlatCodepoints, numCodepoints)
			lens := unsafe.Slice(cCodepointLens, len(cfg.PhonemeCodepoints))
			k := 0
			for i, sentence := range cfg.PhonemeCodepoints {
				for _, cp := range sentence {
					flat[k] = C.int32_t(cp)
					k++
				}
				lens[i] = C.int32_t(len(sentence))
			}

			cCfg.phoneme_codepoints = cFlatCodepoints
			cCfg.phoneme_codepoints_lens = cCodepointLens
			cCfg.phoneme_codepoints_num_sentences = C.int32_t(len(cfg.PhonemeCodepoints))
		}
	}

	// Flatten Tokens; the C API takes a flat array plus the length of each
	// sentence. Same C-memory allocation as above; the token strings are
	// copied to C memory and freed after use.
	if len(cfg.Tokens) > 0 {
		numTokens := 0
		for _, sentence := range cfg.Tokens {
			numTokens += len(sentence)
		}
		if numTokens > 0 {
			cFlatTokens := (**C.char)(C.malloc(C.size_t(numTokens) * C.size_t(unsafe.Sizeof(uintptr(0)))))
			defer C.free(unsafe.Pointer(cFlatTokens))
			cTokenLens := (*C.int32_t)(C.malloc(C.size_t(len(cfg.Tokens)) * C.size_t(unsafe.Sizeof(C.int32_t(0)))))
			defer C.free(unsafe.Pointer(cTokenLens))

			flat := unsafe.Slice(cFlatTokens, numTokens)
			lens := unsafe.Slice(cTokenLens, len(cfg.Tokens))
			k := 0
			for i, sentence := range cfg.Tokens {
				for _, tok := range sentence {
					s := C.CString(tok)
					defer C.free(unsafe.Pointer(s))
					flat[k] = s
					k++
				}
				lens[i] = C.int32_t(len(sentence))
			}

			cCfg.tokens = cFlatTokens
			cCfg.tokens_lens = cTokenLens
			cCfg.tokens_num_sentences = C.int32_t(len(cfg.Tokens))
		}
	}

	var audio *C.struct_SherpaOnnxGeneratedAudio
	if cb != nil {
		h := cgo.NewHandle(cb)
		defer h.Delete()

		audio = C.SherpaOnnxOfflineTtsGenerateWithConfig(
			tts.impl,
			cText,
			&cCfg,
			C.SherpaOnnxGeneratedAudioProgressCallbackWithArg(
				C._cgoGeneratedAudioProgressCallback,
			),
			unsafe.Pointer(&h),
		)
	} else {
		audio = C.SherpaOnnxOfflineTtsGenerateWithConfig(
			tts.impl,
			cText,
			&cCfg,
			nil,
			nil,
		)
	}

	if audio == nil {
		return nil
	}
	defer C.SherpaOnnxDestroyOfflineTtsGeneratedAudio(audio)

	n := int(audio.n)
	arr := unsafe.Slice(
		(*float32)(unsafe.Pointer(audio.samples)),
		n,
	)

	ans := &GeneratedAudio{
		SampleRate: int(audio.sample_rate),
		Samples:    make([]float32, n),
	}
	copy(ans.Samples, arr)

	return ans
}

func (audio *GeneratedAudio) Save(filename string) bool {
	s := C.CString(filename)
	defer C.free(unsafe.Pointer(s))

	ok := int(C.SherpaOnnxWriteWave((*C.float)(&audio.Samples[0]), C.int(len(audio.Samples)), C.int(audio.SampleRate), s))

	return ok == 1
}

func (audio *GeneratedAudio) ToBuffer() []byte {
	// Similar to Save(): it writes the wave to an allocated buffer;
	// Uses the C API: SHERPA_ONNX_API void SherpaOnnxWriteWaveToBuffer(const float *samples, int32_t n, int32_t sample_rate, char *buffer);
	n := len(audio.Samples)
	if n == 0 {
		return nil
	}
	fs := C.SherpaOnnxWaveFileSize(C.int(n)) // SHERPA_ONNX_API int64_t SherpaOnnxWaveFileSize(int32_t n_samples);
	buf := make([]byte, fs)
	C.SherpaOnnxWriteWaveToBuffer((*C.float)(&audio.Samples[0]), C.int(n), C.int(audio.SampleRate), (*C.char)(unsafe.Pointer(&buf[0])))
	return buf
}

// ============================================================
// For VAD
// ============================================================
type SileroVadModelConfig struct {
	Model              string
	Threshold          float32
	MinSilenceDuration float32
	MinSpeechDuration  float32
	WindowSize         int
	MaxSpeechDuration  float32
}

type TenVadModelConfig struct {
	Model              string
	Threshold          float32
	MinSilenceDuration float32
	MinSpeechDuration  float32
	WindowSize         int
	MaxSpeechDuration  float32
}

type FireRedVadModelConfig struct {
	Model              string
	Threshold          float32
	MinSilenceDuration float32
	MinSpeechDuration  float32
	MaxSpeechDuration  float32
}

// VadModelConfig configures exactly one of SileroVad, TenVad, or FireRedVad.
// Zero window sizes use the model defaults; input chunks need not match them.
type VadModelConfig struct {
	SileroVad SileroVadModelConfig
	TenVad    TenVadModelConfig
	// Deprecated: SampleRate is ignored. Use VoiceActivityDetector.SampleRate.
	SampleRate int
	NumThreads int
	Provider   string
	Debug      int
	FireRedVad FireRedVadModelConfig
}

type CircularBuffer struct {
	impl *C.struct_SherpaOnnxCircularBuffer
}

func DeleteCircularBuffer(buffer *CircularBuffer) {
	C.SherpaOnnxDestroyCircularBuffer(buffer.impl)
	buffer.impl = nil
}

func NewCircularBuffer(capacity int) *CircularBuffer {
	circularBuffer := &CircularBuffer{}
	circularBuffer.impl = C.SherpaOnnxCreateCircularBuffer(C.int(capacity))
	return circularBuffer
}

func (buffer *CircularBuffer) Push(samples []float32) {
	C.SherpaOnnxCircularBufferPush(buffer.impl, (*C.float)(&samples[0]), C.int(len(samples)))
}

func (buffer *CircularBuffer) Get(start int64, n int) []float32 {
	samples := C.SherpaOnnxCircularBufferGet(buffer.impl, C.int64_t(start), C.int(n))
	defer C.SherpaOnnxCircularBufferFree(samples)

	result := make([]float32, n)

	p := unsafe.Slice(samples, n)
	for i := 0; i < n; i++ {
		result[i] = float32(p[i])
	}

	return result
}

func (buffer *CircularBuffer) Pop(n int) {
	C.SherpaOnnxCircularBufferPop(buffer.impl, C.int(n))
}

func (buffer *CircularBuffer) Size() int {
	return int(C.SherpaOnnxCircularBufferSize(buffer.impl))
}

func (buffer *CircularBuffer) Head() int64 {
	return int64(C.SherpaOnnxCircularBufferHead(buffer.impl))
}

func (buffer *CircularBuffer) Reset() {
	C.SherpaOnnxCircularBufferReset(buffer.impl)
}

type SpeechSegment struct {
	Start   int64
	Samples []float32
}

type VoiceActivityDetector struct {
	impl          *C.struct_SherpaOnnxVoiceActivityDetector
	defaultStream *OnlineStream
}

func NewVoiceActivityDetector(config *VadModelConfig, bufferSizeInSeconds float32) *VoiceActivityDetector {
	c := C.struct_SherpaOnnxVadModelConfig{}

	c.silero_vad.model = C.CString(config.SileroVad.Model)
	defer C.free(unsafe.Pointer(c.silero_vad.model))

	c.silero_vad.threshold = C.float(config.SileroVad.Threshold)
	c.silero_vad.min_silence_duration = C.float(config.SileroVad.MinSilenceDuration)
	c.silero_vad.min_speech_duration = C.float(config.SileroVad.MinSpeechDuration)
	c.silero_vad.window_size = C.int(config.SileroVad.WindowSize)
	c.silero_vad.max_speech_duration = C.float(config.SileroVad.MaxSpeechDuration)

	c.ten_vad.model = C.CString(config.TenVad.Model)
	defer C.free(unsafe.Pointer(c.ten_vad.model))

	c.ten_vad.threshold = C.float(config.TenVad.Threshold)
	c.ten_vad.min_silence_duration = C.float(config.TenVad.MinSilenceDuration)
	c.ten_vad.min_speech_duration = C.float(config.TenVad.MinSpeechDuration)
	c.ten_vad.window_size = C.int(config.TenVad.WindowSize)
	c.ten_vad.max_speech_duration = C.float(config.TenVad.MaxSpeechDuration)

	c.num_threads = C.int(config.NumThreads)
	c.provider = C.CString(config.Provider)
	defer C.free(unsafe.Pointer(c.provider))

	c.debug = C.int(config.Debug)

	c.fire_red_vad.model = C.CString(config.FireRedVad.Model)
	defer C.free(unsafe.Pointer(c.fire_red_vad.model))
	c.fire_red_vad.threshold = C.float(config.FireRedVad.Threshold)
	c.fire_red_vad.min_silence_duration = C.float(config.FireRedVad.MinSilenceDuration)
	c.fire_red_vad.min_speech_duration = C.float(config.FireRedVad.MinSpeechDuration)
	c.fire_red_vad.max_speech_duration = C.float(config.FireRedVad.MaxSpeechDuration)

	impl := C.SherpaOnnxCreateVoiceActivityDetector(&c, C.float(bufferSizeInSeconds))
	if impl == nil {
		return nil
	}
	vad := &VoiceActivityDetector{impl: impl}
	vad.defaultStream = vad.CreateStream()
	if vad.defaultStream == nil {
		C.SherpaOnnxDestroyVoiceActivityDetector(impl)
		return nil
	}
	return vad
}

func DeleteVoiceActivityDetector(vad *VoiceActivityDetector) {
	if vad.defaultStream != nil {
		DeleteOnlineStream(vad.defaultStream)
		vad.defaultStream = nil
	}
	C.SherpaOnnxDestroyVoiceActivityDetector(vad.impl)
	vad.impl = nil
}

// AcceptWaveform processes samples at the model sample rate using the detector's
// private default stream. Consume queued segments through Front and Pop.
// For independent audio sources, use OnlineStream.AcceptWaveform on a stream
// returned by CreateStream instead.
func (vad *VoiceActivityDetector) AcceptWaveform(samples []float32) {
	// Bound the pending input when callers pass an entire recording at once.
	sampleRate := vad.SampleRate()
	chunkSize := sampleRate / 5
	if chunkSize < 1 {
		chunkSize = 1
	}
	for start := 0; start < len(samples); start += chunkSize {
		end := start + chunkSize
		if end > len(samples) {
			end = len(samples)
		}
		vad.defaultStream.AcceptWaveform(sampleRate, samples[start:end])
		for vad.IsReady(vad.defaultStream) {
			vad.Process(vad.defaultStream)
		}
	}
}

// IsEmpty uses the detector's private default stream.
// For independent audio sources, use IsEmptyWithStream instead.
func (vad *VoiceActivityDetector) IsEmpty() bool {
	return vad.IsEmptyWithStream(vad.defaultStream)
}

// IsSpeech uses the detector's private default stream.
// For independent audio sources, use IsSpeechWithStream instead.
func (vad *VoiceActivityDetector) IsSpeech() bool {
	return vad.IsSpeechWithStream(vad.defaultStream)
}

// Pop uses the detector's private default stream.
// For independent audio sources, use PopWithStream instead.
func (vad *VoiceActivityDetector) Pop() {
	vad.PopWithStream(vad.defaultStream)
}

// Clear uses the detector's private default stream.
// For independent audio sources, use ClearWithStream instead.
func (vad *VoiceActivityDetector) Clear() {
	vad.ClearWithStream(vad.defaultStream)
}

// Front uses the detector's private default stream.
// For independent audio sources, use FrontWithStream instead.
func (vad *VoiceActivityDetector) Front() *SpeechSegment {
	return vad.FrontWithStream(vad.defaultStream)
}

func copySpeechSegment(f *C.struct_SherpaOnnxSpeechSegment) *SpeechSegment {
	if f == nil {
		return nil
	}
	defer C.SherpaOnnxDestroySpeechSegment(f)

	ans := &SpeechSegment{Start: int64(f.start), Samples: make([]float32, int(f.n))}
	for i, value := range unsafe.Slice(f.samples, int(f.n)) {
		ans.Samples[i] = float32(value)
	}
	return ans
}

// Reset uses the detector's private default stream.
// For independent audio sources, use ResetWithStream instead.
func (vad *VoiceActivityDetector) Reset() {
	vad.ResetWithStream(vad.defaultStream)
}

// Flush finishes input and finalizes speech on the private default stream.
// Consume any remaining segments; call Reset before accepting more input.
// For independent audio sources, use FlushWithStream instead.
func (vad *VoiceActivityDetector) Flush() {
	vad.FlushWithStream(vad.defaultStream)
}

// SampleRate returns the loaded model's sample rate. Segment samples and start
// indices use this rate, even when input audio has a different sample rate.
func (vad *VoiceActivityDetector) SampleRate() int {
	return int(C.SherpaOnnxVoiceActivityDetectorSampleRate(vad.impl))
}

// CreateStream creates an independent VAD stream sharing this detector's model.
// Feed it using OnlineStream.AcceptWaveform with the input audio's sample rate.
// Destroy it with DeleteOnlineStream before destroying the detector. Only pass
// it to the detector that created it, and synchronize access to the same stream.
func (vad *VoiceActivityDetector) CreateStream() *OnlineStream {
	impl := C.SherpaOnnxVoiceActivityDetectorCreateStream(vad.impl)
	if impl == nil {
		return nil
	}
	return &OnlineStream{impl: impl}
}

// IsReady reports whether the stream has a model window ready to process.
func (vad *VoiceActivityDetector) IsReady(stream *OnlineStream) bool {
	return C.SherpaOnnxVoiceActivityDetectorIsReady(vad.impl, stream.impl) != 0
}

// Process processes one ready window. After EVERY call, check IsSpeechWithStream
// and drain FrontWithStream/PopWithStream while !IsEmptyWithStream, inside the
// IsReady loop, before processing the next window. After the final input chunk,
// call FlushWithStream and drain the queue even if IsReady returns false.
func (vad *VoiceActivityDetector) Process(stream *OnlineStream) {
	C.SherpaOnnxVoiceActivityDetectorProcess(vad.impl, stream.impl)
}

// IsEmptyWithStream reports whether the completed segment queue is empty.
func (vad *VoiceActivityDetector) IsEmptyWithStream(stream *OnlineStream) bool {
	return C.SherpaOnnxVoiceActivityDetectorEmptyWithStream(vad.impl, stream.impl) != 0
}

// IsSpeechWithStream reports the stream's current speech activity.
func (vad *VoiceActivityDetector) IsSpeechWithStream(stream *OnlineStream) bool {
	return C.SherpaOnnxVoiceActivityDetectorDetectedWithStream(vad.impl, stream.impl) != 0
}

// PopWithStream removes the first completed segment from the stream's queue.
func (vad *VoiceActivityDetector) PopWithStream(stream *OnlineStream) {
	C.SherpaOnnxVoiceActivityDetectorPopWithStream(vad.impl, stream.impl)
}

// ClearWithStream clears queued segments without resetting speech detection.
func (vad *VoiceActivityDetector) ClearWithStream(stream *OnlineStream) {
	C.SherpaOnnxVoiceActivityDetectorClearWithStream(vad.impl, stream.impl)
}

// FrontWithStream copies the first completed segment, or returns nil if empty.
// The returned samples remain valid after popping or destroying the stream.
func (vad *VoiceActivityDetector) FrontWithStream(stream *OnlineStream) *SpeechSegment {
	return copySpeechSegment(C.SherpaOnnxVoiceActivityDetectorFrontWithStream(vad.impl, stream.impl))
}

// CurrentSegmentWithStream copies the ongoing speech, or returns nil if none.
// This does not pop a completed segment.
func (vad *VoiceActivityDetector) CurrentSegmentWithStream(stream *OnlineStream) *SpeechSegment {
	return copySpeechSegment(C.SherpaOnnxVoiceActivityDetectorCurrentSegmentWithStream(vad.impl, stream.impl))
}

// ResetWithStream clears detection state, queued segments, and input-finished
// state so the stream can accept a new recording.
func (vad *VoiceActivityDetector) ResetWithStream(stream *OnlineStream) {
	C.SherpaOnnxVoiceActivityDetectorResetWithStream(vad.impl, stream.impl)
}

// FlushWithStream finishes input, processes remaining windows, and finalizes
// ongoing speech. Drain the queue afterward, even when IsReady is false.
// Further input is ignored until ResetWithStream is called.
func (vad *VoiceActivityDetector) FlushWithStream(stream *OnlineStream) {
	C.SherpaOnnxVoiceActivityDetectorFlushWithStream(vad.impl, stream.impl)
}

// Spoken language identification

type SpokenLanguageIdentificationWhisperConfig struct {
	Encoder      string
	Decoder      string
	TailPaddings int
}

type SpokenLanguageIdentificationConfig struct {
	Whisper    SpokenLanguageIdentificationWhisperConfig
	NumThreads int
	Debug      int
	Provider   string
}

type SpokenLanguageIdentification struct {
	impl *C.struct_SherpaOnnxSpokenLanguageIdentification
}

type SpokenLanguageIdentificationResult struct {
	Lang string
}

func NewSpokenLanguageIdentification(config *SpokenLanguageIdentificationConfig) *SpokenLanguageIdentification {
	c := C.struct_SherpaOnnxSpokenLanguageIdentificationConfig{}

	c.whisper.encoder = C.CString(config.Whisper.Encoder)
	defer C.free(unsafe.Pointer(c.whisper.encoder))

	c.whisper.decoder = C.CString(config.Whisper.Decoder)
	defer C.free(unsafe.Pointer(c.whisper.decoder))

	c.whisper.tail_paddings = C.int(config.Whisper.TailPaddings)

	c.num_threads = C.int(config.NumThreads)
	c.debug = C.int(config.Debug)

	c.provider = C.CString(config.Provider)
	defer C.free(unsafe.Pointer(c.provider))

	slid := &SpokenLanguageIdentification{}
	slid.impl = C.SherpaOnnxCreateSpokenLanguageIdentification(&c)

	return slid
}

func DeleteSpokenLanguageIdentification(slid *SpokenLanguageIdentification) {
	C.SherpaOnnxDestroySpokenLanguageIdentification(slid.impl)
	slid.impl = nil
}

// The user has to invoke DeleteOfflineStream() to free the returned value
// to avoid memory leak
func (slid *SpokenLanguageIdentification) CreateStream() *OfflineStream {
	stream := &OfflineStream{}
	stream.impl = C.SherpaOnnxSpokenLanguageIdentificationCreateOfflineStream(slid.impl)
	return stream
}

func (slid *SpokenLanguageIdentification) Compute(stream *OfflineStream) *SpokenLanguageIdentificationResult {
	r := C.SherpaOnnxSpokenLanguageIdentificationCompute(slid.impl, stream.impl)
	// defer C.SherpaOnnxDestroySpokenLanguageIdentificationResult(r)

	ans := &SpokenLanguageIdentificationResult{}
	ans.Lang = C.GoString(r.lang)

	return ans
}

// ============================================================
// For speaker embedding extraction
// ============================================================

type SpeakerEmbeddingExtractorConfig struct {
	Model      string
	NumThreads int
	Debug      int
	Provider   string
}

type SpeakerEmbeddingExtractor struct {
	impl *C.struct_SherpaOnnxSpeakerEmbeddingExtractor
}

// The user has to invoke [DeleteSpeakerEmbeddingExtractor]() to free the returned value
// to avoid memory leak
func NewSpeakerEmbeddingExtractor(config *SpeakerEmbeddingExtractorConfig) *SpeakerEmbeddingExtractor {
	c := C.struct_SherpaOnnxSpeakerEmbeddingExtractorConfig{}

	c.model = C.CString(config.Model)
	defer C.free(unsafe.Pointer(c.model))

	c.num_threads = C.int(config.NumThreads)
	c.debug = C.int(config.Debug)

	c.provider = C.CString(config.Provider)
	defer C.free(unsafe.Pointer(c.provider))

	impl := C.SherpaOnnxCreateSpeakerEmbeddingExtractor(&c)
	if impl == nil {
		return nil
	}
	ex := &SpeakerEmbeddingExtractor{}
	ex.impl = impl
	return ex
}

func DeleteSpeakerEmbeddingExtractor(ex *SpeakerEmbeddingExtractor) {
	C.SherpaOnnxDestroySpeakerEmbeddingExtractor(ex.impl)
	ex.impl = nil
}

func (ex *SpeakerEmbeddingExtractor) Dim() int {
	return int(C.SherpaOnnxSpeakerEmbeddingExtractorDim(ex.impl))
}

// The user is responsible to invoke [DeleteOnlineStream]() to free
// the returned stream to avoid memory leak
func (ex *SpeakerEmbeddingExtractor) CreateStream() *OnlineStream {
	stream := &OnlineStream{}
	stream.impl = C.SherpaOnnxSpeakerEmbeddingExtractorCreateStream(ex.impl)
	return stream
}

func (ex *SpeakerEmbeddingExtractor) IsReady(stream *OnlineStream) bool {
	return int(C.SherpaOnnxSpeakerEmbeddingExtractorIsReady(ex.impl, stream.impl)) == 1
}

func (ex *SpeakerEmbeddingExtractor) Compute(stream *OnlineStream) []float32 {
	embedding := C.SherpaOnnxSpeakerEmbeddingExtractorComputeEmbedding(ex.impl, stream.impl)
	defer C.SherpaOnnxSpeakerEmbeddingExtractorDestroyEmbedding(embedding)

	n := ex.Dim()
	ans := make([]float32, n)

	// see https://stackoverflow.com/questions/48756732/what-does-1-30c-yourtype-do-exactly-in-cgo
	// :n:n means 0:n:n, means low:high:capacity
	c := unsafe.Slice(embedding, n)

	for i := 0; i < n; i++ {
		ans[i] = float32(c[i])
	}

	return ans
}

type SpeakerEmbeddingManager struct {
	impl *C.struct_SherpaOnnxSpeakerEmbeddingManager
}

// The user has to invoke [DeleteSpeakerEmbeddingManager]() to free the returned
// value to avoid memory leak
func NewSpeakerEmbeddingManager(dim int) *SpeakerEmbeddingManager {
	impl := C.SherpaOnnxCreateSpeakerEmbeddingManager(C.int(dim))
	if impl == nil {
		return nil
	}
	m := &SpeakerEmbeddingManager{}
	m.impl = impl
	return m
}

func DeleteSpeakerEmbeddingManager(m *SpeakerEmbeddingManager) {
	C.SherpaOnnxDestroySpeakerEmbeddingManager(m.impl)
	m.impl = nil
}

func (m *SpeakerEmbeddingManager) Register(name string, embedding []float32) bool {
	s := C.CString(name)
	defer C.free(unsafe.Pointer(s))

	return C.int(C.SherpaOnnxSpeakerEmbeddingManagerAdd(m.impl, s, (*C.float)(&embedding[0]))) == 1
}

func (m *SpeakerEmbeddingManager) RegisterV(name string, embeddings [][]float32) bool {
	s := C.CString(name)
	defer C.free(unsafe.Pointer(s))

	if len(embeddings) == 0 {
		return false
	}

	dim := len(embeddings[0])
	v := make([]float32, 0, dim*len(embeddings))
	for _, embedding := range embeddings {
		v = append(v, embedding...)
	}

	return C.int(C.SherpaOnnxSpeakerEmbeddingManagerAddListFlattened(m.impl, s, (*C.float)(&v[0]), C.int(len(embeddings)))) == 1
}

func (m *SpeakerEmbeddingManager) Remove(name string) bool {
	s := C.CString(name)
	defer C.free(unsafe.Pointer(s))

	return C.int(C.SherpaOnnxSpeakerEmbeddingManagerRemove(m.impl, s)) == 1
}

func (m *SpeakerEmbeddingManager) Search(embedding []float32, threshold float32) string {
	var s string

	name := C.SherpaOnnxSpeakerEmbeddingManagerSearch(m.impl, (*C.float)(&embedding[0]), C.float(threshold))
	defer C.SherpaOnnxSpeakerEmbeddingManagerFreeSearch(name)

	if name != nil {
		s = C.GoString(name)
	}

	return s
}

func (m *SpeakerEmbeddingManager) Verify(name string, embedding []float32, threshold float32) bool {
	s := C.CString(name)
	defer C.free(unsafe.Pointer(s))

	return C.int(C.SherpaOnnxSpeakerEmbeddingManagerVerify(m.impl, s, (*C.float)(&embedding[0]), C.float(threshold))) == 1
}

func (m *SpeakerEmbeddingManager) Contains(name string) bool {
	s := C.CString(name)
	defer C.free(unsafe.Pointer(s))

	return C.int(C.SherpaOnnxSpeakerEmbeddingManagerContains(m.impl, s)) == 1
}

func (m *SpeakerEmbeddingManager) NumSpeakers() int {
	return int(C.SherpaOnnxSpeakerEmbeddingManagerNumSpeakers(m.impl))
}

func (m *SpeakerEmbeddingManager) AllSpeakers() []string {
	all_speakers := C.SherpaOnnxSpeakerEmbeddingManagerGetAllSpeakers(m.impl)
	defer C.SherpaOnnxSpeakerEmbeddingManagerFreeAllSpeakers(all_speakers)

	n := m.NumSpeakers()
	if n == 0 {
		return nil
	}

	// https://stackoverflow.com/questions/62012070/convert-array-of-strings-from-cgo-in-go
	p := unsafe.Slice(all_speakers, n)

	ans := make([]string, n)

	for i := 0; i < n; i++ {
		ans[i] = C.GoString(p[i])
	}

	return ans
}

// Wave

// single channel wave
type Wave = GeneratedAudio

func ReadWave(filename string) *Wave {
	s := C.CString(filename)
	defer C.free(unsafe.Pointer(s))

	w := C.SherpaOnnxReadWave(s)
	defer C.SherpaOnnxFreeWave(w)

	if w == nil {
		return nil
	}

	n := int(w.num_samples)
	if n == 0 {
		return nil
	}

	ans := &Wave{}
	ans.SampleRate = int(w.sample_rate)
	samples := unsafe.Slice(w.samples, n)

	ans.Samples = make([]float32, n)

	for i := 0; i < n; i++ {
		ans.Samples[i] = float32(samples[i])
	}

	return ans
}

// ============================================================
// For offline speaker diarization
// ============================================================
type OfflineSpeakerSegmentationPyannoteModelConfig struct {
	Model            string
	WindowShiftRatio float32
}

type OfflineSpeakerSegmentationModelConfig struct {
	Pyannote   OfflineSpeakerSegmentationPyannoteModelConfig
	NumThreads int
	Debug      int
	Provider   string
}

type FastClusteringConfig struct {
	NumClusters       int
	Threshold         float32
	ComputeConfidence int // 1 to enable per-segment confidence computation
}

type OfflineSpeakerDiarizationConfig struct {
	Segmentation   OfflineSpeakerSegmentationModelConfig
	Embedding      SpeakerEmbeddingExtractorConfig
	Clustering     FastClusteringConfig
	MinDurationOn  float32
	MinDurationOff float32
}

type OfflineSpeakerDiarization struct {
	impl *C.struct_SherpaOnnxOfflineSpeakerDiarization
}

func DeleteOfflineSpeakerDiarization(sd *OfflineSpeakerDiarization) {
	C.SherpaOnnxDestroyOfflineSpeakerDiarization(sd.impl)
	sd.impl = nil
}

func NewOfflineSpeakerDiarization(config *OfflineSpeakerDiarizationConfig) *OfflineSpeakerDiarization {
	c := C.struct_SherpaOnnxOfflineSpeakerDiarizationConfig{}
	c.segmentation.pyannote.model = C.CString(config.Segmentation.Pyannote.Model)
	defer C.free(unsafe.Pointer(c.segmentation.pyannote.model))
	c.segmentation.pyannote.window_shift_ratio = C.float(config.Segmentation.Pyannote.WindowShiftRatio)

	c.segmentation.num_threads = C.int(config.Segmentation.NumThreads)

	c.segmentation.debug = C.int(config.Segmentation.Debug)

	c.segmentation.provider = C.CString(config.Segmentation.Provider)
	defer C.free(unsafe.Pointer(c.segmentation.provider))

	c.embedding.model = C.CString(config.Embedding.Model)
	defer C.free(unsafe.Pointer(c.embedding.model))

	c.embedding.num_threads = C.int(config.Embedding.NumThreads)

	c.embedding.debug = C.int(config.Embedding.Debug)

	c.embedding.provider = C.CString(config.Embedding.Provider)
	defer C.free(unsafe.Pointer(c.embedding.provider))

	c.clustering.num_clusters = C.int(config.Clustering.NumClusters)
	c.clustering.threshold = C.float(config.Clustering.Threshold)
	c.clustering.compute_confidence = C.int(config.Clustering.ComputeConfidence)
	c.min_duration_on = C.float(config.MinDurationOn)
	c.min_duration_off = C.float(config.MinDurationOff)

	p := C.SherpaOnnxCreateOfflineSpeakerDiarization(&c)

	if p == nil {
		return nil
	}

	sd := &OfflineSpeakerDiarization{}
	sd.impl = p

	return sd
}

func (sd *OfflineSpeakerDiarization) SampleRate() int {
	return int(C.SherpaOnnxOfflineSpeakerDiarizationGetSampleRate(sd.impl))
}

// only config.Clustering is used. All other fields are ignored
func (sd *OfflineSpeakerDiarization) SetConfig(config *OfflineSpeakerDiarizationConfig) {
	c := C.struct_SherpaOnnxOfflineSpeakerDiarizationConfig{}

	c.clustering.num_clusters = C.int(config.Clustering.NumClusters)
	c.clustering.threshold = C.float(config.Clustering.Threshold)
	c.clustering.compute_confidence = C.int(config.Clustering.ComputeConfidence)

	C.SherpaOnnxOfflineSpeakerDiarizationSetConfig(sd.impl, &c)
}

type OfflineSpeakerDiarizationSegment struct {
	Start      float32
	End        float32
	Speaker    int
	Confidence float32 // range between [-1, 1], -2 if unavailable
}

func (sd *OfflineSpeakerDiarization) Process(samples []float32) []OfflineSpeakerDiarizationSegment {
	r := C.SherpaOnnxOfflineSpeakerDiarizationProcess(sd.impl, (*C.float)(&samples[0]), C.int(len(samples)))
	defer C.SherpaOnnxOfflineSpeakerDiarizationDestroyResult(r)

	n := int(C.SherpaOnnxOfflineSpeakerDiarizationResultGetNumSegments(r))

	if n == 0 {
		return nil
	}

	s := C.SherpaOnnxOfflineSpeakerDiarizationResultSortByStartTime(r)
	defer C.SherpaOnnxOfflineSpeakerDiarizationDestroySegment(s)

	ans := make([]OfflineSpeakerDiarizationSegment, n)

	p := unsafe.Slice(s, n)

	for i := 0; i < n; i++ {
		ans[i].Start = float32(p[i].start)
		ans[i].End = float32(p[i].end)
		ans[i].Speaker = int(p[i].speaker)
		ans[i].Confidence = float32(p[i].confidence)
	}

	return ans
}

// ============================================================
// For offline machine translation
// ============================================================
type OfflineMachineTranslationVoxNexusModelConfig struct {
	Encoder   string
	Decoder   string
	Tokenizer string
}

type OfflineMachineTranslationModelConfig struct {
	VoxNexus   OfflineMachineTranslationVoxNexusModelConfig
	NumThreads int
	Provider   string
	Debug      int
}

type OfflineMachineTranslationConfig struct {
	Model           OfflineMachineTranslationModelConfig
	SourceLanguage  string
	TargetLanguage  string
	MaxSourceTokens int // 0 defaults to 64 per chunk
	MaxNewTokens    int // 0 defaults to 128 per chunk
	SplitText       int // Negative disables splitting. Zero keeps it enabled.
}

type OfflineMachineTranslation struct {
	impl *C.SherpaOnnxOfflineMachineTranslation
}

// OfflineTextStream holds one request and its options. Reuse it sequentially.
type OfflineTextStream struct {
	impl *C.SherpaOnnxOfflineTextStream
}

type OfflineTranslationChunkResult struct {
	SourceBegin     int64 // Inclusive UTF-8 byte offset
	SourceEnd       int64 // Exclusive UTF-8 byte offset
	SourceText      string
	Text            string
	TokenIDs        []int64
	InputTokens     int64
	GeneratedTokens int64
	FinishReason    string // "eos" or "max_new_tokens"
}

type OfflineTranslationResult struct {
	Text            string
	SourceLanguage  string
	TargetLanguage  string
	Chunks          []OfflineTranslationChunkResult
	InputTokens     int64
	GeneratedTokens int64
	Complete        bool
	Cancelled       bool
	Error           string
}

// NewOfflineMachineTranslation returns nil if the model could not be loaded.
func NewOfflineMachineTranslation(config *OfflineMachineTranslationConfig) *OfflineMachineTranslation {
	var cfg C.SherpaOnnxOfflineMachineTranslationConfig
	m := config.Model
	cfg.model.voxnexus.encoder = C.CString(m.VoxNexus.Encoder)
	defer C.free(unsafe.Pointer(cfg.model.voxnexus.encoder))
	cfg.model.voxnexus.decoder = C.CString(m.VoxNexus.Decoder)
	defer C.free(unsafe.Pointer(cfg.model.voxnexus.decoder))
	cfg.model.voxnexus.tokenizer = C.CString(m.VoxNexus.Tokenizer)
	defer C.free(unsafe.Pointer(cfg.model.voxnexus.tokenizer))
	cfg.model.num_threads = C.int32_t(m.NumThreads)
	if m.Provider != "" {
		cfg.model.provider = C.CString(m.Provider)
		defer C.free(unsafe.Pointer(cfg.model.provider))
	}
	cfg.model.debug = C.int32_t(m.Debug)
	cfg.source_language = C.CString(config.SourceLanguage)
	defer C.free(unsafe.Pointer(cfg.source_language))
	cfg.target_language = C.CString(config.TargetLanguage)
	defer C.free(unsafe.Pointer(cfg.target_language))
	cfg.max_source_tokens = C.int32_t(config.MaxSourceTokens)
	cfg.max_new_tokens = C.int32_t(config.MaxNewTokens)
	cfg.split_text = C.int32_t(config.SplitText)

	impl := C.SherpaOnnxCreateOfflineMachineTranslation(&cfg)
	if impl == nil {
		return nil
	}
	return &OfflineMachineTranslation{impl: impl}
}

func DeleteOfflineMachineTranslation(mt *OfflineMachineTranslation) {
	C.SherpaOnnxDestroyOfflineMachineTranslation(mt.impl)
	mt.impl = nil
}

// CreateStream creates a reusable stream. Release it with DeleteOfflineTextStream
// before deleting the translator.
func (mt *OfflineMachineTranslation) CreateStream() *OfflineTextStream {
	impl := C.SherpaOnnxOfflineMachineTranslationCreateStream(mt.impl)
	if impl == nil {
		return nil
	}
	return &OfflineTextStream{impl: impl}
}

func DeleteOfflineTextStream(s *OfflineTextStream) {
	C.SherpaOnnxOfflineMachineTranslationDestroyStream(s.impl)
	s.impl = nil
}

func (s *OfflineTextStream) SetSourceText(text string) {
	t := C.CString(text)
	defer C.free(unsafe.Pointer(t))
	C.SherpaOnnxOfflineTextStreamSetSourceText(s.impl, t)
}

func (s *OfflineTextStream) SetOption(key, value string) {
	k, v := C.CString(key), C.CString(value)
	defer C.free(unsafe.Pointer(k))
	defer C.free(unsafe.Pointer(v))
	C.SherpaOnnxOfflineTextStreamSetOption(s.impl, k, v)
}

func (s *OfflineTextStream) HasOption(key string) bool {
	k := C.CString(key)
	defer C.free(unsafe.Pointer(k))
	return C.SherpaOnnxOfflineTextStreamHasOption(s.impl, k) != 0
}

func (s *OfflineTextStream) GetOption(key string) string {
	k := C.CString(key)
	defer C.free(unsafe.Pointer(k))
	return C.GoString(C.SherpaOnnxOfflineTextStreamGetOption(s.impl, k))
}

func copyTranslationChunk(c *C.SherpaOnnxOfflineTranslationChunkResult) OfflineTranslationChunkResult {
	ids := unsafe.Slice((*int64)(unsafe.Pointer(c.token_ids)), c.num_token_ids)
	return OfflineTranslationChunkResult{
		SourceBegin:     int64(c.source_begin),
		SourceEnd:       int64(c.source_end),
		SourceText:      C.GoString(c.source_text),
		Text:            C.GoString(c.text),
		TokenIDs:        append([]int64(nil), ids...),
		InputTokens:     int64(c.input_tokens),
		GeneratedTokens: int64(c.generated_tokens),
		FinishReason:    C.GoString(c.finish_reason),
	}
}

// OfflineTranslationCallback receives a Go-owned chunk and progress in [0, 1].
// Return false to stop translation after this chunk.
type OfflineTranslationCallback = func(chunk OfflineTranslationChunkResult, progress float32) bool

//export _cgoTranslationCallback
func _cgoTranslationCallback(chunk *C.SherpaOnnxOfflineTranslationChunkResult, progress C.float, arg unsafe.Pointer) C.int32_t {
	h := *(*cgo.Handle)(arg)
	cb := h.Value().(OfflineTranslationCallback)
	if cb(copyTranslationChunk(chunk), float32(progress)) {
		return 1
	}
	return 0
}

// TranslateStream runs synchronously. Pass nil to skip progress notifications.
// Do not modify or release the stream or translator from the callback.
func (mt *OfflineMachineTranslation) TranslateStream(s *OfflineTextStream, cb OfflineTranslationCallback) {
	if cb == nil {
		C.SherpaOnnxOfflineMachineTranslationTranslateStream(mt.impl, s.impl, nil, nil)
		return
	}
	h := cgo.NewHandle(cb)
	defer h.Delete()
	C.translateWithCallback(mt.impl, s.impl, unsafe.Pointer(&h))
}

// GetResult returns a Go-owned snapshot that survives stream reuse and deletion.
func (s *OfflineTextStream) GetResult() *OfflineTranslationResult {
	r := C.SherpaOnnxOfflineMachineTranslationGetResult(s.impl)
	if r == nil {
		return nil
	}
	defer C.SherpaOnnxOfflineMachineTranslationDestroyResult(r)

	ans := &OfflineTranslationResult{
		Text:            C.GoString(r.text),
		SourceLanguage:  C.GoString(r.source_language),
		TargetLanguage:  C.GoString(r.target_language),
		Chunks:          make([]OfflineTranslationChunkResult, r.num_chunks),
		InputTokens:     int64(r.input_tokens),
		GeneratedTokens: int64(r.generated_tokens),
		Complete:        r.complete != 0,
		Cancelled:       r.cancelled != 0,
		Error:           C.GoString(r.error),
	}
	chunks := unsafe.Slice(r.chunks, r.num_chunks)
	for i := range chunks {
		ans.Chunks[i] = copyTranslationChunk(&chunks[i])
	}
	return ans
}

func (s *OfflineTextStream) GetResultAsJSON() string {
	text := C.SherpaOnnxOfflineMachineTranslationGetResultAsJson(s.impl)
	defer C.SherpaOnnxOfflineMachineTranslationFreeText(text)
	return C.GoString(text)
}

// ============================================================
// For punctuation
// ============================================================
type OfflinePunctuationModelConfig struct {
	CtTransformer string
	NumThreads    int
	Debug         int // true to print debug information of the model
	Provider      string
}

type OfflinePunctuationConfig struct {
	Model OfflinePunctuationModelConfig
}

type OfflinePunctuation struct {
	impl *C.struct_SherpaOnnxOfflinePunctuation
}

func NewOfflinePunctuation(config *OfflinePunctuationConfig) *OfflinePunctuation {
	cfg := C.struct_SherpaOnnxOfflinePunctuationConfig{}
	cfg.model.ct_transformer = C.CString(config.Model.CtTransformer)
	defer C.free(unsafe.Pointer(cfg.model.ct_transformer))

	cfg.model.num_threads = C.int(config.Model.NumThreads)
	cfg.model.debug = C.int(config.Model.Debug)
	cfg.model.provider = C.CString(config.Model.Provider)
	defer C.free(unsafe.Pointer(cfg.model.provider))

	impl := C.SherpaOnnxCreateOfflinePunctuation(&cfg)
	if impl == nil {
		return nil
	}
	punc := &OfflinePunctuation{}
	punc.impl = impl
	return punc
}

func DeleteOfflinePunc(punc *OfflinePunctuation) {
	C.SherpaOnnxDestroyOfflinePunctuation(punc.impl)
	punc.impl = nil
}

func (punc *OfflinePunctuation) AddPunct(text string) string {
	inputText := C.CString(text)
	defer C.free(unsafe.Pointer(inputText))
	p := C.SherpaOfflinePunctuationAddPunct(punc.impl, inputText)
	if p == nil {
		return ""
	}
	defer C.SherpaOfflinePunctuationFreeText(p)

	text_with_punct := C.GoString(p)

	return text_with_punct
}

type OnlinePunctuationModelConfig struct {
	CnnBilstm  string
	BpeVocab   string
	NumThreads int
	Debug      int
	Provider   string
}

type OnlinePunctuationConfig struct {
	Model OnlinePunctuationModelConfig
}

type OnlinePunctuation struct {
	impl *C.struct_SherpaOnnxOnlinePunctuation
}

func NewOnlinePunctuation(config *OnlinePunctuationConfig) *OnlinePunctuation {
	cfg := C.struct_SherpaOnnxOnlinePunctuationConfig{}
	cfg.model.cnn_bilstm = C.CString(config.Model.CnnBilstm)
	defer C.free(unsafe.Pointer(cfg.model.cnn_bilstm))

	cfg.model.bpe_vocab = C.CString(config.Model.BpeVocab)
	defer C.free(unsafe.Pointer(cfg.model.bpe_vocab))

	cfg.model.num_threads = C.int(config.Model.NumThreads)
	cfg.model.debug = C.int(config.Model.Debug)
	cfg.model.provider = C.CString(config.Model.Provider)
	defer C.free(unsafe.Pointer(cfg.model.provider))

	impl := C.SherpaOnnxCreateOnlinePunctuation(&cfg)
	if impl == nil {
		return nil
	}
	punc := &OnlinePunctuation{}
	punc.impl = impl
	return punc
}

func DeleteOnlinePunctuation(punc *OnlinePunctuation) {
	C.SherpaOnnxDestroyOnlinePunctuation(punc.impl)
	punc.impl = nil
}

func (punc *OnlinePunctuation) AddPunct(text string) string {
	inputText := C.CString(text)
	defer C.free(unsafe.Pointer(inputText))

	p := C.SherpaOnnxOnlinePunctuationAddPunct(punc.impl, inputText)
	if p == nil {
		return ""
	}
	defer C.SherpaOnnxOnlinePunctuationFreeText(p)

	textWithPunct := C.GoString(p)

	return textWithPunct
}

// ============================================================
// For diacritization
// ============================================================
type OfflineDiacritizationModelConfig struct {
	CattEncoder string
	CattDecoder string
	NumThreads  int
	Debug       int // true to print debug information of the model
	Provider    string
}

type OfflineDiacritizationConfig struct {
	Model OfflineDiacritizationModelConfig
}

type OfflineDiacritization struct {
	impl *C.struct_SherpaOnnxOfflineDiacritization
}

func NewOfflineDiacritization(config *OfflineDiacritizationConfig) *OfflineDiacritization {
	cfg := C.struct_SherpaOnnxOfflineDiacritizationConfig{}

	cfg.model.catt_encoder = C.CString(config.Model.CattEncoder)
	defer C.free(unsafe.Pointer(cfg.model.catt_encoder))

	cfg.model.catt_decoder = C.CString(config.Model.CattDecoder)
	defer C.free(unsafe.Pointer(cfg.model.catt_decoder))

	cfg.model.num_threads = C.int(config.Model.NumThreads)
	cfg.model.debug = C.int(config.Model.Debug)
	cfg.model.provider = C.CString(config.Model.Provider)
	defer C.free(unsafe.Pointer(cfg.model.provider))

	impl := C.SherpaOnnxCreateOfflineDiacritization(&cfg)
	if impl == nil {
		return nil
	}
	diacrt := &OfflineDiacritization{}
	diacrt.impl = impl
	return diacrt
}

func DeleteOfflineDiacritization(diacrt *OfflineDiacritization) {
	C.SherpaOnnxDestroyOfflineDiacritization(diacrt.impl)
	diacrt.impl = nil
}

func (diacrt *OfflineDiacritization) AddDiacritics(text string) string {
	inputText := C.CString(text)
	defer C.free(unsafe.Pointer(inputText))

	p := C.SherpaOfflineDiacritizationAddDiacritics(diacrt.impl, inputText)
	if p == nil {
		return ""
	}
	defer C.SherpaOfflineDiacritizationFreeText(p)

	textWithDiacritics := C.GoString(p)

	return textWithDiacritics
}

// Configuration for the online/streaming recognizer.
type KeywordSpotterConfig struct {
	FeatConfig        FeatureConfig
	ModelConfig       OnlineModelConfig
	MaxActivePaths    int
	KeywordsFile      string
	KeywordsScore     float32
	KeywordsThreshold float32
	KeywordsBuf       string
	KeywordsBufSize   int
}

type KeywordSpotterResult struct {
	Keyword string
}

type KeywordSpotter struct {
	impl *C.struct_SherpaOnnxKeywordSpotter
}

// Free the internal pointer inside the recognizer to avoid memory leak.
func DeleteKeywordSpotter(spotter *KeywordSpotter) {
	C.SherpaOnnxDestroyKeywordSpotter(spotter.impl)
	spotter.impl = nil
}

// The user is responsible to invoke [DeleteKeywordSpotter]() to free
// the returned spotter to avoid memory leak
func NewKeywordSpotter(config *KeywordSpotterConfig) *KeywordSpotter {
	c := C.struct_SherpaOnnxKeywordSpotterConfig{}
	c.feat_config.sample_rate = C.int(config.FeatConfig.SampleRate)
	c.feat_config.feature_dim = C.int(config.FeatConfig.FeatureDim)

	c.model_config.transducer.encoder = C.CString(config.ModelConfig.Transducer.Encoder)
	defer C.free(unsafe.Pointer(c.model_config.transducer.encoder))

	c.model_config.transducer.decoder = C.CString(config.ModelConfig.Transducer.Decoder)
	defer C.free(unsafe.Pointer(c.model_config.transducer.decoder))

	c.model_config.transducer.joiner = C.CString(config.ModelConfig.Transducer.Joiner)
	defer C.free(unsafe.Pointer(c.model_config.transducer.joiner))

	c.model_config.paraformer.encoder = C.CString(config.ModelConfig.Paraformer.Encoder)
	defer C.free(unsafe.Pointer(c.model_config.paraformer.encoder))

	c.model_config.paraformer.decoder = C.CString(config.ModelConfig.Paraformer.Decoder)
	defer C.free(unsafe.Pointer(c.model_config.paraformer.decoder))

	c.model_config.zipformer2_ctc.model = C.CString(config.ModelConfig.Zipformer2Ctc.Model)
	defer C.free(unsafe.Pointer(c.model_config.zipformer2_ctc.model))

	c.model_config.nemo_ctc.model = C.CString(config.ModelConfig.NemoCtc.Model)
	defer C.free(unsafe.Pointer(c.model_config.nemo_ctc.model))

	c.model_config.tokens = C.CString(config.ModelConfig.Tokens)
	defer C.free(unsafe.Pointer(c.model_config.tokens))

	c.model_config.num_threads = C.int(config.ModelConfig.NumThreads)

	c.model_config.provider = C.CString(config.ModelConfig.Provider)
	defer C.free(unsafe.Pointer(c.model_config.provider))

	c.model_config.debug = C.int(config.ModelConfig.Debug)

	c.model_config.model_type = C.CString(config.ModelConfig.ModelType)
	defer C.free(unsafe.Pointer(c.model_config.model_type))

	c.model_config.modeling_unit = C.CString(config.ModelConfig.ModelingUnit)
	defer C.free(unsafe.Pointer(c.model_config.modeling_unit))

	c.model_config.bpe_vocab = C.CString(config.ModelConfig.BpeVocab)
	defer C.free(unsafe.Pointer(c.model_config.bpe_vocab))

	c.model_config.tokens_buf = C.CString(config.ModelConfig.TokensBuf)
	defer C.free(unsafe.Pointer(c.model_config.tokens_buf))

	c.model_config.tokens_buf_size = C.int(config.ModelConfig.TokensBufSize)

	c.max_active_paths = C.int(config.MaxActivePaths)

	c.keywords_file = C.CString(config.KeywordsFile)
	defer C.free(unsafe.Pointer(c.keywords_file))

	c.keywords_score = C.float(config.KeywordsScore)

	c.keywords_threshold = C.float(config.KeywordsThreshold)

	c.keywords_buf = C.CString(config.KeywordsBuf)
	defer C.free(unsafe.Pointer(c.keywords_buf))

	c.keywords_buf_size = C.int(config.KeywordsBufSize)

	impl := C.SherpaOnnxCreateKeywordSpotter(&c)
	if impl == nil {
		return nil
	}
	spotter := &KeywordSpotter{}
	spotter.impl = impl
	return spotter
}

// The user is responsible to invoke [DeleteOnlineStream]() to free
// the returned stream to avoid memory leak
func NewKeywordStream(spotter *KeywordSpotter) *OnlineStream {
	stream := &OnlineStream{}
	stream.impl = C.SherpaOnnxCreateKeywordStream(spotter.impl)
	return stream
}

// The user is responsible to invoke [DeleteOnlineStream]() to free
// the returned stream to avoid memory leak
func NewKeywordStreamWithKeywords(spotter *KeywordSpotter, keywords string) *OnlineStream {
	stream := &OnlineStream{}

	s := C.CString(keywords)
	defer C.free(unsafe.Pointer(s))

	stream.impl = C.SherpaOnnxCreateKeywordStreamWithKeywords(spotter.impl, s)
	return stream
}

// Check whether the stream has enough feature frames for decoding.
// Return true if this stream is ready for decoding. Return false otherwise.
//
// You will usually use it like below:
//
//	for spotter.IsReady(s) {
//	   spotter.Decode(s)
//	}
func (spotter *KeywordSpotter) IsReady(s *OnlineStream) bool {
	return C.SherpaOnnxIsKeywordStreamReady(spotter.impl, s.impl) == 1
}

// Decode the stream. Before calling this function, you have to ensure
// that spotter.IsReady(s) returns true. Otherwise, you will be SAD.
//
// You usually use it like below:
//
//	for spotter.IsReady(s) {
//	  spotter.Decode(s)
//	}
func (spotter *KeywordSpotter) Decode(s *OnlineStream) {
	C.SherpaOnnxDecodeKeywordStream(spotter.impl, s.impl)
}

// You MUST call it right after detecting a keyword
func (spotter *KeywordSpotter) Reset(s *OnlineStream) {
	C.SherpaOnnxResetKeywordStream(spotter.impl, s.impl)
}

// Get the current result of stream since the last invoke of Reset()
func (spotter *KeywordSpotter) GetResult(s *OnlineStream) *KeywordSpotterResult {
	p := C.SherpaOnnxGetKeywordResult(spotter.impl, s.impl)
	defer C.SherpaOnnxDestroyKeywordResult(p)
	result := &KeywordSpotterResult{}
	result.Keyword = C.GoString(p.keyword)
	return result
}

// Configuration for the audio tagging.
type OfflineZipformerAudioTaggingModelConfig struct {
	Model string
}

type AudioTaggingModelConfig struct {
	Zipformer  OfflineZipformerAudioTaggingModelConfig
	Ced        string
	NumThreads int32
	Debug      int32
	Provider   string
}

type AudioTaggingConfig struct {
	Model  AudioTaggingModelConfig
	Labels string
	TopK   int32
}

type AudioTagging struct {
	impl *C.struct_SherpaOnnxAudioTagging
}

type AudioEvent struct {
	Name  string
	Index int
	Prob  float32
}

func DeleteAudioTagging(tagging *AudioTagging) {
	C.SherpaOnnxDestroyAudioTagging(tagging.impl)
	tagging.impl = nil
}

// The user is responsible to invoke [DeleteAudioTagging]() to free
// the returned tagger to avoid memory leak
func NewAudioTagging(config *AudioTaggingConfig) *AudioTagging {
	c := C.struct_SherpaOnnxAudioTaggingConfig{}

	c.model.zipformer.model = C.CString(config.Model.Zipformer.Model)
	defer C.free(unsafe.Pointer(c.model.zipformer.model))

	c.model.ced = C.CString(config.Model.Ced)
	defer C.free(unsafe.Pointer(c.model.ced))

	c.model.num_threads = C.int(config.Model.NumThreads)

	c.model.provider = C.CString(config.Model.Provider)
	defer C.free(unsafe.Pointer(c.model.provider))

	c.model.debug = C.int(config.Model.Debug)

	c.labels = C.CString(config.Labels)
	defer C.free(unsafe.Pointer(c.labels))

	c.top_k = C.int(config.TopK)

	impl := C.SherpaOnnxCreateAudioTagging(&c)
	if impl == nil {
		return nil
	}
	tagging := &AudioTagging{}
	tagging.impl = impl
	return tagging
}

// The user is responsible to invoke [DeleteOfflineStream]() to free
// the returned stream to avoid memory leak
func NewAudioTaggingStream(tagging *AudioTagging) *OfflineStream {
	stream := &OfflineStream{}
	stream.impl = C.SherpaOnnxAudioTaggingCreateOfflineStream(tagging.impl)
	return stream
}

func (tagging *AudioTagging) Compute(s *OfflineStream, topK int32) []AudioEvent {
	r := C.SherpaOnnxAudioTaggingCompute(tagging.impl, s.impl, C.int(topK))
	defer C.SherpaOnnxAudioTaggingFreeResults(r)
	result := make([]AudioEvent, 0)

	p := (*[1 << 25]*C.struct_SherpaOnnxAudioEvent)(unsafe.Pointer(r))
	i := 0
	for {
		if p[i] == nil {
			break
		}
		result = append(result, AudioEvent{
			Name:  C.GoString(p[i].name),
			Index: int(p[i].index),
			Prob:  float32(p[i].prob),
		})
		i += 1
	}
	return result
}

type OfflineSpeechDenoiserGtcrnModelConfig struct {
	Model string
}

type OfflineSpeechDenoiserDpdfNetModelConfig struct {
	Model              string
	AttenuationLimitDb float32
}

// VoxLock keeps the voice of one speaker (the caller) and removes the other
// voices. The model is from https://github.com/arbazsiddiqui/voxlock
type OfflineSpeechDenoiserVoxLockModelConfig struct {
	// Path to the VoxLock enroll model, e.g., enroll.onnx. It runs once on a
	// voice sample of the speaker to keep.
	EnrollModel string

	// Path to the VoxLock chunk model, e.g., chunk.onnx or chunk_int8.onnx.
	// It runs on each chunk of the audio.
	ChunkModel string

	// Optional. Path to a wave file with at least 3 seconds of the caller's
	// voice. VoxLock keeps this voice and removes the others. From a longer
	// file, it uses the loudest 3 seconds within the first 30 seconds. A file
	// that is shorter or cannot be read is ignored, as if it were empty. If
	// empty or ignored, the voice sample is taken from the input audio: the
	// offline denoiser uses the loudest 3 seconds in the first 15 seconds of
	// the input, and the online denoiser passes the audio through unchanged
	// until 3 seconds of speech have been heard, then uses that speech.
	VoiceSample string
}

type OfflineSpeechDenoiserModelConfig struct {
	Gtcrn      OfflineSpeechDenoiserGtcrnModelConfig
	DpdfNet    OfflineSpeechDenoiserDpdfNetModelConfig
	VoxLock    OfflineSpeechDenoiserVoxLockModelConfig
	NumThreads int32
	Debug      int32
	Provider   string
}

type OfflineSpeechDenoiserConfig struct {
	Model OfflineSpeechDenoiserModelConfig
}

type OfflineSpeechDenoiser struct {
	impl *C.struct_SherpaOnnxOfflineSpeechDenoiser
}

type OnlineSpeechDenoiserConfig struct {
	Model OfflineSpeechDenoiserModelConfig
}

type OnlineSpeechDenoiser struct {
	impl *C.struct_SherpaOnnxOnlineSpeechDenoiser
}

type DenoisedAudio struct {
	// Normalized samples in the range [-1, 1]
	Samples []float32

	SampleRate int
}

func floatPointer(samples []float32) *C.float {
	if len(samples) == 0 {
		return nil
	}

	return (*C.float)(&samples[0])
}

func denoisedAudioFromPointer(audio *C.struct_SherpaOnnxDenoisedAudio) *DenoisedAudio {
	if audio == nil {
		return &DenoisedAudio{}
	}

	defer C.SherpaOnnxDestroyDenoisedAudio(audio)

	ans := &DenoisedAudio{}
	ans.SampleRate = int(audio.sample_rate)
	n := int(audio.n)
	ans.Samples = make([]float32, n)

	if n == 0 || audio.samples == nil {
		return ans
	}

	denoisedSamples := unsafe.Slice(audio.samples, n)
	for i := 0; i < n; i++ {
		ans.Samples[i] = float32(denoisedSamples[i])
	}

	return ans
}

// Free the internal pointer inside the OfflineSpeechDenoiser to avoid memory leak.
func DeleteOfflineSpeechDenoiser(sd *OfflineSpeechDenoiser) {
	C.SherpaOnnxDestroyOfflineSpeechDenoiser(sd.impl)
	sd.impl = nil
}

// The user is responsible to invoke [DeleteOfflineSpeechDenoiser]() to free
// the returned tts to avoid memory leak
func NewOfflineSpeechDenoiser(config *OfflineSpeechDenoiserConfig) *OfflineSpeechDenoiser {
	c := C.struct_SherpaOnnxOfflineSpeechDenoiserConfig{}
	c.model.gtcrn.model = C.CString(config.Model.Gtcrn.Model)
	defer C.free(unsafe.Pointer(c.model.gtcrn.model))
	c.model.dpdfnet.model = C.CString(config.Model.DpdfNet.Model)
	defer C.free(unsafe.Pointer(c.model.dpdfnet.model))
	c.model.dpdfnet.attenuation_limit_db = C.float(config.Model.DpdfNet.AttenuationLimitDb)

	c.model.voxlock.enroll_model = C.CString(config.Model.VoxLock.EnrollModel)
	defer C.free(unsafe.Pointer(c.model.voxlock.enroll_model))
	c.model.voxlock.chunk_model = C.CString(config.Model.VoxLock.ChunkModel)
	defer C.free(unsafe.Pointer(c.model.voxlock.chunk_model))
	c.model.voxlock.voice_sample = C.CString(config.Model.VoxLock.VoiceSample)
	defer C.free(unsafe.Pointer(c.model.voxlock.voice_sample))

	c.model.num_threads = C.int(config.Model.NumThreads)
	c.model.debug = C.int(config.Model.Debug)

	c.model.provider = C.CString(config.Model.Provider)
	defer C.free(unsafe.Pointer(c.model.provider))

	impl := C.SherpaOnnxCreateOfflineSpeechDenoiser(&c)
	if impl == nil {
		return nil
	}

	sd := &OfflineSpeechDenoiser{}
	sd.impl = impl
	return sd
}

func (sd *OfflineSpeechDenoiser) Run(samples []float32, sampleRate int) *DenoisedAudio {
	audio := C.SherpaOnnxOfflineSpeechDenoiserRun(sd.impl, floatPointer(samples), C.int(len(samples)), C.int(sampleRate))
	return denoisedAudioFromPointer(audio)
}

func (audio *DenoisedAudio) Save(filename string) bool {
	s := C.CString(filename)
	defer C.free(unsafe.Pointer(s))

	ok := int(C.SherpaOnnxWriteWave(floatPointer(audio.Samples), C.int(len(audio.Samples)), C.int(audio.SampleRate), s))

	return ok == 1
}

func (sd *OfflineSpeechDenoiser) SampleRate() int {
	return int(C.SherpaOnnxOfflineSpeechDenoiserGetSampleRate(sd.impl))
}

// Free the internal pointer inside the OnlineSpeechDenoiser to avoid memory leak.
func DeleteOnlineSpeechDenoiser(sd *OnlineSpeechDenoiser) {
	C.SherpaOnnxDestroyOnlineSpeechDenoiser(sd.impl)
	sd.impl = nil
}

// The user is responsible to invoke [DeleteOnlineSpeechDenoiser]() to free
// the returned denoiser to avoid memory leak.
func NewOnlineSpeechDenoiser(config *OnlineSpeechDenoiserConfig) *OnlineSpeechDenoiser {
	c := C.struct_SherpaOnnxOnlineSpeechDenoiserConfig{}
	c.model.gtcrn.model = C.CString(config.Model.Gtcrn.Model)
	defer C.free(unsafe.Pointer(c.model.gtcrn.model))
	c.model.dpdfnet.model = C.CString(config.Model.DpdfNet.Model)
	defer C.free(unsafe.Pointer(c.model.dpdfnet.model))

	c.model.voxlock.enroll_model = C.CString(config.Model.VoxLock.EnrollModel)
	defer C.free(unsafe.Pointer(c.model.voxlock.enroll_model))
	c.model.voxlock.chunk_model = C.CString(config.Model.VoxLock.ChunkModel)
	defer C.free(unsafe.Pointer(c.model.voxlock.chunk_model))
	c.model.voxlock.voice_sample = C.CString(config.Model.VoxLock.VoiceSample)
	defer C.free(unsafe.Pointer(c.model.voxlock.voice_sample))

	c.model.num_threads = C.int(config.Model.NumThreads)
	c.model.debug = C.int(config.Model.Debug)

	c.model.provider = C.CString(config.Model.Provider)
	defer C.free(unsafe.Pointer(c.model.provider))

	impl := C.SherpaOnnxCreateOnlineSpeechDenoiser(&c)
	if impl == nil {
		return nil
	}

	sd := &OnlineSpeechDenoiser{}
	sd.impl = impl
	return sd
}

func (sd *OnlineSpeechDenoiser) Run(samples []float32, sampleRate int) *DenoisedAudio {
	audio := C.SherpaOnnxOnlineSpeechDenoiserRun(sd.impl, floatPointer(samples), C.int(len(samples)), C.int(sampleRate))
	return denoisedAudioFromPointer(audio)
}

func (sd *OnlineSpeechDenoiser) Flush() *DenoisedAudio {
	audio := C.SherpaOnnxOnlineSpeechDenoiserFlush(sd.impl)
	return denoisedAudioFromPointer(audio)
}

func (sd *OnlineSpeechDenoiser) Reset() {
	C.SherpaOnnxOnlineSpeechDenoiserReset(sd.impl)
}

func (sd *OnlineSpeechDenoiser) SampleRate() int {
	return int(C.SherpaOnnxOnlineSpeechDenoiserGetSampleRate(sd.impl))
}

func (sd *OnlineSpeechDenoiser) FrameShiftInSamples() int {
	return int(C.SherpaOnnxOnlineSpeechDenoiserGetFrameShiftInSamples(sd.impl))
}

func GetVersion() string {
	return C.GoString(C.SherpaOnnxGetVersionStr())
}

func GetGitSha1() string {
	return C.GoString(C.SherpaOnnxGetGitSha1())
}

func GetGitDate() string {
	return C.GoString(C.SherpaOnnxGetGitDate())
}

// GetOnnxruntimeVersion returns the onnxruntime version string used by the library.
func GetOnnxruntimeVersion() string {
	return C.GoString(C.SherpaOnnxGetOnnxruntimeVersionStr())
}

type OfflineSourceSeparationSpleeterModelConfig struct {
	Vocals        string
	Accompaniment string
}

// UvrConfig wraps SherpaOnnxOfflineSourceSeparationUvrModelConfig
type OfflineSourceSeparationUvrModelConfig struct {
	Model string
}

type OfflineSourceSeparationModelConfig struct {
	Spleeter   OfflineSourceSeparationSpleeterModelConfig
	Uvr        OfflineSourceSeparationUvrModelConfig
	NumThreads int
	Debug      bool
	Provider   string // e.g., "cpu", "cuda", "coreml"
}

// Config is the top-level configuration class
type OfflineSourceSeparationConfig struct {
	Model OfflineSourceSeparationModelConfig
}

type AudioBuffer struct {
	Samples           []float32
	ChannelCount      int
	SampleRate        int
	SamplesPerChannel int
	cWave             *C.SherpaOnnxMultiChannelWave // Pointer if C-managed
}

// NewAudioBuffer creates a buffer from Go-managed memory
func NewAudioBuffer(samples []float32, channelCount int, sampleRate int) *AudioBuffer {
	return &AudioBuffer{
		Samples:           samples,
		ChannelCount:      channelCount,
		SampleRate:        sampleRate,
		SamplesPerChannel: len(samples) / channelCount,
	}
}

// ReadWave reads from disk into C-managed memory (Zero-Copy)
// Note that you have to use AudioBuffer.Release() to avoid memory leak
func ReadWaveMultiChannel(filename string) *AudioBuffer {
	cStr := C.CString(filename)
	defer C.free(unsafe.Pointer(cStr))

	ptr := C.SherpaOnnxReadWaveMultiChannel(cStr)
	if ptr == nil {
		return nil
	}

	buf := &AudioBuffer{
		ChannelCount:      int(ptr.num_channels),
		SamplesPerChannel: int(ptr.num_samples),
		SampleRate:        int(ptr.sample_rate),
		cWave:             ptr,
	}

	total := buf.ChannelCount * buf.SamplesPerChannel
	// View C memory as a Go slice
	buf.Samples = unsafe.Slice((*float32)(unsafe.Pointer(*ptr.samples)), total)
	return buf
}

// Release manually frees C-allocated memory
func (b *AudioBuffer) Release() {
	if b.cWave != nil {
		C.SherpaOnnxFreeMultiChannelWave(b.cWave)
		b.cWave = nil
		b.Samples = nil
	}
}

func (b *AudioBuffer) Save(filename string) bool {
	if len(b.Samples) == 0 {
		return false
	}
	cStr := C.CString(filename)
	defer C.free(unsafe.Pointer(cStr))

	// Allocate the pointer array in C memory to avoid "Go pointer to Go pointer" panic.
	// We need an array of (float*) with size (ChannelCount).
	ptrSize := unsafe.Sizeof((*C.float)(nil))
	cPtrs := (*[1 << 20]*C.float)(C.malloc(C.size_t(uintptr(b.ChannelCount) * ptrSize)))
	defer C.free(unsafe.Pointer(cPtrs))

	for i := 0; i < b.ChannelCount; i++ {
		offset := i * b.SamplesPerChannel
		// It is safe to pass a pointer to Go memory as a C argument,
		// but NOT as a member of a Go-allocated struct/slice passed to C.
		cPtrs[i] = (*C.float)(unsafe.Pointer(&b.Samples[offset]))
	}

	res := C.SherpaOnnxWriteWaveMultiChannel(
		(**C.float)(unsafe.Pointer(cPtrs)),
		C.int32_t(b.SamplesPerChannel),
		C.int32_t(b.SampleRate),
		C.int32_t(b.ChannelCount),
		cStr,
	)
	return res == 1
}

type SourceSeparator struct {
	handle *C.SherpaOnnxOfflineSourceSeparation
}

// Please use SourceSeparator.Delete() to avoid memory leak
func NewSourceSeparator(cfg OfflineSourceSeparationConfig) *SourceSeparator {
	var cCfg C.SherpaOnnxOfflineSourceSeparationConfig

	// Map Model Config
	cCfg.model.num_threads = C.int32_t(cfg.Model.NumThreads)
	if cfg.Model.Debug {
		cCfg.model.debug = 1
	}

	// Helper to track and free C strings
	var allocated []*C.char
	toC := func(s string) *C.char {
		if s == "" {
			return nil
		}
		ptr := C.CString(s)
		allocated = append(allocated, ptr)
		return ptr
	}

	// String conversions
	cCfg.model.provider = toC(cfg.Model.Provider)
	cCfg.model.spleeter.vocals = toC(cfg.Model.Spleeter.Vocals)
	cCfg.model.spleeter.accompaniment = toC(cfg.Model.Spleeter.Accompaniment)
	cCfg.model.uvr.model = toC(cfg.Model.Uvr.Model)

	// Free strings after creation call
	defer func() {
		for _, ptr := range allocated {
			C.free(unsafe.Pointer(ptr))
		}
	}()

	h := C.SherpaOnnxCreateOfflineSourceSeparation(&cCfg)
	if h == nil {
		return nil
	}

	return &SourceSeparator{handle: h}
}

func (ss *SourceSeparator) Delete() {
	if ss.handle != nil {
		C.SherpaOnnxDestroyOfflineSourceSeparation(ss.handle)
		ss.handle = nil
	}
}

func (ss *SourceSeparator) Process(buf *AudioBuffer) []*AudioBuffer {
	if ss.handle == nil || len(buf.Samples) == 0 {
		return nil
	}

	// FIX: Allocate the pointer array in C memory
	ptrSize := unsafe.Sizeof((*C.float)(nil))
	cPtrs := (*[1 << 20]*C.float)(C.malloc(C.size_t(uintptr(buf.ChannelCount) * ptrSize)))
	defer C.free(unsafe.Pointer(cPtrs))

	for i := 0; i < buf.ChannelCount; i++ {
		offset := i * buf.SamplesPerChannel
		cPtrs[i] = (*C.float)(unsafe.Pointer(&buf.Samples[offset]))
	}

	cOut := C.SherpaOnnxOfflineSourceSeparationProcess(
		ss.handle,
		(**C.float)(unsafe.Pointer(cPtrs)),
		C.int32_t(buf.ChannelCount),
		C.int32_t(buf.SamplesPerChannel),
		C.int32_t(buf.SampleRate),
	)
	if cOut == nil {
		return nil
	}
	defer C.SherpaOnnxDestroySourceSeparationOutput(cOut)

	numStems := int(cOut.num_stems)
	sampleRate := int(cOut.sample_rate)
	stems := make([]*AudioBuffer, numStems)

	for i := 0; i < numStems; i++ {
		cStem := (*[1 << 20]C.SherpaOnnxSourceSeparationStem)(unsafe.Pointer(cOut.stems))[i]
		chCount := int(cStem.num_channels)
		sCount := int(cStem.n)

		flat := make([]float32, chCount*sCount)
		for c := 0; c < chCount; c++ {
			cChannelPtr := unsafe.Slice((**C.float)(unsafe.Pointer(cStem.samples)), chCount)[c]
			source := unsafe.Slice((*float32)(unsafe.Pointer(cChannelPtr)), sCount)
			copy(flat[c*sCount:], source)
		}
		stems[i] = NewAudioBuffer(flat, chCount, sampleRate)
	}

	return stems
}

// ============================================================
// Forced alignment
// ============================================================

// Alignment options of a forced aligner. A stream can override any of them
// before the alignment is computed. A value of 0 lets the C API use its
// default for that option.
type ForcedAlignmentOptions struct {
	Beam            float32 // Decoding beam of the alignment search; 0 means the default 10
	RetryBeam       float32 // Decoding beam of the retry pass; 0 means the default 40
	TransitionScale float32 // Transition-probability scale; 0 means the default 1
	SelfLoopScale   float32 // Self-loop probability scale; 0 means the default 0.1
	AcousticScale   float32 // Acoustic likelihood scale; 0 means the default 0.1
}

// Configuration of a ForcedAligner.
type ForcedAlignerConfig struct {
	// ModelDir is the directory of one forced-alignment acoustic model.
	// Required files: meta.json (feature chain + silence/OOV parameters),
	// final.alimdl (the alignment model, kaldi format: TransitionModel +
	// AmDiagGmm; note it is final.alimdl, NOT final.mdl), tree (the
	// context dependency tree), lda.mat (required iff the feature chain is
	// splice+LDA) and phones.txt (optional phone table; falls back to the
	// phones list in meta.json when missing). Other files of the upstream
	// model bundles are unused and ignored; missing required files are
	// reported by name.
	ModelDir string

	// Lexicon is the pronunciation dictionary used to build the lexicon
	// FST. One pronunciation per line: "key [probability columns ...]
	// phone1 phone2 ...". Probability columns are ignored. Several lines
	// under one key give several pronunciations of the same word/character
	// and ALL are kept: each becomes a parallel path in the lexicon FST and
	// the acoustics pick the one used by the alignment. A multi-token key
	// writes one " || " separated phone group per word/character
	// ("银行 || i n || h a ŋ"); single-token keys need no " || "
	// ("行 x a ŋ"). Words without a pronunciation are reported as
	// out-of-vocabulary and aligned as the model's OOV phone.
	Lexicon string

	Options ForcedAlignmentOptions // Default alignment options
	Debug   int                    // True to print debug information
}

// One aligned interval: a phone in the "phones" tier or a word in the
// "words" tier.
type AlignmentInterval struct {
	Start float32 // Start time in seconds
	End   float32 // End time in seconds

	// Text is the label of this interval: the word for a word interval, the
	// phone symbol for a phone interval. It is empty for a silence gap in
	// the "words" tier (Praat interval tiers must tile the full time range,
	// so the gaps between words are intervals with empty text).
	Text string
}

// One tier of the alignment (phones or words).
type AlignmentTier struct {
	Name      string // "phones" or "words"; never empty
	Intervals []AlignmentInterval
}

// The result of ForcedAligner.Compute(): the phone and word boundaries of
// one utterance, and the same content as a Praat TextGrid.
type ForcedAlignmentResult struct {
	Duration float32 // Duration of the aligned audio in seconds

	// Tiers are the alignment tiers: Tiers[0].Name == "phones",
	// Tiers[1].Name == "words". Empty for an empty result.
	Tiers []AlignmentTier

	// TextGrid is the alignment as a Praat TextGrid string. Write it to a
	// .TextGrid file and open it with Praat (https://www.fon.hum.uva.nl/praat/)
	// to visualize the phone and word boundaries. Empty for an empty result.
	TextGrid string
}

type ForcedAligner struct {
	impl *C.struct_SherpaOnnxForcedAligner
}

// NewForcedAligner creates a forced aligner from a model directory and a
// pronunciation dictionary. It returns nil on failure, e.g. a missing
// model file; see stderr for the reason.
func NewForcedAligner(config *ForcedAlignerConfig) *ForcedAligner {
	cfg := C.struct_SherpaOnnxForcedAlignerConfig{}
	cfg.model_dir = C.CString(config.ModelDir)
	defer C.free(unsafe.Pointer(cfg.model_dir))
	cfg.lexicon = C.CString(config.Lexicon)
	defer C.free(unsafe.Pointer(cfg.lexicon))
	cfg.options.beam = C.float(config.Options.Beam)
	cfg.options.retry_beam = C.float(config.Options.RetryBeam)
	cfg.options.transition_scale = C.float(config.Options.TransitionScale)
	cfg.options.self_loop_scale = C.float(config.Options.SelfLoopScale)
	cfg.options.acoustic_scale = C.float(config.Options.AcousticScale)
	cfg.debug = C.int(config.Debug)

	impl := C.SherpaOnnxCreateForcedAligner(&cfg)
	if impl == nil {
		return nil
	}
	a := &ForcedAligner{}
	a.impl = impl
	return a
}

// DeleteForcedAligner frees the memory of a forced aligner.
//
// The user is responsible to invoke [DeleteForcedAligner]() to free the
// memory.
func DeleteForcedAligner(a *ForcedAligner) {
	C.SherpaOnnxDestroyForcedAligner(a.impl)
	a.impl = nil
}

// CreateStream creates an utterance stream. Fill it with
// [OfflineStream.AcceptWaveform](), then pass it to
// [ForcedAligner.Compute]().
//
// The user is responsible to invoke [DeleteOfflineStream]() to free it.
func (a *ForcedAligner) CreateStream() *OfflineStream {
	stream := &OfflineStream{}
	stream.impl = C.SherpaOnnxForcedAlignerCreateStream(a.impl)
	return stream
}

// Compute computes the alignment of one utterance.
//
// It returns nil when the alignment itself fails. The documented empty
// result (empty text, no features, every word out-of-vocabulary, or word
// boundaries cannot be recovered) comes back non-nil with empty Tiers and
// an empty TextGrid.
func (a *ForcedAligner) Compute(s *OfflineStream, text string) *ForcedAlignmentResult {
	inputText := C.CString(text)
	defer C.free(unsafe.Pointer(inputText))

	p := C.SherpaOnnxForcedAlignerCompute(a.impl, s.impl, inputText)
	if p == nil {
		return nil
	}
	defer C.SherpaOnnxDestroyForcedAlignmentResult(p)

	// Everything is copied into Go values before the deferred free runs.
	result := &ForcedAlignmentResult{}
	result.Duration = float32(p.duration)
	result.TextGrid = C.GoString(p.textgrid)

	n := int(p.num_tiers)
	if n == 0 || p.tiers == nil {
		return result
	}
	result.Tiers = make([]AlignmentTier, n)
	tiers := unsafe.Slice(p.tiers, n)
	for i := 0; i < n; i++ {
		t := tiers[i]
		tier := AlignmentTier{Name: C.GoString(t.name)}

		m := int(t.num_intervals)
		if m > 0 && t.intervals != nil {
			tier.Intervals = make([]AlignmentInterval, m)
			intervals := unsafe.Slice(t.intervals, m)
			for k := 0; k < m; k++ {
				iv := intervals[k]
				tier.Intervals[k] = AlignmentInterval{
					Start: float32(iv.start),
					End:   float32(iv.end),
					Text:  C.GoString(iv.text),
				}
			}
		}

		result.Tiers[i] = tier
	}

	return result
}
