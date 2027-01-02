/**
 * Centralized JSDoc typedefs for the Node addon API.
 * These typedefs mirror the shapes produced/consumed by the C++ bindings
 * in `scripts/node-addon-api/src/*` and by the underlying SherpaOnnx C API.
 *
 * Keep these typedefs specialized (no `any`/`unknown`) and concise.
 */

/**
 * Opaque handle types returned by native constructors. These are opaque
 * JavaScript objects backed by native pointers. Do not introspect or
 * mutate their internals; pass them to the API functions as-is.
 *
 * @typedef {Object} OfflineStreamHandle
 * @see src/non-streaming-asr.cc
 */

/**
 * @typedef {Object} OnlineStreamHandle
 * @see src/streaming-asr.cc
 */

/**
 * @typedef {Object} OfflineRecognizerHandle
 * @see src/non-streaming-asr.cc
 */

/**
 * @typedef {Object} OnlineRecognizerHandle
 * @see src/streaming-asr.cc
 */

/**
 * @typedef {Object} DisplayHandle
 * @see src/streaming-asr.cc
 */

/**
 * @typedef {Object} CircularBufferHandle
 * @see src/vad.cc
 */

/**
 * @typedef {Object} VoiceActivityDetectorHandle
 * @see src/vad.cc
 */

/**
 * @typedef {Object} AudioTaggingHandle
 * @see src/audio-tagging.cc
 */

/**
 * @typedef {Object} OfflinePunctuationHandle
 * @see src/offline-punctuation.cc
 */

/**
 * @typedef {Object} LinearResamplerHandle
 * @see src/resampler.cc
 */

/**
 * @typedef {Object} OfflineTtsHandle
 * @see src/non-streaming-tts.cc
 */

/**
 * @typedef {Object} OnlinePunctuationHandle
 * @see src/punctuation.cc
 */

/**
 * @typedef {Object} KeywordSpotterHandle
 * @see src/keyword-spotter.cc
 */

/**
 * @typedef {Object} SpeakerEmbeddingExtractorHandle
 * @see src/speaker-identification.cc
 */

/**
 * @typedef {Object} SpeakerEmbeddingManagerHandle
 * @see src/speaker-identification.cc
 */

/**
 * @typedef {Object} SpokenLanguageIdentificationHandle
 * @see src/spoken-language-identification.cc
 */

/**
 * @typedef {Object} OfflineSpeakerDiarizationHandle
 * @see src/non-streaming-speaker-diarization.cc
 */

/**
 * @typedef {Object} OfflineSpeechDenoiserHandle
 * @see src/non-streaming-speech-denoiser.cc
 */

/**
 * @typedef {Object} OfflineSourceSeparationHandle
 * @see src/offline-source-separation.cc
 */

/**
 * @typedef {Object} OfflineMachineTranslationHandle
 * @see src/offline-machine-translation.cc
 */

/**
 * @typedef {Object} OfflineTextStreamHandle
 * @see src/offline-machine-translation.cc
 */

/**
 * @typedef {Object} OnlineSpeechDenoiserHandle
 * @see src/online-speech-denoiser.cc
 */

/**
 * A single audio event returned by AudioTagging.compute().
 * @typedef {Object} AudioEvent
 * @property {string} name - The event name.
 * @property {number} prob - Probability in [0,1].
 * @property {number} index - Index (integer) of the event.
 */

/**
 * AudioTagging specific model config for Zipformer variant
 * @typedef {Object} AudioTaggingZipformerModelConfig
 * @property {string} [model]
 */

/**
 * AudioTagging model config.
 * @typedef {Object} AudioTaggingModelConfig
 * @property {AudioTaggingZipformerModelConfig} [zipformer]
 * @property {string} [ced]
 * @property {number} [numThreads]
 * @property {boolean|number} [debug]
 * @property {string} [provider]
 */

/**
 * AudioTagging configuration passed to constructor.
 * @typedef {Object} AudioTaggingConfig
 * @property {AudioTaggingModelConfig} [model]
 * @property {string} [labels]
 * @property {number} [topK]
 */

/**
 * Waveform input object used by acceptWaveform methods.
 * @typedef {Object} Waveform
 * @property {Float32Array} samples - Float32Array of samples in [-1, 1].
 * @property {number} sampleRate - Sample rate as an integer (e.g., 16000).
 */

/**
 * Feature config used by recognizers and models.
 * @typedef {Object} FeatureConfig
 * @property {number} [sampleRate]
 * @property {number} [featureDim]
 */

/**
 * Silero VAD model config
 * @typedef {Object} SileroVadModelConfig
 * @property {string} [model]
 * @property {number} [threshold]
 * @property {number} [minSilenceDuration]
 * @property {number} [minSpeechDuration]
 * @property {number} [windowSize]
 * @property {number} [maxSpeechDuration]
 */

/**
 * Ten-VAD model config
 * @typedef {Object} TenVadModelConfig
 * @property {string} [model]
 * @property {number} [threshold]
 * @property {number} [minSilenceDuration]
 * @property {number} [minSpeechDuration]
 * @property {number} [windowSize]
 * @property {number} [maxSpeechDuration]
 */

/**
 * FireRed VAD model config
 * @typedef {Object} FireRedVadModelConfig
 * @property {string} [model]
 * @property {number} [threshold]
 * @property {number} [minSilenceDuration]
 * @property {number} [minSpeechDuration]
 * @property {number} [maxSpeechDuration]
 */

/**
 * Voice activity detector configuration.
 * @typedef {Object} VadConfig
 * @property {SileroVadModelConfig} [sileroVad]
 * @property {TenVadModelConfig} [tenVad]
 * @property {FireRedVadModelConfig} [fireRedVad]
 * @property {number} [numThreads]
 * @property {string} [provider]
 * @property {boolean|number} [debug]
 */

/**
 * Offline Transducer model config
 * @typedef {Object} OfflineTransducerModelConfig
 * @property {string} [encoder]
 * @property {string} [decoder]
 * @property {string} [joiner]
 */

/**
 * Offline Paraformer model config
 * @typedef {Object} OfflineParaformerModelConfig
 * @property {string} [model]
 */

/**
 * Offline Zipformer CTC model config
 * @typedef {Object} OfflineZipformerCtcModelConfig
 * @property {string} [model]
 */

/**
 * Offline Wenet CTC model config
 * @typedef {Object} OfflineWenetCtcModelConfig
 * @property {string} [model]
 */

/**
 * Offline Omnilingual ASR CTC model config
 * @typedef {Object} OfflineOmnilingualAsrCtcModelConfig
 * @property {string} [model]
 */

/**
 * Offline Med ASR CTC model config
 * @typedef {Object} OfflineMedAsrCtcModelConfig
 * @property {string} [model]
 */

/**
 * Offline Dolphin model config
 * @typedef {Object} OfflineDolphinModelConfig
 * @property {string} [model]
 */

/**
 * Offline NeMo CTC model config
 * @typedef {Object} OfflineNeMoCtcModelConfig
 * @property {string} [model]
 */

/**
 * Offline Canary model config
 * @typedef {Object} OfflineCanaryModelConfig
 * @property {string} [encoder]
 * @property {string} [decoder]
 * @property {string} [srcLang]
 * @property {string} [tgtLang]
 * @property {number} [usePnc]
 */

/**
 * Offline Whisper model config
 * @typedef {Object} OfflineWhisperModelConfig
 * @property {string} [encoder]
 * @property {string} [decoder]
 * @property {string} [language]
 * @property {string} [task]
 * @property {number} [tailPaddings]
 */

/**
 * Offline FireRed ASR model config
 * @typedef {Object} OfflineFireRedAsrModelConfig
 * @property {string} [encoder]
 * @property {string} [decoder]
 */

/**
 * Offline Moonshine model config
 * @typedef {Object} OfflineMoonshineModelConfig
 * @property {string} [preprocessor]
 * @property {string} [encoder]
 * @property {string} [uncachedDecoder]
 * @property {string} [cachedDecoder]
 */

/**
 * Offline TDNN model config
 * @typedef {Object} OfflineTdnnModelConfig
 * @property {string} [model]
 */

/**
 * Offline SenseVoice model config
 * @typedef {Object} OfflineSenseVoiceModelConfig
 * @property {string} [model]
 * @property {string} [language]
 * @property {number} [useInverseTextNormalization]
 */

/**
 * Offline Cohere Transcribe model config
 * @typedef {Object} OfflineCohereTranscribeModelConfig
 * @property {string} [encoder]
 * @property {string} [decoder]
 * @property {string} [language]
 * @property {number} [usePunct]
 * @property {number} [useItn]
 */

/**
 * Offline w2v-BERT 2.0 CTC model config
 * @typedef {Object} OfflineW2vBertCtcModelConfig
 * @property {string} [model]
 */

/**
 * Exported Kaldi nnet3 (Vosk ONNX) model config, shared by online/offline ASR.
 * Features, decoder options, and vocabulary are loaded from this directory;
 * no tokens file or feature dimensions are needed.
 * @typedef {Object} KaldiModelConfig
 * @property {string} [modelDir] Directory containing am/, conf/, ivector/, graph/.
 */

/**
 * Offline model config.
 * @typedef {Object} OfflineModelConfig
 * @property {OfflineTransducerModelConfig} [transducer]
 * @property {OfflineParaformerModelConfig} [paraformer]
 * @property {OfflineZipformerCtcModelConfig} [zipformerCtc]
 * @property {OfflineWenetCtcModelConfig} [wenetCtc]
 * @property {OfflineOmnilingualAsrCtcModelConfig} [omnilingual]
 * @property {OfflineMedAsrCtcModelConfig} [medasr]
 * @property {OfflineDolphinModelConfig} [dolphin]
 * @property {OfflineNeMoCtcModelConfig} [nemoCtc]
 * @property {OfflineCanaryModelConfig} [canary]
 * @property {OfflineWhisperModelConfig} [whisper]
 * @property {OfflineFireRedAsrModelConfig} [fireRedAsr]
 * @property {OfflineMoonshineModelConfig} [moonshine]
 * @property {OfflineTdnnModelConfig} [tdnn]
 * @property {OfflineSenseVoiceModelConfig} [senseVoice]
 * @property {OfflineCohereTranscribeModelConfig} [cohereTranscribe]
 * @property {OfflineW2vBertCtcModelConfig} [w2vBertCtc]
 * @property {KaldiModelConfig} [kaldi]
 * @property {string} [tokens]
 * @property {number} [numThreads]
 * @property {boolean|number} [debug]
 * @property {string} [provider]
 */

/**
 * Transducer model config
 * @typedef {Object} TransducerModelConfig
 * @property {string} [encoder]
 * @property {string} [decoder]
 * @property {string} [joiner]
 */

/**
 * Paraformer model config
 * @typedef {Object} ParaformerModelConfig
 * @property {string} [encoder]
 * @property {string} [decoder]
 */

/**
 * Zipformer2 CTC model config
 * @typedef {Object} Zipformer2CtcModelConfig
 * @property {string} [model]
 */

/**
 * NeMo CTC model config
 * @typedef {Object} NemoCtcModelConfig
 * @property {string} [model]
 */

/**
 * Tone CTC model config
 * @typedef {Object} ToneCtcModelConfig
 * @property {string} [model]
 */

/**
 * Online model config (subset of C++ `OnlineModelConfig`).
 * @typedef {Object} OnlineModelConfig
 * @property {TransducerModelConfig} [transducer]
 * @property {ParaformerModelConfig} [paraformer]
 * @property {Zipformer2CtcModelConfig} [zipformer2Ctc]
 * @property {NemoCtcModelConfig} [nemoCtc]
 * @property {ToneCtcModelConfig} [toneCtc]
 * @property {KaldiModelConfig} [kaldi]
 * @property {string} [tokens]
 * @property {number} [numThreads]
 * @property {boolean|number} [debug]
 * @property {string} [provider]
 * @property {string} [modelType]
 * @property {string} [modelingUnit]
 * @property {string} [bpeVocab]
 * @property {string} [tokensBuf]
 * @property {number} [tokensBufSize]
 */

/**
 * Homophone replacer configuration used both in online and offline recognizers.
 * @typedef {Object} HomophoneReplacerConfig
 * @property {string} [lexicon]
 * @property {string} [ruleFsts]
 */

/**
 * Online recognizer configuration passed to createOnlineRecognizer.
 * @typedef {Object} OnlineRecognizerConfig
 * @property {FeatureConfig} [featConfig]
 * @property {OnlineModelConfig} [modelConfig]
 * @property {HomophoneReplacerConfig} [hr]
 * @property {string} [decodingMethod]
 * @property {number} [maxActivePaths]
 * @property {boolean|number} [enableEndpoint]
 * @property {number} [rule1MinTrailingSilence]
 * @property {number} [rule2MinTrailingSilence]
 * @property {number} [rule3MinUtteranceLength]
 * @property {string} [hotwordsFile]
 * @property {number} [hotwordsScore]
 * @property {string} [ruleFsts]
 * @property {string} [ruleFars]
 * @property {number} [blankPenalty]
 */

/**
 * CTC FST decoder options for offline CTC models.
 * @typedef {Object} OfflineCtcFstDecoderConfig
 * @property {string} [graph] - Path to the decoding graph.
 * @property {number} [maxActive] - Decoder max-active setting. 0 means 3000.
 */

/**
 * Offline recognizer config passed to createOfflineRecognizer.
 * @typedef {Object} OfflineRecognizerConfig
 * @property {FeatureConfig} [featConfig]
 * @property {OfflineModelConfig} [modelConfig]
 * @property {OfflineCtcFstDecoderConfig} [ctcFstDecoderConfig]
 */

/**
 * Wave object returned by readWave and used by writeWave.
 * @typedef {Object} WaveObject
 * @property {Float32Array} samples - 1-D float32 samples in [-1, 1].
 * @property {number} sampleRate - Sample rate as an integer (e.g., 16000).
 * @see src/wave-reader.cc
 */

/**
 * Multi-channel wave object returned by readWaveMultiChannel and used by
 * writeWaveMultiChannel.
 * @typedef {Object} MultiChannelWaveObject
 * @property {Float32Array[]} samples - samples[c] holds channel c 1-D float32
 *   samples in [-1, 1]. All channels have the same number of samples.
 * @property {number} sampleRate - Sample rate as an integer (e.g., 44100).
 * @see src/wave-reader.cc
 */

/**
 * Speech segment returned by Vad.front().
 * @typedef {Object} SpeechSegment
 * @property {number} start - Start index (int64 sample position) of this segment.
 * @property {Float32Array} samples - Float32Array of samples.
 * @see src/vad.cc
 */

/**
 * Audio returned by TTS and speech denoiser.
 * @typedef {Object} GeneratedAudio
 * @property {Float32Array} samples - The generated/denoised audio samples.
 * @property {number} sampleRate - Sample rate in Hz.
 * @see src/non-streaming-tts.cc
 * @see src/non-streaming-speech-denoiser.cc
 */

/**
 * @typedef {Object} GenerationConfig
 * @property {number=} silenceScale
 * @property {number=} speed
 * @property {number=} sid
 * @property {number=} numSteps
 *
 * @property {Float32Array=} referenceAudio
 * @property {number=} referenceSampleRate
 * @property {string=} referenceText
 *
 * @property {{[key: string]: number | string}} [extra]
 *
 * @property {number[][]} [phonemeCodepoints] - Pre-phonemized input as
 *           Unicode codepoints, one inner array per sentence. When set, it is
 *           used in place of the text argument. Mutually exclusive with
 *           `tokens`.
 * @property {string[][]} [tokens] - Pre-tokenized input, e.g. Chinese pinyin
 *           like "zhong1", one inner array per sentence. Mutually exclusive
 *           with `phonemeCodepoints`.
 */


/**
 * TTS request object passed to generate/generateAsync.
 * @typedef {Object} TtsRequest
 * @property {string} text - Input text to synthesize.
 * @property {number} sid - Speaker id (integer).
 * @property {number} speed - Playback speed (float).
 * @property {boolean} [enableExternalBuffer=true] - Whether to use an external
 *           buffer.
 * @property {GenerationConfig=} generationConfig - Optional
 */

/**
 * Spoken Language ID whisper config
 * @typedef {Object} SpokenLanguageIdentificationWhisperConfig
 * @property {string} [encoder]
 * @property {string} [decoder]
 * @property {number} [tailPaddings]
 */

/**
 * SpokenLanguageIdentification config
 * @typedef {Object} SpokenLanguageIdentificationConfig
 * @property {SpokenLanguageIdentificationWhisperConfig} [whisper]
 * @property {number} [numThreads]
 * @property {boolean|number} [debug]
 * @property {string} [provider]
 */

/**
 * Speaker embedding extractor config
 * @typedef {Object} SpeakerEmbeddingExtractorConfig
 * @property {string} [model]
 * @property {number} [numThreads]
 * @property {boolean|number} [debug]
 * @property {string} [provider]
 */

/**
 * Offline punctuation model config
 * @typedef {Object} OfflinePunctuationModelConfig
 * @property {string} [ctTransformer]
 * @property {number} [numThreads]
 * @property {boolean|number} [debug]
 * @property {string} [provider]
 */

/**
 * Offline punctuation config
 * @typedef {Object} OfflinePunctuationConfig
 * @property {OfflinePunctuationModelConfig} [model]
 */

/**
 * Online punctuation model config
 * @typedef {Object} OnlinePunctuationModelConfig
 * @property {string} [cnnBilstm]
 * @property {string} [bpeVocab]
 * @property {number} [numThreads]
 * @property {boolean|number} [debug]
 * @property {string} [provider]
 */

/**
 * Online punctuation config
 * @typedef {Object} OnlinePunctuationConfig
 * @property {OnlinePunctuationModelConfig} [model]
 */

/**
 * Generic audio processing request used by denoisers/tts generators.
 * @typedef {Object} AudioProcessRequest
 * @property {Float32Array} samples
 * @property {number} sampleRate
 * @property {boolean} [enableExternalBuffer]
 */

/**
 * Offline TTS model configs
 * @typedef {Object} OfflineTtsVitsModelConfig
 * @property {string} [model]
 * @property {string} [lexicon]
 * @property {string} [tokens]
 * @property {string} [dataDir] - Deprecated. Ignored. Use lexicon, or
 *           phonemeCodepoints or tokens instead.
 * @property {number} [noiseScale]
 * @property {number} [noiseScaleW]
 * @property {number} [lengthScale]
 */

/**
 * @typedef {Object} OfflineTtsMatchaModelConfig
 * @property {string} [acousticModel]
 * @property {string} [vocoder]
 * @property {string} [lexicon]
 * @property {string} [tokens]
 * @property {string} [dataDir] - Deprecated. Ignored. Use lexicon, or
 *           phonemeCodepoints or tokens instead.
 * @property {number} [noiseScale]
 * @property {number} [lengthScale]
 */

/**
 * @typedef {Object} OfflineTtsKokoroModelConfig
 * @property {string} [model]
 * @property {string} [voices]
 * @property {string} [tokens]
 * @property {string} [dataDir] - Deprecated. Ignored. Use lexicon, or
 *           phonemeCodepoints or tokens instead.
 * @property {number} [lengthScale]
 * @property {string} [lexicon]
 * @property {string} [lang]
 */

/**
 * @typedef {Object} OfflineTtsKittenModelConfig
 * @property {string} [model]
 * @property {string} [voices]
 * @property {string} [tokens]
 * @property {string} [lexicon]
 * @property {string} [dataDir] - Deprecated. Ignored. Use lexicon, or
 *           phonemeCodepoints or tokens instead.
 * @property {number} [lengthScale]
 */

/**
 * @typedef {Object} OfflineTtsZipvoiceModelConfig
 * @property {string} [tokens]
 * @property {string} [encoder]
 * @property {string} [decoder]
 * @property {string} [vocoder]
 * @property {string} [dataDir] - Deprecated. Ignored. Use lexicon, or
 *           phonemeCodepoints or tokens instead.
 * @property {string} [lexicon]
 * @property {number} [featScale]
 * @property {number} [tShift]
 * @property {number} [targetRms]
 * @property {number} [guidanceScale]
 */

/**
 * @typedef {Object} OfflineTtsPocketModelConfig
 * @property {string} [lmFlow]
 * @property {string} [lmMain]
 * @property {string} [encoder]
 * @property {string} [decoder]
 * @property {string} [textConditioner]
 * @property {string} [vocabJson]
 * @property {string} [tokenScoresJson]
 * @property {number} [voiceEmbeddingCacheCapacity]
 */

/**
 * Offline TTS model config
 * @typedef {Object} OfflineTtsModelConfig
 * @property {OfflineTtsVitsModelConfig} [vits]
 * @property {OfflineTtsMatchaModelConfig} [matcha]
 * @property {OfflineTtsKokoroModelConfig} [kokoro]
 * @property {OfflineTtsKittenModelConfig} [kitten]
 * @property {OfflineTtsZipvoiceModelConfig} [zipvoice]
 * @property {OfflineTtsPocketModelConfig} [pocket]
 */

/**
 * Offline TTS configuration (partial, commonly used props).
 * @typedef {Object} OfflineTtsConfig
 * @property {OfflineTtsModelConfig} [model]
 * @property {number} [maxNumSentences]
 * @property {number} [silenceScale]
 * @property {number} [numThreads]
 * @property {string} [provider]
 */

/**
 * Offline Speech Denoiser model config
 * @typedef {Object} OfflineSpeechDenoiserGtcrnModelConfig
 * @property {string} [model]
 */

/**
 * Offline Speech Denoiser model config
 * @typedef {Object} OfflineSpeechDenoiserDpdfNetModelConfig
 * @property {string} [model]
 * @property {number} [attenuationLimitDb] Offline attenuation limit in dB.
 */

/**
 * VoxLock target-speaker voice isolation model config.
 *
 * VoxLock keeps the voice of one speaker (the caller) and removes the other
 * voices. The model is from https://github.com/arbazsiddiqui/voxlock
 *
 * @typedef {Object} OfflineSpeechDenoiserVoxLockModelConfig
 * @property {string} [enrollModel] Path to the enroll model, e.g.,
 *   `enroll.onnx`. It runs once on a voice sample of the speaker to keep.
 * @property {string} [chunkModel] Path to the chunk model, e.g., `chunk.onnx`
 *   or `chunk_int8.onnx`. It runs on each chunk of the audio.
 * @property {string} [voiceSample] Optional. Path to a wave file with at least
 *   3 seconds of the caller's voice. VoxLock keeps this voice and removes the
 *   others. From a longer file, it uses the loudest 3 seconds within the first
 *   30 seconds. A file that is shorter or cannot be read is ignored, as if it
 *   were empty. If empty or ignored, the voice sample is taken from the input
 *   audio: the offline denoiser uses the loudest 3 seconds in the first 15
 *   seconds of the input, and the online denoiser passes the audio through
 *   unchanged until 3 seconds of speech have been heard, then uses that
 *   speech.
 */

/**
 * Offline Speech Denoiser model config
 * @typedef {Object} OfflineSpeechDenoiserModelConfig
 * @property {OfflineSpeechDenoiserGtcrnModelConfig} [gtcrn]
 * @property {OfflineSpeechDenoiserDpdfNetModelConfig} [dpdfnet]
 * @property {OfflineSpeechDenoiserVoxLockModelConfig} [voxlock]
 * @property {number} [numThreads]
 * @property {boolean|number} [debug]
 * @property {string} [provider]
 */

/**
 * Offline Speech Denoiser configuration (partial).
 * @typedef {Object} OfflineSpeechDenoiserConfig
 * @property {OfflineSpeechDenoiserModelConfig} [model]
 */

/**
 * Online Speech Denoiser configuration (partial).
 * @typedef {Object} OnlineSpeechDenoiserConfig
 * @property {OfflineSpeechDenoiserModelConfig} [model]
 */

/**
 * Offline speaker segmentation (pyannote) model config
 * @typedef {Object} OfflineSpeakerSegmentationPyannoteModelConfig
 * @property {string} [model]
 * @property {number} [windowShiftRatio=0.1]
 */

/**
 * Offline speaker segmentation model config
 * @typedef {Object} OfflineSpeakerSegmentationModelConfig
 * @property {OfflineSpeakerSegmentationPyannoteModelConfig} [pyannote]
 * @property {number} [numThreads]
 * @property {boolean|number} [debug]
 * @property {string} [provider]
 */

/**
 * Offline Speaker Diarization configuration (partial).
 * @typedef {Object} OfflineSpeakerDiarizationConfig
 * @property {OfflineSpeakerSegmentationModelConfig} [segmentation]
 * @property {SpeakerEmbeddingExtractorConfig} [embedding]
 * @property {FastClusteringConfig} [clustering]
 * @property {number} [minDurationOn]
 * @property {number} [minDurationOff]
 */

/**
 * Fast clustering configuration used by diarization.
 * @typedef {Object} FastClusteringConfig
 * @property {number} [numClusters]
 * @property {number} [threshold]
 */

/**
 * SpeakerEmbeddingManager add-multi flattened object
 * @typedef {Object} SpeakerEmbeddingManagerAddListFlattenedObj
 * @property {string} name
 * @property {Float32Array} vv
 * @property {number} n
 */

/**
 * SpeakerEmbeddingManager search object
 * @typedef {Object} SpeakerEmbeddingManagerSearchObj
 * @property {Float32Array} v
 * @property {number} threshold
 */

/**
 * SpeakerEmbeddingManager verify object
 * @typedef {Object} SpeakerEmbeddingManagerVerifyObj
 * @property {string} name
 * @property {Float32Array} v
 * @property {number} threshold
 */

/**
 * KeywordSpotter config (partial)
 * @typedef {Object} KeywordSpotterConfig
 * @property {FeatureConfig} [featConfig]
 * @property {OfflineModelConfig} [modelConfig]
 * @property {number} [maxActivePaths]
 * @property {number} [numTrailingBlanks]
 * @property {number} [keywordsScore]
 * @property {number} [keywordsThreshold]
 * @property {string} [keywordsFile]
 */

/**
 * Offline recognition result returned by `getOfflineStreamResultAsJson`.
 * See `OfflineRecognitionResult::AsJsonString()` in C++ for precise fields.
 * @typedef {Object} OfflineRecognizerResult
 * @property {string} lang
 * @property {string} emotion
 * @property {string} event
 * @property {string} text
 * @property {number[]} timestamps
 * @property {number[]} durations
 * @property {string[]} tokens
 * @property {number[]} ys_log_probs
 * @property {number[]} words
 */

/**
 * Online recognition result returned by `getOnlineStreamResultAsJson`.
 * See `OnlineRecognizerResult::AsJsonString()` in C++.
 * @typedef {Object} OnlineRecognizerResult
 * @property {string} text
 * @property {string[]} tokens
 * @property {number[]} timestamps
 * @property {number[]} ys_probs
 * @property {number[]} lm_probs
 * @property {number[]} context_scores
 * @property {number} segment
 * @property {number[]} words
 * @property {number} num_trailing_blanks
 * @property {number} start_time
 * @property {boolean} is_final
 * @property {boolean} is_eof
 */

/**
 * Keyword spotter result returned by `getKeywordResultAsJson`.
 * @typedef {Object} KeywordResult
 * @property {number} start_time
 * @property {string} keyword
 * @property {number[]} timestamps
 * @property {string[]} tokens
 */

/**
 * Speaker diarization segment returned by `offlineSpeakerDiarizationProcess`.
 * @typedef {Object} SpeakerDiarizationSegment
 * @property {number} start - start time in seconds
 * @property {number} end - end time in seconds
 * @property {number} speaker - speaker id (integer)
 */

/**
 * Speaker embedding entry used by SpeakerEmbeddingManager.add
 * @typedef {Object} SpeakerEmbeddingEntry
 * @property {string} name - speaker name
 * @property {Float32Array} v - embedding vector
 */

/**
 * @typedef {Object} OfflineStreamObject
 * @property {OfflineStreamHandle} handle
 */

/**
 * @typedef {Object} OnlineStreamObject
 * @property {OnlineStreamHandle} handle
 */

/**
 * @typedef {Object} DisplayObject
 * @property {DisplayHandle} handle
 */

/**
 * @typedef {Object} OfflineSourceSeparationSpleeterModelConfig
 * @property {string} vocals - Path to the vocals ONNX model.
 * @property {string} accompaniment - Path to the accompaniment ONNX model.
 */

/**
 * @typedef {Object} OfflineSourceSeparationUvrModelConfig
 * @property {string} model - Path to the UVR (MDX-Net) ONNX model.
 */

/**
 * @typedef {Object} OfflineSourceSeparationModelConfig
 * @property {OfflineSourceSeparationSpleeterModelConfig} [spleeter]
 * @property {OfflineSourceSeparationUvrModelConfig} [uvr]
 * @property {number} [numThreads=1] - Positive int32 thread count.
 * @property {boolean|number} [debug]
 * @property {string} [provider]
 */

/**
 * @typedef {Object} OfflineSourceSeparationConfig
 * @property {OfflineSourceSeparationModelConfig} model
 */

/**
 * @typedef {Object} SourceSeparationRequest
 * @property {Float32Array[]} samples - One or two equal-length channels.
 *   Mono input is duplicated to stereo internally by sherpa-onnx; you don't
 *   need to duplicate it yourself. Values should be in [-1, 1].
 * @property {number} sampleRate - Positive integer input sample rate in Hz,
 *   no greater than 2147483647.
 * @property {boolean} [enableExternalBuffer=true] - Set false for Electron.
 */

/**
 * @typedef {Object} SourceSeparationOutput
 * @property {Float32Array[][]} stems - Each stem contains separate channels.
 * @property {number} sampleRate - Output sample rate in Hz.
 */


/**
 * @typedef {Object} OfflineMachineTranslationVoxNexusModelConfig
 * @property {string} encoder - Path to encoder.onnx.
 * @property {string} decoder - Path to decoder.onnx.
 * @property {string} tokenizer - Path to tokenizer.json.
 */

/**
 * @typedef {Object} OfflineMachineTranslationModelConfig
 * @property {OfflineMachineTranslationVoxNexusModelConfig} voxnexus
 * @property {number} [numThreads=1]
 * @property {boolean|number} [debug]
 * @property {string} [provider='cpu']
 */

/**
 * @typedef {Object} OfflineMachineTranslationConfig
 * @property {OfflineMachineTranslationModelConfig} model
 * @property {string} sourceLanguage - Language alias or model tag, e.g., 'en'.
 * @property {string} targetLanguage - Language alias or model tag, e.g., 'zh'.
 *   A stream can override both with the source_language and
 *   target_language options.
 * @property {number} [maxSourceTokens=64] - Maximum source tokens per chunk.
 * @property {number} [maxNewTokens=128] - Maximum generated tokens per chunk.
 * @property {boolean|number} [splitText=true] - Split long source text into
 *   chunks. false (or a negative number) rejects text longer than
 *   maxSourceTokens.
 */

/**
 * Result for one decoded source chunk.
 * @typedef {Object} OfflineTranslationChunkResult
 * @property {number} sourceBegin - Inclusive UTF-8 byte offset in the source.
 * @property {number} sourceEnd - Exclusive UTF-8 byte offset in the source.
 * @property {string} sourceText - Source text of this chunk.
 * @property {string} text - Translated text of this chunk.
 * @property {number[]} tokenIds - Generated decoder token IDs.
 * @property {number} inputTokens - Number of encoder input tokens.
 * @property {number} generatedTokens - Number of generated decoder tokens.
 * @property {string} finishReason - 'eos' or 'max_new_tokens'.
 */

/**
 * @typedef {Object} OfflineTranslationResult
 * @property {string} text - Combined translated text.
 * @property {string} sourceLanguage - Resolved source language tag.
 * @property {string} targetLanguage - Resolved target language tag.
 * @property {OfflineTranslationChunkResult[]} chunks
 * @property {number} inputTokens - Sum of encoder input tokens.
 * @property {number} generatedTokens - Sum of generated decoder tokens.
 * @property {boolean} complete - True when the whole source was translated.
 * @property {boolean} cancelled - True when the callback stopped it.
 * @property {string} error - Empty when there was no error.
 */

/**
 * Called after each decoded source chunk. Return false (or 0) to stop.
 * @callback OfflineTranslationCallback
 * @param {OfflineTranslationChunkResult} chunk
 * @param {number} progress - In [0, 1].
 * @returns {boolean|number|void}
 */

/**
 * Opaque handle of a native forced aligner.
 * @typedef {Object} ForcedAlignerHandle
 */

/**
 * Alignment options of a forced aligner. A value of 0 lets the C API use
 * its default for that option.
 * @typedef {Object} ForcedAlignerOptions
 * @property {number} [beam=10] - Decoding beam of the alignment search.
 * @property {number} [retryBeam=40] - Decoding beam of the retry pass.
 * @property {number} [transitionScale=1] - Transition-probability scale.
 * @property {number} [selfLoopScale=0.1] - Self-loop probability scale.
 * @property {number} [acousticScale=0.1] - Acoustic likelihood scale.
 */

/**
 * Configuration of a ForcedAligner.
 * @typedef {Object} ForcedAlignerConfig
 * @property {string} modelDir - Directory of the acoustic model; it must
 *   contain meta.json, final.alimdl and tree; lda.mat and phones.txt are
 *   optional.
 * @property {string} lexicon - Pronunciation dictionary used to build the
 *   lexicon FST.
 * @property {ForcedAlignerOptions} [options] - Default alignment options.
 * @property {boolean} [debug] - Print debug information.
 */

/**
 * One aligned interval: a phone in the "phones" tier or a word in the
 * "words" tier.
 * @typedef {Object} ForcedAlignmentInterval
 * @property {number} start - Start time in seconds.
 * @property {number} end - End time in seconds.
 * @property {string} text - The word/phone label; empty for a silence gap
 *   in the "words" tier.
 */

/**
 * One tier of the alignment (phones or words).
 * @typedef {Object} ForcedAlignmentTier
 * @property {string} name - "phones" or "words"; never empty.
 * @property {ForcedAlignmentInterval[]} intervals - In time order.
 */

/**
 * The result of ForcedAligner.compute(); tiers[0].name == "phones",
 * tiers[1].name == "words".
 * @typedef {Object} ForcedAlignmentResult
 * @property {number} duration - Duration of the aligned audio in seconds.
 * @property {string} textgrid - The whole alignment as a Praat TextGrid
 *   string; empty for an empty result.
 * @property {ForcedAlignmentTier[]} tiers - Empty for an empty result.
 */

// Export typedefs so they can be referenced by require('./types.js')
module.exports = {};
