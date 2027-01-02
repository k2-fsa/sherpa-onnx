export const listRawfileDir: (mgr: object, dir: string) => Array<string>;

export const readWave: (filename: string, enableExternalBuffer: boolean = true) => {samples: Float32Array, sampleRate: number};
export const readWaveFromBinary: (data: Uint8Array, enableExternalBuffer: boolean = true) => {samples: Float32Array, sampleRate: number};
export const readWaveMultiChannel: (filename: string, enableExternalBuffer: boolean = true) => {samples: Float32Array[], sampleRate: number};
export const writeWaveMultiChannel: (filename: string, obj: {samples: Float32Array[], sampleRate: number}) => boolean;
export const createCircularBuffer: (capacity: number) => object;
export const circularBufferPush: (handle: object, samples: Float32Array) => void;
export const circularBufferGet: (handle: object, index: number, n: number, enableExternalBuffer: boolean = true) => Float32Array;
export const circularBufferPop: (handle: object, n: number) => void;
export const circularBufferSize: (handle: object) => number;
export const circularBufferHead: (handle: object) => number;
export const circularBufferReset: (handle: object) => void;

export const createVoiceActivityDetector: (config: object, bufferSizeInSeconds?: number, mgr?: object) => object;
export const voiceActivityDetectorSampleRate: (handle: object) => number;
export const voiceActivityDetectorCreateStream: (handle: object) => object;
export const voiceActivityDetectorStreamOp: (handle: object, streamHandle: object, op: string, enableExternalBuffer?: boolean) => any;

export const createOfflineRecognizer: (config: object, mgr?: object) => object;
export const createOfflineStream: (handle: object) => object;
export const offlineRecognizerSetConfig: (handle: object, config: object) => void;
export const acceptWaveformOffline: (handle: object, audio: object) => void;
export const offlineStreamSetOption: (handle: object, key: string, value: string) => void;
export const offlineStreamGetOption: (handle: object, key: string) => string;
export const offlineStreamHasOption: (handle: object, key: string) => boolean;
export const decodeOfflineStream: (handle: object, streamHandle: object) => void;
export const getOfflineStreamResultAsJson: (streamHandle: object) => string;

export const createOnlineRecognizer: (config: object, mgr?: object) => object;
export const createOnlineStream: (handle: object) => object;
export const acceptWaveformOnline: (handle: object, audio: object) => void;
export const onlineStreamSetOption: (handle: object, key: string, value: string) => void;
export const onlineStreamGetOption: (handle: object, key: string) => string;
export const onlineStreamHasOption: (handle: object, key: string) => boolean;
export const inputFinished: (streamHandle: object) => void;
export const isOnlineStreamReady: (handle: object, streamHandle: object) => boolean;
export const decodeOnlineStream: (handle: object, streamHandle: object) => void;
export const isEndpoint: (handle: object, streamHandle: object) => boolean;
export const reset: (handle: object, streamHandle: object) => void;
export const getOnlineStreamResultAsJson: (handle: object, streamHandle: object) => string;

export const createOfflineTts: (config: object, mgr?: object) => object;
export const getOfflineTtsNumSpeakers: (handle: object) => number;
export const getOfflineTtsSampleRate: (handle: object) => number;
export const getOfflineTtsLang: (handle: object) => string;

export type SourceSeparationOutput = {
  stems: Float32Array[][];
  sampleRate: number;
};

export const createOfflineSourceSeparation: (config: object, mgr?: object) => object;
export const offlineSourceSeparationGetOutputSampleRate: (handle: object) => number;
export const offlineSourceSeparationGetNumberOfStems: (handle: object) => number;
export const offlineSourceSeparationProcess: (handle: object, input: object) => SourceSeparationOutput;

export type TtsOutput = {
  samples: Float32Array;
  sampleRate: number;
};

export const offlineTtsGenerate: (handle: object, input: object) => TtsOutput;
export const offlineTtsGenerateWithConfig: (handle: object, input: object) => TtsOutput;
export const offlineTtsGenerateAsync: (handle: object, input: object) => Promise<TtsOutput>;
export const offlineTtsGenerateAsyncWithConfig: (handle: object, input: object) => Promise<TtsOutput>;

export const createOfflinePunctuation: (config: object, mgr?: object) => object;
export const offlinePunctuationAddPunct: (handle: object, text: string) => string;
export const createForcedAligner: (config: object, mgr?: object) => object;
export const createForcedAlignerAsync: (config: object) => Promise<object>;
export const forcedAlignerCreateStream: (handle: object) => object;
export const forcedAlignerCompute: (handle: object, stream: object, text: string) => object;
export const forcedAlignerComputeAsync: (handle: object, stream: object, text: string) => Promise<object>;
export const createOnlinePunctuation: (config: object, mgr?: object) => object;
export const onlinePunctuationAddPunct: (handle: object, text: string) => string;

export type OfflineTranslationChunkResult = {
  sourceBegin: number;
  sourceEnd: number;
  sourceText: string;
  text: string;
  tokenIds: number[];
  inputTokens: number;
  generatedTokens: number;
  finishReason: string;
};

export type OfflineTranslationResult = {
  text: string;
  sourceLanguage: string;
  targetLanguage: string;
  chunks: OfflineTranslationChunkResult[];
  inputTokens: number;
  generatedTokens: number;
  complete: boolean;
  cancelled: boolean;
  error: string;
};

export const createOfflineMachineTranslation: (config: object) => object;
export const offlineMachineTranslationCreateStream: (handle: object) => object;
export const offlineTextStreamSetSourceText: (streamHandle: object, text: string) => void;
export const offlineTextStreamSetOption: (streamHandle: object, key: string, value: string) => void;
export const offlineTextStreamHasOption: (streamHandle: object, key: string) => boolean;
export const offlineTextStreamGetOption: (streamHandle: object, key: string) => string;
export const offlineMachineTranslationTranslateStream: (handle: object, streamHandle: object, callback?: (chunk: OfflineTranslationChunkResult, progress: number) => boolean | number | void) => void;
export const offlineMachineTranslationGetResult: (streamHandle: object) => OfflineTranslationResult;
export const offlineMachineTranslationGetResultAsJson: (streamHandle: object) => string;

export const createSpeakerEmbeddingExtractor: (config: object, mgr?: object) => object;
export const speakerEmbeddingExtractorDim: (handle: object) => number;
export const speakerEmbeddingExtractorCreateStream: (handle: object) => object;
export const speakerEmbeddingExtractorIsReady: (handle: object, stream: object) => boolean;
export const speakerEmbeddingExtractorComputeEmbedding: (handle: object, stream: object, enableExternalBuffer: boolean) => Float32Array;
export const createSpeakerEmbeddingManager: (dim: number) => object;
export const speakerEmbeddingManagerAdd: (handle: object, speaker: {name: string, v: Float32Array}) => boolean;
export const speakerEmbeddingManagerAddListFlattened: (handle: object, speaker: {name: string, vv: Float32Array, n: number}) => boolean;
export const speakerEmbeddingManagerRemove: (handle: object, name: string) => boolean;
export const speakerEmbeddingManagerSearch: (handle: object, obj: {v: Float32Array, threshold: number}) => string;
export const speakerEmbeddingManagerVerify: (handle: object, obj: {name: string, v: Float32Array, threshold: number}) => boolean;
export const speakerEmbeddingManagerContains: (handle: object, name: string) => boolean;
export const speakerEmbeddingManagerNumSpeakers: (handle: object) => number;
export const speakerEmbeddingManagerGetAllSpeakers: (handle: object) => Array<string>;

export const createOfflineSpeakerDiarization: (config: object, mgr?: object) => object;
export const getOfflineSpeakerDiarizationSampleRate: (handle: object) => number;
export const offlineSpeakerDiarizationProcess: (handle: object, input: object) => object;
export const offlineSpeakerDiarizationProcessAsync: (handle: object, input: object, callback: object) => object;
export const offlineSpeakerDiarizationSetConfig: (handle: object, config: object) => void;

export const createKeywordSpotter: (config: object, mgr?: object) => object;
export const createKeywordStream: (handle: object, keywords?: string) => object;
export const isKeywordStreamReady: (handle: object, stream: object) => boolean;
export const decodeKeywordStream: (handle: object, stream: object) => void;
export const resetKeywordStream: (handle: object, stream: object) => void;
export const getKeywordResultAsJson: (handle: object, stream: object) => string;
