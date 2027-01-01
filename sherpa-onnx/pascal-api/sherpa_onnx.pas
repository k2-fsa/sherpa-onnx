{ Copyright (c)  2024  Xiaomi Corporation

Please see
https://github.com/k2-fsa/sherpa-onnx/tree/master/pascal-api-examples
for how to use APIs in this file.
}

unit sherpa_onnx;

{$IFDEF FPC}
  {$mode objfpc}
  {$modeSwitch advancedRecords} { to support records with methods }
{$ENDIF}

{$LongStrings ON}

interface
uses
  ctypes;

type
  TSherpaOnnxSamplesArray = array of Single;
  TSherpaOnnxInt32Array = array of Integer;
  TSherpaOnnxInt32ArrayArray = array of TSherpaOnnxInt32Array;
  TSherpaOnnxStringArray = array of AnsiString;
  TSherpaOnnxStringArrayArray = array of TSherpaOnnxStringArray;

  TSherpaOnnxLinearResampler = class
  private
    Handle: Pointer;
    InputSampleRate: Integer;
    OutputSampleRate: Integer;
  public
    constructor Create(SampleRateIn: Integer; SampleRateOut: Integer);
    destructor Destroy; override;

    function Resample(Samples: pcfloat;
      N: Integer; Flush: Boolean): TSherpaOnnxSamplesArray; overload;

    function Resample(const Samples: array of Single;
      Flush: Boolean): TSherpaOnnxSamplesArray; overload;

    procedure Reset;

    property GetInputSampleRate: Integer Read InputSampleRate;
    property GetOutputSampleRate: Integer Read OutputSampleRate;
  end;

  TSherpaOnnxGeneratedAudioCallbackWithArg = function(
      Samples: pcfloat; N: cint32;
      Arg: Pointer): cint32; cdecl;

  TSherpaOnnxGeneratedAudioProgressCallbackWithArg = function(
      Samples: pcfloat; N: cint32; P: cfloat;
      Arg: Pointer): cint32; cdecl;

  TSherpaOnnxOfflineTtsVitsModelConfig = record
    Model: AnsiString;
    Lexicon: AnsiString;
    Tokens: AnsiString;
    DataDir: AnsiString; { Deprecated. Ignored since v2.0.0. }
    NoiseScale: Single;
    NoiseScaleW: Single;
    LengthScale: Single;
    DictDir: AnsiString; { Unused legacy field kept for ABI compatibility. }

    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineTtsVitsModelConfig);
  end;

  TSherpaOnnxGenerationConfig = record
    SilenceScale: Single;
    Speed: Single;
    Sid: Integer;
    ReferenceAudio: array of Single;
    ReferenceAudioLen: Integer;
    ReferenceSampleRate: Integer;
    ReferenceText: AnsiString;
    NumSteps: Integer;
    Extra: AnsiString;
    { Pre-phonemized input as Unicode codepoints. Each inner array is one
      sentence. When set, it is used in place of the Text argument; leave
      empty to use Text with a lexicon.
      Mutually exclusive with Tokens. }
    PhonemeCodepoints: TSherpaOnnxInt32ArrayArray;
    { Pre-tokenized input, e.g. Chinese pinyin like "zhong1". Each inner
      array is one sentence. When set, it is used in place of the Text
      argument; leave empty to use Text with a lexicon.
      Mutually exclusive with PhonemeCodepoints. }
    Tokens: TSherpaOnnxStringArrayArray;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxGenerationConfig);
  end;

  TSherpaOnnxOfflineTtsMatchaModelConfig = record
    AcousticModel: AnsiString;
    Vocoder: AnsiString;
    Lexicon: AnsiString;
    Tokens: AnsiString;
    DataDir: AnsiString; { Deprecated. Ignored since v2.0.0. }
    NoiseScale: Single;
    LengthScale: Single;
    DictDir: AnsiString; { Unused legacy field kept for ABI compatibility. }

    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineTtsMatchaModelConfig);
  end;

  TSherpaOnnxOfflineTtsKokoroModelConfig = record
    Model: AnsiString;
    Voices: AnsiString;
    Tokens: AnsiString;
    DataDir: AnsiString; { Deprecated. Ignored since v2.0.0. }
    LengthScale: Single;
    DictDir: AnsiString; { Unused legacy field kept for ABI compatibility. }
    Lexicon: AnsiString;
    Lang: AnsiString;

    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineTtsKokoroModelConfig);
  end;

  TSherpaOnnxOfflineTtsKittenModelConfig = record
    Model: AnsiString;
    Voices: AnsiString;
    Tokens: AnsiString;
    DataDir: AnsiString; { Deprecated. Ignored since v2.0.0. }
    LengthScale: Single;
    Lexicon: AnsiString;

    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineTtsKittenModelConfig);
  end;

  TSherpaOnnxOfflineTtsZipVoiceModelConfig = record
    Tokens: AnsiString;
    Encoder: AnsiString;
    Decoder: AnsiString;
    Vocoder: AnsiString;
    DataDir: AnsiString; { Deprecated. Ignored since v2.0.0. }
    Lexicon: AnsiString;
    FeatScale: Single;
    Tshift: Single;
    TargetRms: Single;
    GuidanceScale: Single;

    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineTtsZipVoiceModelConfig);
  end;

  TSherpaOnnxOfflineTtsPocketModelConfig = record
    LmFlow: AnsiString;
    LmMain: AnsiString;
    Encoder: AnsiString;
    Decoder: AnsiString;
    TextConditioner: AnsiString;
    VocabJson: AnsiString;
    TokenScoresJson: AnsiString;
    VoiceEmbeddingCacheCapacity: Integer;

    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineTtsPocketModelConfig);
  end;

  TSherpaOnnxOfflineTtsSupertonicModelConfig = record
    DurationPredictor: AnsiString;
    TextEncoder: AnsiString;
    VectorEstimator: AnsiString;
    Vocoder: AnsiString;
    TtsJson: AnsiString;
    UnicodeIndexer: AnsiString;
    VoiceStyle: AnsiString;

    function ToString: AnsiString;
  end;

  TSherpaOnnxOfflineTtsModelConfig = record
    Vits: TSherpaOnnxOfflineTtsVitsModelConfig;
    NumThreads: Integer;
    Debug: Boolean;
    Provider: AnsiString;
    Matcha: TSherpaOnnxOfflineTtsMatchaModelConfig;
    Kokoro: TSherpaOnnxOfflineTtsKokoroModelConfig;
    Kitten: TSherpaOnnxOfflineTtsKittenModelConfig;
    ZipVoice: TSherpaOnnxOfflineTtsZipVoiceModelConfig;
    Pocket: TSherpaOnnxOfflineTtsPocketModelConfig;
    Supertonic: TSherpaOnnxOfflineTtsSupertonicModelConfig;

    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineTtsModelConfig);
  end;

  TSherpaOnnxOfflineTtsConfig = record
    Model: TSherpaOnnxOfflineTtsModelConfig;
    RuleFsts: AnsiString;
    MaxNumSentences: Integer;
    RuleFars: AnsiString;
    SilenceScale: Single;

    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineTtsConfig);
  end;

  TSherpaOnnxGeneratedAudio = record
    Samples: array of Single;
    SampleRate: Integer;
  end;

  TSherpaOnnxOfflineTts = class
  private
   Handle: Pointer;
   SampleRate: Integer;
   NumSpeakers: Integer;
   Lang: AnsiString;
   _Config: TSherpaOnnxOfflineTtsConfig;
  public
    constructor Create(Config: TSherpaOnnxOfflineTtsConfig);
    destructor Destroy; override;

    function Generate(Text: AnsiString; SpeakerId: Integer;
      Speed: Single): TSherpaOnnxGeneratedAudio; overload;

    function Generate(Text: AnsiString; SpeakerId: Integer;
      Speed: Single;
      Callback: TSherpaOnnxGeneratedAudioCallbackWithArg;
      Arg: Pointer
      ): TSherpaOnnxGeneratedAudio; overload;

    function Generate(Text: AnsiString;
      GenerationConfig: TSherpaOnnxGenerationConfig;
      Callback: TSherpaOnnxGeneratedAudioProgressCallbackWithArg;
      Arg: Pointer
      ): TSherpaOnnxGeneratedAudio; overload;

    property GetHandle: Pointer Read Handle;
    property GetSampleRate: Integer Read SampleRate;
    property GetNumSpeakers: Integer Read NumSpeakers;
    { Language/voice of the model, e.g., 'en-us'. Empty if not available. }
    property GetLang: AnsiString Read Lang;
  end;

  TSherpaOnnxWave = record
    Samples: array of Single; { normalized to the range [-1, 1] }
    SampleRate: Integer;
  end;

  TSherpaOnnxOnlineTransducerModelConfig = record
    Encoder: AnsiString;
    Decoder: AnsiString;
    Joiner: AnsiString;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOnlineParaformerModelConfig = record
    Encoder: AnsiString;
    Decoder: AnsiString;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOnlineZipformer2CtcModelConfig = record
    Model: AnsiString;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOnlineNemoCtcModelConfig = record
    Model: AnsiString;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOnlineToneCtcModelConfig = record
    Model: AnsiString;
    function ToString: AnsiString;
  end;

  TSherpaOnnxKaldiModelConfig = record
    ModelDir: AnsiString;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOnlineModelConfig = record
    Transducer: TSherpaOnnxOnlineTransducerModelConfig;
    Paraformer: TSherpaOnnxOnlineParaformerModelConfig;
    Zipformer2Ctc: TSherpaOnnxOnlineZipformer2CtcModelConfig;
    Tokens: AnsiString;
    NumThreads: Integer;
    Provider: AnsiString;
    Debug: Boolean;
    ModelType: AnsiString;
    ModelingUnit: AnsiString;
    BpeVocab: AnsiString;
    TokensBuf: AnsiString;
    TokensBufSize: Integer;
    NemoCtc: TSherpaOnnxOnlineNemoCtcModelConfig;
    ToneCtc: TSherpaOnnxOnlineToneCtcModelConfig;
    Kaldi: TSherpaOnnxKaldiModelConfig;
    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOnlineModelConfig);
  end;

  TSherpaOnnxFeatureConfig = record
    SampleRate: Integer;
    FeatureDim: Integer;
    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxFeatureConfig);
  end;

  TSherpaOnnxOnlineCtcFstDecoderConfig = record
    Graph: AnsiString;
    MaxActive: Integer;
    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOnlineCtcFstDecoderConfig);
  end;

  TSherpaOnnxHomophoneReplacerConfig = record
    DictDir: AnsiString; { Unused legacy field kept for ABI compatibility. }
    Lexicon: AnsiString;
    RuleFsts: AnsiString;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOnlineRecognizerConfig = record
    FeatConfig: TSherpaOnnxFeatureConfig;
    ModelConfig: TSherpaOnnxOnlineModelConfig;
    DecodingMethod: AnsiString;
    MaxActivePaths: Integer;
    EnableEndpoint: Boolean;
    Rule1MinTrailingSilence: Single;
    Rule2MinTrailingSilence: Single;
    Rule3MinUtteranceLength: Single;
    HotwordsFile: AnsiString;
    HotwordsScore: Single;
    CtcFstDecoderConfig: TSherpaOnnxOnlineCtcFstDecoderConfig;
    RuleFsts: AnsiString;
    RuleFars: AnsiString;
    BlankPenalty: Single;
    HotwordsBuf: AnsiString;
    HotwordsBufSize: Integer;
    Hr: TSherpaOnnxHomophoneReplacerConfig;
    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOnlineRecognizerConfig);
  end;

  TSherpaOnnxOnlineRecognizerResult = record
    Text: AnsiString;
    Tokens: array of AnsiString;
    Timestamps: array of Single;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOnlineStream = class
  private
   Handle: Pointer;
  public
    constructor Create(P: Pointer);
    destructor Destroy; override;
    procedure AcceptWaveform(const Samples: array of Single; SampleRate: Integer);
    procedure InputFinished;
    property GetHandle: Pointer Read Handle;
  end;

  TSherpaOnnxOnlineRecognizer = class
  private
   Handle: Pointer;
   _Config: TSherpaOnnxOnlineRecognizerConfig;
  public
    constructor Create(Config: TSherpaOnnxOnlineRecognizerConfig);
    destructor Destroy; override;

    function CreateStream: TSherpaOnnxOnlineStream; overload;
    function CreateStream(Hotwords: AnsiString): TSherpaOnnxOnlineStream; overload;
    function IsReady(Stream: TSherpaOnnxOnlineStream): Boolean;
    procedure Decode(Stream: TSherpaOnnxOnlineStream);
    procedure Reset(Stream: TSherpaOnnxOnlineStream);
    function IsEndpoint(Stream: TSherpaOnnxOnlineStream): Boolean;
    function GetResult(Stream: TSherpaOnnxOnlineStream): TSherpaOnnxOnlineRecognizerResult;
    property Config: TSherpaOnnxOnlineRecognizerConfig Read _Config;
    property GetHandle: Pointer Read Handle;
  end;

  TSherpaOnnxOfflineTransducerModelConfig = record
    Encoder: AnsiString;
    Decoder: AnsiString;
    Joiner: AnsiString;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOfflineParaformerModelConfig = record
    Model: AnsiString;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOfflineNemoEncDecCtcModelConfig = record
    Model: AnsiString;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOfflineDolphinModelConfig = record
    Model: AnsiString;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOfflineZipformerCtcModelConfig = record
    Model: AnsiString;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOfflineWenetCtcModelConfig = record
    Model: AnsiString;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOfflineOmnilingualAsrCtcModelConfig = record
    Model: AnsiString;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOfflineMedAsrCtcModelConfig = record
    Model: AnsiString;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOfflineFireRedAsrCtcModelConfig = record
    Model: AnsiString;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOfflineW2vBertCtcModelConfig = record
    Model: AnsiString;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOfflineQwen3ASRModelConfig = record
    ConvFrontend: AnsiString;
    Encoder: AnsiString;
    Decoder: AnsiString;
    Tokenizer: AnsiString;
    MaxTotalLen: Integer;
    MaxNewTokens: Integer;
    Temperature: Single;
    TopP: Single;
    Seed: Integer;
    Hotwords: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineQwen3ASRModelConfig);
    function ToString: AnsiString;
  end;

  TSherpaOnnxOfflineFunAsrNanoModelConfig = record
    EncoderAdaptor: AnsiString;
    LLM: AnsiString;
    Embedding: AnsiString;
    Tokenizer: AnsiString;
    SystemPrompt: AnsiString;
    UserPrompt: AnsiString;
    MaxNewTokens: Integer;
    Temperature: Single;
    TopP: Single;
    Seed: Integer;
    Language: AnsiString;
    UseItn: Boolean;
    Hotwords: AnsiString;
    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineFunAsrNanoModelConfig);
  end;

  TSherpaOnnxOfflineWhisperModelConfig = record
    Encoder: AnsiString;
    Decoder: AnsiString;
    Language: AnsiString;
    Task: AnsiString;
    TailPaddings: Integer;
    EnableTokenTimestamps: Boolean;
    EnableSegmentTimestamps: Boolean;
    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineWhisperModelConfig);
  end;

  TSherpaOnnxOfflineCanaryModelConfig = record
    Encoder: AnsiString;
    Decoder: AnsiString;
    SrcLang: AnsiString;
    TgtLang: AnsiString;
    UsePnc: Boolean;
    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineCanaryModelConfig);
  end;

  TSherpaOnnxOfflineCohereTranscribeModelConfig = record
    Encoder: AnsiString;
    Decoder: AnsiString;
    Language: AnsiString;
    UsePunct: Boolean;
    UseItn: Boolean;
    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineCohereTranscribeModelConfig);
  end;

  TSherpaOnnxOfflineMoonshineModelConfig = record
    Preprocessor: AnsiString;
    Encoder: AnsiString;
    UncachedDecoder: AnsiString;
    CachedDecoder: AnsiString;
    MergedDecoder: AnsiString;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOfflineFireRedAsrModelConfig = record
    Encoder: AnsiString;
    Decoder: AnsiString;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOfflineTdnnModelConfig = record
    Model: AnsiString;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOfflineLMConfig = record
    Model: AnsiString;
    Scale: Single;
    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineLMConfig);
  end;

  TSherpaOnnxOfflineSenseVoiceModelConfig = record
    Model: AnsiString;
    Language: AnsiString;
    UseItn: Boolean;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineSenseVoiceModelConfig);
    function ToString: AnsiString;
  end;

  TSherpaOnnxOfflineModelConfig = record
    Transducer: TSherpaOnnxOfflineTransducerModelConfig;
    Paraformer: TSherpaOnnxOfflineParaformerModelConfig;
    NeMoCtc: TSherpaOnnxOfflineNemoEncDecCtcModelConfig;
    Whisper: TSherpaOnnxOfflineWhisperModelConfig;
    Tdnn: TSherpaOnnxOfflineTdnnModelConfig;
    Tokens: AnsiString;
    NumThreads: Integer;
    Debug: Boolean;
    Provider: AnsiString;
    ModelType: AnsiString;
    ModelingUnit: AnsiString;
    BpeVocab: AnsiString;
    TeleSpeechCtc: AnsiString;
    SenseVoice: TSherpaOnnxOfflineSenseVoiceModelConfig;
    Moonshine: TSherpaOnnxOfflineMoonshineModelConfig;
    FireRedAsr: TSherpaOnnxOfflineFireRedAsrModelConfig;
    Dolphin: TSherpaOnnxOfflineDolphinModelConfig;
    ZipformerCtc: TSherpaOnnxOfflineZipformerCtcModelConfig;
    Canary: TSherpaOnnxOfflineCanaryModelConfig;
    WenetCtc: TSherpaOnnxOfflineWenetCtcModelConfig;
    Omnilingual: TSherpaOnnxOfflineOmnilingualAsrCtcModelConfig;
    MedAsr: TSherpaOnnxOfflineMedAsrCtcModelConfig;
    FunAsrNano: TSherpaOnnxOfflineFunAsrNanoModelConfig;
    FireRedAsrCtc: TSherpaOnnxOfflineFireRedAsrCtcModelConfig;
    Qwen3Asr: TSherpaOnnxOfflineQwen3ASRModelConfig;
    CohereTranscribe: TSherpaOnnxOfflineCohereTranscribeModelConfig;
    W2vBertCtc: TSherpaOnnxOfflineW2vBertCtcModelConfig;
    Kaldi: TSherpaOnnxKaldiModelConfig;
    TokensBuf: AnsiString;
    TokensBufSize: Integer;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineModelConfig);
    function ToString: AnsiString;
  end;

  TSherpaOnnxOfflineCtcFstDecoderConfig = record
    Graph: AnsiString;
    MaxActive: Integer;
    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineCtcFstDecoderConfig);
  end;

  TSherpaOnnxOfflineRecognizerConfig = record
    FeatConfig: TSherpaOnnxFeatureConfig;
    ModelConfig: TSherpaOnnxOfflineModelConfig;
    LMConfig: TSherpaOnnxOfflineLMConfig;
    DecodingMethod: AnsiString;
    MaxActivePaths: Integer;
    HotwordsFile: AnsiString;
    HotwordsScore: Single;
    RuleFsts: AnsiString;
    RuleFars: AnsiString;
    BlankPenalty: Single;
    Hr: TSherpaOnnxHomophoneReplacerConfig;
    CtcFstDecoderConfig: TSherpaOnnxOfflineCtcFstDecoderConfig;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineRecognizerConfig);
    function ToString: AnsiString;
  end;

  TSherpaOnnxOfflineRecognizerResult = record
    Text: AnsiString;
    Tokens: array of AnsiString;
    Timestamps: array of Single;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOfflineStream = class
  private
   Handle: Pointer;
  public
    constructor Create(P: Pointer);
    destructor Destroy; override;
    procedure AcceptWaveform(const Samples: array of Single; SampleRate: Integer);
    procedure SetOption(const Key: AnsiString; const Value: AnsiString);
    property GetHandle: Pointer Read Handle;
  end;

  TSherpaOnnxOfflineRecognizer = class
  private
   Handle: Pointer;
   _Config: TSherpaOnnxOfflineRecognizerConfig;
  public
    constructor Create(Config: TSherpaOnnxOfflineRecognizerConfig);
    destructor Destroy; override;
    function CreateStream: TSherpaOnnxOfflineStream;
    procedure Decode(Stream: TSherpaOnnxOfflineStream);
    procedure SetConfig(Config: TSherpaOnnxOfflineRecognizerConfig);
    function GetResult(Stream: TSherpaOnnxOfflineStream): TSherpaOnnxOfflineRecognizerResult;
    property Config: TSherpaOnnxOfflineRecognizerConfig Read _Config;
    property GetHandle: Pointer Read Handle;
  end;

  TSherpaOnnxAlignmentInterval = record
    StartTime: Single;
    EndTime: Single;
    Text: AnsiString;
  end;

  TSherpaOnnxAlignmentTier = record
    Name: AnsiString;
    Intervals: array of TSherpaOnnxAlignmentInterval;
  end;

  TSherpaOnnxForcedAlignmentResult = record
  private
    FTextGrid: AnsiString;
  public
    Duration: Single;
    Tiers: array of TSherpaOnnxAlignmentTier;
    function ToTextGrid: AnsiString;
    function TextGrid: AnsiString; { same as ToTextGrid }
  end;

  TSherpaOnnxForcedAlignmentOptions = record
    Beam: Single;
    RetryBeam: Single;
    TransitionScale: Single;
    SelfLoopScale: Single;
    AcousticScale: Single;
    { All zero: let the C API use its own defaults }
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxForcedAlignmentOptions);
  end;

  TSherpaOnnxForcedAlignerConfig = record
    ModelDir: AnsiString;
    Lexicon: AnsiString;
    Options: TSherpaOnnxForcedAlignmentOptions;
    Debug: Integer;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxForcedAlignerConfig);
  end;

  TSherpaOnnxForcedAligner = class
  private
    Handle: Pointer;
  public
    constructor Create(Config: TSherpaOnnxForcedAlignerConfig);
    destructor Destroy; override;
    function CreateStream: TSherpaOnnxOfflineStream;
    function Compute(Stream: TSherpaOnnxOfflineStream;
      const Text: AnsiString): TSherpaOnnxForcedAlignmentResult;
    property GetHandle: Pointer Read Handle;
  end;

  TSherpaOnnxSileroVadModelConfig = record
    Model: AnsiString;
    Threshold: Single;
    MinSilenceDuration: Single;
    MinSpeechDuration: Single;
    WindowSize: Integer;
    MaxSpeechDuration: Single;
    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxSileroVadModelConfig);
  end;

  TSherpaOnnxTenVadModelConfig = record
    Model: AnsiString;
    Threshold: Single;
    MinSilenceDuration: Single;
    MinSpeechDuration: Single;
    WindowSize: Integer;
    MaxSpeechDuration: Single;
    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxTenVadModelConfig);
  end;

  { FireRed VAD has no configurable window size. }
  TSherpaOnnxFireRedVadModelConfig = record
    Model: AnsiString;
    Threshold: Single;
    MinSilenceDuration: Single;
    MinSpeechDuration: Single;
    MaxSpeechDuration: Single;
    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxFireRedVadModelConfig);
  end;

  TSherpaOnnxVadModelConfig = record
    SileroVad: TSherpaOnnxSileroVadModelConfig;
    SampleRate: Integer;
    NumThreads: Integer;
    Provider: AnsiString;
    Debug: Boolean;
    TenVad: TSherpaOnnxTenVadModelConfig;
    FireRedVad: TSherpaOnnxFireRedVadModelConfig;
    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxVadModelConfig);
  end;


  TSherpaOnnxCircularBuffer = class
  private
    Handle: Pointer;
  public
    constructor Create(Capacity: Integer);
    destructor Destroy; override;
    procedure Push(Samples: array of Single); overload;
    procedure Push(Samples: pcfloat; N: Integer); overload;
    function Get(StartIndex: Int64; N: Integer): TSherpaOnnxSamplesArray;
    procedure Pop(N: Integer);
    procedure Reset;
    function Size: Integer;
    function Head: Int64;
    property GetHandle: Pointer Read Handle;
  end;

  TSherpaOnnxSpeechSegment = record
    Samples: array of Single;
    Start: Int64;
  end;

  TSherpaOnnxVoiceActivityDetector = class
  private
    Handle: Pointer;
    _Config: TSherpaOnnxVadModelConfig;
  public
    constructor Create(Config: TSherpaOnnxVadModelConfig; BufferSizeInSeconds: Single);
    destructor Destroy; override;
    procedure AcceptWaveform(const Samples: array of Single); overload;
    procedure AcceptWaveform(const Samples: array of Single; Offset: Integer; N: Integer); overload;
    function IsEmpty: Boolean;
    function IsDetected: Boolean;
    procedure Pop;
    procedure Clear;
    function Front: TSherpaOnnxSpeechSegment;
    procedure Reset;
    procedure Flush;
    property Config: TSherpaOnnxVadModelConfig Read _Config;
    property GetHandle: Pointer Read Handle;
  end;


  TSherpaOnnxOfflineSpeakerSegmentationPyannoteModelConfig = record
    Model: AnsiString;
    WindowShiftRatio: Single;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOfflineSpeakerSegmentationModelConfig = record
    Pyannote: TSherpaOnnxOfflineSpeakerSegmentationPyannoteModelConfig;
    NumThreads: Integer;
    Debug: Boolean;
    Provider: AnsiString;
    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineSpeakerSegmentationModelConfig);
  end;

  TSherpaOnnxFastClusteringConfig = record
    NumClusters: Integer;
    Threshold: Single;
    ComputeConfidence: Integer;
    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxFastClusteringConfig);
  end;

  TSherpaOnnxSpeakerEmbeddingExtractorConfig = record
    Model: AnsiString;
    NumThreads: Integer;
    Debug: Boolean;
    Provider: AnsiString;
    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxSpeakerEmbeddingExtractorConfig);
  end;

  TSherpaOnnxOfflineSpeakerDiarizationConfig = record
    Segmentation: TSherpaOnnxOfflineSpeakerSegmentationModelConfig;
    Embedding: TSherpaOnnxSpeakerEmbeddingExtractorConfig;
    Clustering: TSherpaOnnxFastClusteringConfig;
    MinDurationOn: Single;
    MinDurationOff: Single;
    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineSpeakerDiarizationConfig);
  end;

  TSherpaOnnxOfflineSpeakerDiarizationSegment = record
    Start: Single;
    Stop: Single;
    Speaker: Integer;
    Confidence: Single;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOfflineSpeakerDiarizationSegmentArray = array of TSherpaOnnxOfflineSpeakerDiarizationSegment;

  PSherpaOnnxOfflineSpeakerDiarizationProgressCallbackNoArg = ^TSherpaOnnxOfflineSpeakerDiarizationProgressCallbackNoArg;

  TSherpaOnnxOfflineSpeakerDiarizationProgressCallbackNoArg = function(
      NumProcessChunks: cint32;
      NumTotalChunks: cint32): cint32; cdecl;

  TSherpaOnnxOfflineSpeakerDiarization = class
  private
    Handle: Pointer;
    SampleRate: Integer;
    _Config: TSherpaOnnxOfflineSpeakerDiarizationConfig;
  public
    constructor Create(Config: TSherpaOnnxOfflineSpeakerDiarizationConfig);
    destructor Destroy; override;
    procedure SetConfig(Config: TSherpaOnnxOfflineSpeakerDiarizationConfig);
    function Process(const Samples: array of Single): TSherpaOnnxOfflineSpeakerDiarizationSegmentArray; overload;
    function Process(const Samples: array of Single; Callback: PSherpaOnnxOfflineSpeakerDiarizationProgressCallbackNoArg): TSherpaOnnxOfflineSpeakerDiarizationSegmentArray; overload;
    property GetHandle: Pointer Read Handle;
    property GetSampleRate: Integer Read SampleRate;
  end;

  TSherpaOnnxOfflineSpeechDenoiserGtcrnModelConfig = record
    Model: AnsiString;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig = record
    Model: AnsiString;
    AttenuationLimitDb: Single;
    function ToString: AnsiString;
  end;

  { VoxLock keeps the voice of one speaker (the caller) and removes the other
    voices. The model is from https://github.com/arbazsiddiqui/voxlock }
  TSherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig = record
    { Path to the VoxLock enroll model, e.g., enroll.onnx. It runs once on a
      voice sample of the speaker to keep. }
    EnrollModel: AnsiString;
    { Path to the VoxLock chunk model, e.g., chunk.onnx or chunk_int8.onnx. It
      runs on each chunk of the audio. }
    ChunkModel: AnsiString;
    { Optional. Path to a wave file with at least 3 seconds of the caller's
      voice. VoxLock keeps this voice and removes the others. From a longer
      file, it uses the loudest 3 seconds within the first 30 seconds. A file
      that is shorter or cannot be read is ignored, as if it were empty.

      If empty or ignored, the voice sample is taken from the input audio: the
      offline denoiser uses the loudest 3 seconds in the first 15 seconds of
      the input, and the online denoiser passes the audio through unchanged
      until 3 seconds of speech have been heard, then uses that speech. }
    VoiceSample: AnsiString;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOfflineSpeechDenoiserModelConfig = record
    Gtcrn: TSherpaOnnxOfflineSpeechDenoiserGtcrnModelConfig;
    DpdfNet: TSherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig;
    VoxLock: TSherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig;
    NumThreads: Integer;
    Debug: Boolean;
    Provider: AnsiString;
    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineSpeechDenoiserModelConfig);
  end;

  TSherpaOnnxOfflineSpeechDenoiserConfig = record
    Model: TSherpaOnnxOfflineSpeechDenoiserModelConfig;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOnlineSpeechDenoiserConfig = record
    Model: TSherpaOnnxOfflineSpeechDenoiserModelConfig;
    function ToString: AnsiString;
  end;

  TSherpaOnnxDenoisedAudio = record
    Samples: array of Single;
    SampleRate: Integer;
  end;

  TSherpaOnnxOfflineSpeechDenoiser = class
  private
   Handle: Pointer;
   SampleRate: Integer;
   _Config: TSherpaOnnxOfflineSpeechDenoiserConfig;
  public
    constructor Create(Config: TSherpaOnnxOfflineSpeechDenoiserConfig);
    destructor Destroy; override;

    function Run(const Samples: array of Single; InputSampleRate: Integer): TSherpaOnnxDenoisedAudio;

    property GetHandle: Pointer Read Handle;
    property GetSampleRate: Integer Read SampleRate;
  end;

  TSherpaOnnxOnlineSpeechDenoiser = class
  private
   Handle: Pointer;
   SampleRate: Integer;
   FrameShiftInSamples: Integer;
   _Config: TSherpaOnnxOnlineSpeechDenoiserConfig;
  public
    constructor Create(Config: TSherpaOnnxOnlineSpeechDenoiserConfig);
    destructor Destroy; override;

    function Run(const Samples: array of Single; InputSampleRate: Integer): TSherpaOnnxDenoisedAudio;
    function Flush: TSherpaOnnxDenoisedAudio;
    procedure Reset;

    property GetHandle: Pointer Read Handle;
    property GetSampleRate: Integer Read SampleRate;
    property GetFrameShiftInSamples: Integer Read FrameShiftInSamples;
  end;

  { VoxNexus model files used by offline machine translation. The three files
    come from the same model package, and the package has to stay together,
    because the encoder and decoder read shared_weights.data from the directory
    that holds them. }
  TSherpaOnnxOfflineMachineTranslationVoxNexusModelConfig = record
    Encoder: AnsiString;
    Decoder: AnsiString;
    Tokenizer: AnsiString;
    function ToString: AnsiString;
  end;

  TSherpaOnnxOfflineMachineTranslationModelConfig = record
    VoxNexus: TSherpaOnnxOfflineMachineTranslationVoxNexusModelConfig;
    NumThreads: Integer;
    Provider: AnsiString;
    Debug: Boolean;
    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineMachineTranslationModelConfig);
  end;

  TSherpaOnnxOfflineMachineTranslationConfig = record
    Model: TSherpaOnnxOfflineMachineTranslationModelConfig;
    SourceLanguage: AnsiString;
    TargetLanguage: AnsiString;
    MaxSourceTokens: Integer;
    MaxNewTokens: Integer;
    { Zero uses the default, which is to split. A negative value rejects
      source text longer than MaxSourceTokens. }
    SplitText: Integer;
    function ToString: AnsiString;
    class operator Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineMachineTranslationConfig);
  end;

  { One decoded source chunk of a translation request. SourceBegin and
    SourceEnd are UTF-8 byte offsets into the original source text. }
  TSherpaOnnxOfflineTranslationChunkResult = record
    SourceBegin: Int64;
    SourceEnd: Int64;
    SourceText: AnsiString;
    Text: AnsiString;
    TokenIds: array of Int64;
    InputTokens: Int64;
    GeneratedTokens: Int64;
    { Either 'eos' or 'max_new_tokens'. }
    FinishReason: AnsiString;
  end;

  TSherpaOnnxOfflineTranslationResult = record
    Text: AnsiString;
    SourceLanguage: AnsiString;
    TargetLanguage: AnsiString;
    Chunks: array of TSherpaOnnxOfflineTranslationChunkResult;
    InputTokens: Int64;
    GeneratedTokens: Int64;
    Complete: Boolean;
    Cancelled: Boolean;
    Error: AnsiString;
  end;

  { Called after each decoded source chunk. Return True to continue with the
    next chunk and False to stop before it. The chunk is a copy, so it stays
    valid after the call returns. Arg is the value given to Translate. }
  TSherpaOnnxOfflineMachineTranslationCallback = function(
    const Chunk: TSherpaOnnxOfflineTranslationChunkResult;
    Progress: Single; Arg: Pointer): Boolean; cdecl;

  TSherpaOnnxOfflineTextStream = class
  private
   Handle: Pointer;
  public
    constructor Create(P: Pointer);
    destructor Destroy; override;
    procedure SetSourceText(const Text: AnsiString);
    procedure SetOption(const Key: AnsiString; const Value: AnsiString);
    function HasOption(const Key: AnsiString): Boolean;
    function GetOption(const Key: AnsiString): AnsiString;
    property GetHandle: Pointer Read Handle;
  end;

  TSherpaOnnxOfflineMachineTranslation = class
  private
   Handle: Pointer;
   _Config: TSherpaOnnxOfflineMachineTranslationConfig;
  public
    constructor Create(Config: TSherpaOnnxOfflineMachineTranslationConfig);
    destructor Destroy; override;
    function CreateStream: TSherpaOnnxOfflineTextStream;
    procedure Translate(Stream: TSherpaOnnxOfflineTextStream); overload;
    procedure Translate(Stream: TSherpaOnnxOfflineTextStream;
      Callback: TSherpaOnnxOfflineMachineTranslationCallback;
      Arg: Pointer); overload;
    function GetResult(Stream: TSherpaOnnxOfflineTextStream): TSherpaOnnxOfflineTranslationResult;
    function GetResultAsJson(Stream: TSherpaOnnxOfflineTextStream): AnsiString;
    property Config: TSherpaOnnxOfflineMachineTranslationConfig Read _Config;
    property GetHandle: Pointer Read Handle;
  end;

  { It supports reading a single channel wave with 16-bit encoded samples.
    Samples are normalized to the range [-1, 1].
  }
  function SherpaOnnxReadWave(Filename: AnsiString): TSherpaOnnxWave;

  function SherpaOnnxWriteWave(Filename: AnsiString;
    const Samples: array of Single; SampleRate: Integer): Boolean;

  function SherpaOnnxGetVersionStr(): AnsiString;
  function SherpaOnnxGetGitSha1(): AnsiString;
  function SherpaOnnxGetGitDate(): AnsiString;
  function SherpaOnnxGetOnnxruntimeVersionStr(): AnsiString;

implementation

uses
  Math,
  fpjson,
    { See
      - https://wiki.freepascal.org/fcl-json
      - https://www.freepascal.org/daily/doc/fcl/fpjson/getjson.html
    }
  jsonparser,
  SysUtils;

const
  {
  See
   - https://www.freepascal.org/docs-html/prog/progap7.html
   - https://downloads.freepascal.org/fpc/docs-pdf/
   - https://downloads.freepascal.org/fpc/docs-pdf/CinFreePascal.pdf
  }

  {$if defined(WINDOWS)}
   { For windows, we always use dynamic link. See
     https://forum.lazarus.freepascal.org/index.php/topic,15712.msg84781.html#msg84781
     We need to rebuild the static lib for windows using Mingw or cygwin
   }
     SherpaOnnxLibName = 'sherpa-onnx-c-api.dll';
  {$elseif not defined(SHERPA_ONNX_USE_SHARED_LIBS)}
     {static link for linux and macos}
     {$linklib sherpa-onnx-c-api}
     {$linklib sherpa-onnx-core}
     {$linklib kaldi-hmm-gmm-core}
     {$linklib kaldi-native-io-core}
     {$linklib kaldi-decoder-core}
     {$linklib sherpa-onnx-kaldifst-core}
     {$linklib sherpa-onnx-fstfar}
     {$linklib sherpa-onnx-fstlookahead}
     {$linklib sherpa-onnx-fstngram}
     {$linklib sherpa-onnx-fst}
     {$linklib kissfft-float}
     {$linklib kaldi-native-fbank-core}
     {$linklib onnxruntime}
     {$linklib ssentencepiece_core}
     {$linklib utf8proc}

     {$ifdef LINUX}
       {$linklib m}
       {$LINKLIB stdc++}
       {$LINKLIB gcc_s}
     {$endif}

     {$ifdef DARWIN}
       {$linklib c++}
     {$endif}
     SherpaOnnxLibName = '';
  {$else}
     {dynamic link for linux and macos}
     SherpaOnnxLibName = 'sherpa-onnx-c-api';
     {$linklib sherpa-onnx-c-api}
  {$endif}

type
  SherpaOnnxWave = record
    Samples: pcfloat;
    SampleRate: cint32;
    NumSamples: cint32;
  end;

  PSherpaOnnxWave = ^SherpaOnnxWave;

  SherpaOnnxOnlineTransducerModelConfig = record
    Encoder: PAnsiChar;
    Decoder: PAnsiChar;
    Joiner: PAnsiChar;
  end;
  SherpaOnnxOnlineParaformerModelConfig = record
    Encoder: PAnsiChar;
    Decoder: PAnsiChar;
  end;
  SherpaOnnxOnlineZipformer2CtcModelConfig = record
    Model: PAnsiChar;
  end;

  SherpaOnnxOnlineNemoCtcModelConfig = record
    Model: PAnsiChar;
  end;

  SherpaOnnxOnlineToneCtcModelConfig = record
    Model: PAnsiChar;
  end;

  SherpaOnnxKaldiModelConfig = record
    ModelDir: PAnsiChar;
  end;

  SherpaOnnxOnlineModelConfig= record
    Transducer: SherpaOnnxOnlineTransducerModelConfig;
    Paraformer: SherpaOnnxOnlineParaformerModelConfig;
    Zipformer2Ctc: SherpaOnnxOnlineZipformer2CtcModelConfig;
    Tokens: PAnsiChar;
    NumThreads: cint32;
    Provider: PAnsiChar;
    Debug: cint32;
    ModelType: PAnsiChar;
    ModelingUnit: PAnsiChar;
    BpeVocab: PAnsiChar;
    TokensBuf: PAnsiChar;
    TokensBufSize: cint32;
    NemoCtc: SherpaOnnxOnlineNemoCtcModelConfig;
    ToneCtc: SherpaOnnxOnlineToneCtcModelConfig;
    Kaldi: SherpaOnnxKaldiModelConfig;
  end;
  SherpaOnnxFeatureConfig = record
    SampleRate: cint32;
    FeatureDim: cint32;
  end;
  SherpaOnnxOnlineCtcFstDecoderConfig = record
    Graph: PAnsiChar;
    MaxActive: cint32;
  end;

  SherpaOnnxHomophoneReplacerConfig = record
    DictDir: PAnsiChar;
    Lexicon: PAnsiChar;
    RuleFsts: PAnsiChar;
  end;

  SherpaOnnxOnlineRecognizerConfig = record
    FeatConfig: SherpaOnnxFeatureConfig;
    ModelConfig: SherpaOnnxOnlineModelConfig;
    DecodingMethod: PAnsiChar;
    MaxActivePaths: cint32;
    EnableEndpoint: cint32;
    Rule1MinTrailingSilence: cfloat;
    Rule2MinTrailingSilence: cfloat;
    Rule3MinUtteranceLength: cfloat;
    HotwordsFile: PAnsiChar;
    HotwordsScore: cfloat;
    CtcFstDecoderConfig: SherpaOnnxOnlineCtcFstDecoderConfig;
    RuleFsts: PAnsiChar;
    RuleFars: PAnsiChar;
    BlankPenalty: cfloat;
    HotwordsBuf: PAnsiChar;
    HotwordsBufSize: cint32;
    Hr: SherpaOnnxHomophoneReplacerConfig;
  end;

  PSherpaOnnxOnlineRecognizerConfig = ^SherpaOnnxOnlineRecognizerConfig;

  SherpaOnnxOfflineTransducerModelConfig = record
    Encoder: PAnsiChar;
    Decoder: PAnsiChar;
    Joiner: PAnsiChar;
  end;
  SherpaOnnxOfflineParaformerModelConfig = record
    Model: PAnsiChar;
  end;
  SherpaOnnxOfflineNemoEncDecCtcModelConfig = record
    Model: PAnsiChar;
  end;
  SherpaOnnxOfflineDolphinModelConfig = record
    Model: PAnsiChar;
  end;
  SherpaOnnxOfflineZipformerCtcModelConfig = record
    Model: PAnsiChar;
  end;
  SherpaOnnxOfflineWenetCtcModelConfig = record
    Model: PAnsiChar;
  end;
  SherpaOnnxOfflineOmnilingualAsrCtcModelConfig = record
    Model: PAnsiChar;
  end;
  SherpaOnnxOfflineMedAsrCtcModelConfig = record
    Model: PAnsiChar;
  end;
  SherpaOnnxOfflineFunAsrNanoModelConfig = record
    EncoderAdaptor: PAnsiChar;
    LLM: PAnsiChar;
    Embedding: PAnsiChar;
    Tokenizer: PAnsiChar;
    SystemPrompt: PAnsiChar;
    UserPrompt: PAnsiChar;
    MaxNewTokens: cint32;
    Temperature: cfloat;
    TopP: cfloat;
    Seed: cint32;
    Language: PAnsiChar;
    UseItn: cint32;
    Hotwords: PAnsiChar;
  end;
  SherpaOnnxOfflineFireRedAsrCtcModelConfig = record
    Model: PAnsiChar;
  end;
  SherpaOnnxOfflineW2vBertCtcModelConfig = record
    Model: PAnsiChar;
  end;
  SherpaOnnxOfflineQwen3ASRModelConfig = record
    ConvFrontend: PAnsiChar;
    Encoder: PAnsiChar;
    Decoder: PAnsiChar;
    Tokenizer: PAnsiChar;
    MaxTotalLen: cint32;
    MaxNewTokens: cint32;
    Temperature: cfloat;
    TopP: cfloat;
    Seed: cint32;
    Hotwords: PAnsiChar;
  end;
  SherpaOnnxOfflineWhisperModelConfig = record
    Encoder: PAnsiChar;
    Decoder: PAnsiChar;
    Language: PAnsiChar;
    Task: PAnsiChar;
    TailPaddings: cint32;
    EnableTokenTimestamps: cint32;
    EnableSegmentTimestamps: cint32;
  end;
  SherpaOnnxOfflineCanaryModelConfig = record
    Encoder: PAnsiChar;
    Decoder: PAnsiChar;
    SrcLang: PAnsiChar;
    TgtLang: PAnsiChar;
    UsePnc: cint32;
  end;
  SherpaOnnxOfflineCohereTranscribeModelConfig = record
    Encoder: PAnsiChar;
    Decoder: PAnsiChar;
    Language: PAnsiChar;
    UsePunct: cint32;
    UseItn: cint32;
  end;
  SherpaOnnxOfflineFireRedAsrModelConfig = record
    Encoder: PAnsiChar;
    Decoder: PAnsiChar;
  end;
  SherpaOnnxOfflineMoonshineModelConfig = record
    Preprocessor: PAnsiChar;
    Encoder: PAnsiChar;
    UncachedDecoder: PAnsiChar;
    CachedDecoder: PAnsiChar;
    MergedDecoder: PAnsiChar;
  end;
  SherpaOnnxOfflineTdnnModelConfig = record
    Model: PAnsiChar;
  end;
  SherpaOnnxOfflineLMConfig = record
    Model: PAnsiChar;
    Scale: cfloat;
  end;
  SherpaOnnxOfflineSenseVoiceModelConfig = record
    Model: PAnsiChar;
    Language: PAnsiChar;
    UseItn: cint32;
  end;
  SherpaOnnxOfflineModelConfig = record
    Transducer: SherpaOnnxOfflineTransducerModelConfig;
    Paraformer: SherpaOnnxOfflineParaformerModelConfig;
    NeMoCtc: SherpaOnnxOfflineNemoEncDecCtcModelConfig;
    Whisper: SherpaOnnxOfflineWhisperModelConfig;
    Tdnn: SherpaOnnxOfflineTdnnModelConfig;
    Tokens: PAnsiChar;
    NumThreads: cint32;
    Debug: cint32;
    Provider: PAnsiChar;
    ModelType: PAnsiChar;
    ModelingUnit: PAnsiChar;
    BpeVocab: PAnsiChar;
    TeleSpeechCtc: PAnsiChar;
    SenseVoice:  SherpaOnnxOfflineSenseVoiceModelConfig;
    Moonshine: SherpaOnnxOfflineMoonshineModelConfig;
    FireRedAsr: SherpaOnnxOfflineFireRedAsrModelConfig;
    Dolphin: SherpaOnnxOfflineDolphinModelConfig;
    ZipformerCtc: SherpaOnnxOfflineZipformerCtcModelConfig;
    Canary: SherpaOnnxOfflineCanaryModelConfig;
    WenetCtc: SherpaOnnxOfflineWenetCtcModelConfig;
    Omnilingual: SherpaOnnxOfflineOmnilingualAsrCtcModelConfig;
    MedAsr: SherpaOnnxOfflineMedAsrCtcModelConfig;
    FunAsrNano: SherpaOnnxOfflineFunAsrNanoModelConfig;
    FireRedAsrCtc: SherpaOnnxOfflineFireRedAsrCtcModelConfig;
    Qwen3Asr: SherpaOnnxOfflineQwen3ASRModelConfig;
    CohereTranscribe: SherpaOnnxOfflineCohereTranscribeModelConfig;
    W2vBertCtc: SherpaOnnxOfflineW2vBertCtcModelConfig;
    Kaldi: SherpaOnnxKaldiModelConfig;
    TokensBuf: PAnsiChar;
    TokensBufSize: cint32;
  end;

  SherpaOnnxOfflineCtcFstDecoderConfig = record
    Graph: PAnsiChar;
    MaxActive: cint32;
  end;

  SherpaOnnxOfflineRecognizerConfig = record
    FeatConfig: SherpaOnnxFeatureConfig;
    ModelConfig: SherpaOnnxOfflineModelConfig;
    LMConfig: SherpaOnnxOfflineLMConfig;
    DecodingMethod: PAnsiChar;
    MaxActivePaths: cint32;
    HotwordsFile: PAnsiChar;
    HotwordsScore: cfloat;
    RuleFsts: PAnsiChar;
    RuleFars: PAnsiChar;
    BlankPenalty: cfloat;
    Hr: SherpaOnnxHomophoneReplacerConfig;
    CtcFstDecoderConfig: SherpaOnnxOfflineCtcFstDecoderConfig;
  end;

  PSherpaOnnxOfflineRecognizerConfig = ^SherpaOnnxOfflineRecognizerConfig;

  SherpaOnnxSileroVadModelConfig = record
    Model: PAnsiChar;
    Threshold: cfloat;
    MinSilenceDuration: cfloat;
    MinSpeechDuration: cfloat;
    WindowSize: cint32;
    MaxSpeechDuration: cfloat;
  end;

  SherpaOnnxTenVadModelConfig = record
    Model: PAnsiChar;
    Threshold: cfloat;
    MinSilenceDuration: cfloat;
    MinSpeechDuration: cfloat;
    WindowSize: cint32;
    MaxSpeechDuration: cfloat;
  end;

  SherpaOnnxFireRedVadModelConfig = record
    Model: PAnsiChar;
    Threshold: cfloat;
    MinSilenceDuration: cfloat;
    MinSpeechDuration: cfloat;
    MaxSpeechDuration: cfloat;
  end;

  SherpaOnnxVadModelConfig = record
    SileroVad: SherpaOnnxSileroVadModelConfig;
    SampleRate: cint32;
    NumThreads: cint32;
    Provider: PAnsiChar;
    Debug: cint32;
    TenVad: SherpaOnnxTenVadModelConfig;
    FireRedVad: SherpaOnnxFireRedVadModelConfig;
  end;
  PSherpaOnnxVadModelConfig = ^SherpaOnnxVadModelConfig;

  SherpaOnnxSpeechSegment = record
    Start: cint64;
    Samples: pcfloat;
    N: cint32;
  end;

  PSherpaOnnxSpeechSegment = ^SherpaOnnxSpeechSegment;

  SherpaOnnxOfflineTtsVitsModelConfig = record
    Model: PAnsiChar;
    Lexicon: PAnsiChar;
    Tokens: PAnsiChar;
    DataDir: PAnsiChar;
    NoiseScale: cfloat;
    NoiseScaleW: cfloat;
    LengthScale: cfloat;
    DictDir: PAnsiChar;
  end;

  PSherpaOnnxGenerationConfig = ^SherpaOnnxGenerationConfig;

  SherpaOnnxGenerationConfig = record
    SilenceScale: cfloat;
    Speed: cfloat;
    Sid: cint32;
    ReferenceAudio: pcfloat;
    ReferenceAudioLen: cint32;
    ReferenceSampleRate: cint32;
    ReferenceText: PAnsiChar;
    NumSteps: cint32;
    Extra: PAnsiChar;
    PhonemeCodepoints: pcint32;
    PhonemeCodepointsLens: pcint32;
    PhonemeCodepointsNumSentences: cint32;
    Tokens: PPAnsiChar;
    TokensLens: pcint32;
    TokensNumSentences: cint32;
  end;

  SherpaOnnxOfflineTtsMatchaModelConfig = record
    AcousticModel: PAnsiChar;
    Vocoder: PAnsiChar;
    Lexicon: PAnsiChar;
    Tokens: PAnsiChar;
    DataDir: PAnsiChar;
    NoiseScale: cfloat;
    LengthScale: cfloat;
    DictDir: PAnsiChar;
  end;

  SherpaOnnxOfflineTtsKokoroModelConfig = record
    Model: PAnsiChar;
    Voices: PAnsiChar;
    Tokens: PAnsiChar;
    DataDir: PAnsiChar;
    LengthScale: cfloat;
    DictDir: PAnsiChar;
    Lexicon: PAnsiChar;
    Lang: PAnsiChar;
  end;

  SherpaOnnxOfflineTtsKittenModelConfig = record
    Model: PAnsiChar;
    Voices: PAnsiChar;
    Tokens: PAnsiChar;
    DataDir: PAnsiChar;
    LengthScale: cfloat;
    Lexicon: PAnsiChar;
  end;

  SherpaOnnxOfflineTtsZipVoiceModelConfig = record
    Tokens: PAnsiChar;
    Encoder: PAnsiChar;
    Decoder: PAnsiChar;
    Vocoder: PAnsiChar;
    DataDir: PAnsiChar;
    Lexicon: PAnsiChar;
    FeatScale: cfloat;
    Tshift: cfloat;
    TargetRms: cfloat;
    GuidanceScale: cfloat;
  end;

  SherpaOnnxOfflineTtsPocketModelConfig = record
    LmFlow: PAnsiChar;
    LmMain: PAnsiChar;
    Encoder: PAnsiChar;
    Decoder: PAnsiChar;
    TextConditioner: PAnsiChar;
    VocabJson: PAnsiChar;
    TokenScoresJson: PAnsiChar;
    VoiceEmbeddingCacheCapacity: cint32;
  end;

  SherpaOnnxOfflineTtsSupertonicModelConfig = record
    DurationPredictor: PAnsiChar;
    TextEncoder: PAnsiChar;
    VectorEstimator: PAnsiChar;
    Vocoder: PAnsiChar;
    TtsJson: PAnsiChar;
    UnicodeIndexer: PAnsiChar;
    VoiceStyle: PAnsiChar;
  end;

  SherpaOnnxOfflineTtsModelConfig = record
    Vits: SherpaOnnxOfflineTtsVitsModelConfig;
    NumThreads: cint32;
    Debug: cint32;
    Provider: PAnsiChar;
    Matcha: SherpaOnnxOfflineTtsMatchaModelConfig;
    Kokoro: SherpaOnnxOfflineTtsKokoroModelConfig;
    Kitten: SherpaOnnxOfflineTtsKittenModelConfig;
    ZipVoice: SherpaOnnxOfflineTtsZipVoiceModelConfig;
    Pocket: SherpaOnnxOfflineTtsPocketModelConfig;
    Supertonic: SherpaOnnxOfflineTtsSupertonicModelConfig;
  end;

  SherpaOnnxOfflineTtsConfig = record
    Model: SherpaOnnxOfflineTtsModelConfig;
    RuleFsts: PAnsiChar;
    MaxNumSentences: cint32;
    RuleFars: PAnsiChar;
    SilenceScale: cfloat;
  end;

  PSherpaOnnxOfflineTtsConfig = ^SherpaOnnxOfflineTtsConfig;

  SherpaOnnxGeneratedAudio = record
    Samples: pcfloat;
    N: cint32;
    SampleRate: cint32;
  end;

  PSherpaOnnxGeneratedAudio = ^SherpaOnnxGeneratedAudio;

  SherpaOnnxResampleOut = record
    Samples: pcfloat;
    N: cint32;
  end;

  PSherpaOnnxResampleOut = ^SherpaOnnxResampleOut;

  SherpaOnnxOfflineSpeakerSegmentationPyannoteModelConfig = record
    Model: PAnsiChar;
    WindowShiftRatio: cfloat;
  end;

  SherpaOnnxOfflineSpeakerSegmentationModelConfig = record
    Pyannote: SherpaOnnxOfflineSpeakerSegmentationPyannoteModelConfig;
    NumThreads: cint32;
    Debug: cint32;
    Provider: PAnsiChar;
  end;

  SherpaOnnxFastClusteringConfig = record
    NumClusters: cint32;
    Threshold: cfloat;
    ComputeConfidence: cint32;
  end;

  SherpaOnnxSpeakerEmbeddingExtractorConfig = record
    Model: PAnsiChar;
    NumThreads: cint32;
    Debug: cint32;
    Provider: PAnsiChar;
  end;

  SherpaOnnxOfflineSpeakerDiarizationConfig = record
    Segmentation: SherpaOnnxOfflineSpeakerSegmentationModelConfig;
    Embedding: SherpaOnnxSpeakerEmbeddingExtractorConfig;
    Clustering: SherpaOnnxFastClusteringConfig;
    MinDurationOn: cfloat;
    MinDurationOff: cfloat;
  end;

  SherpaOnnxOfflineSpeakerDiarizationSegment = record
    Start: cfloat;
    Stop: cfloat;
    Speaker: cint32;
    Confidence: cfloat;
  end;

  PSherpaOnnxOfflineSpeakerDiarizationSegment = ^SherpaOnnxOfflineSpeakerDiarizationSegment;

  PSherpaOnnxOfflineSpeakerDiarizationConfig = ^SherpaOnnxOfflineSpeakerDiarizationConfig;

  SherpaOnnxOfflineSpeechDenoiserGtcrnModelConfig = record
    Model: PAnsiChar;
  end;

  SherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig = record
    Model: PAnsiChar;
    AttenuationLimitDb: cfloat;
  end;

  SherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig = record
    EnrollModel: PAnsiChar;
    ChunkModel: PAnsiChar;
    VoiceSample: PAnsiChar;
  end;

  SherpaOnnxOfflineSpeechDenoiserModelConfig = record
    Gtcrn: SherpaOnnxOfflineSpeechDenoiserGtcrnModelConfig;
    NumThreads: cint32;
    Debug: cint32;
    Provider: PAnsiChar;
    DpdfNet: SherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig;
    VoxLock: SherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig;
  end;

  SherpaOnnxOfflineSpeechDenoiserConfig = record
    Model: SherpaOnnxOfflineSpeechDenoiserModelConfig;
  end;

  PSherpaOnnxOfflineSpeechDenoiserConfig = ^SherpaOnnxOfflineSpeechDenoiserConfig;

  SherpaOnnxOnlineSpeechDenoiserConfig = record
    Model: SherpaOnnxOfflineSpeechDenoiserModelConfig;
  end;

  PSherpaOnnxOnlineSpeechDenoiserConfig = ^SherpaOnnxOnlineSpeechDenoiserConfig;

  SherpaOnnxDenoisedAudio = record
    Samples: pcfloat;
    N: cint32;
    SampleRate: cint32;
  end;

  PSherpaOnnxDenoisedAudio = ^SherpaOnnxDenoisedAudio;

  SherpaOnnxForcedAlignmentOptions = record
    Beam: cfloat;
    RetryBeam: cfloat;
    TransitionScale: cfloat;
    SelfLoopScale: cfloat;
    AcousticScale: cfloat;
  end;

  SherpaOnnxForcedAlignerConfig = record
    ModelDir: PAnsiChar;
    Lexicon: PAnsiChar;
    Options: SherpaOnnxForcedAlignmentOptions;
    Debug: cint32;
  end;

  PSherpaOnnxForcedAlignerConfig = ^SherpaOnnxForcedAlignerConfig;

  SherpaOnnxForcedAlignmentInterval = record
    StartTime: cfloat;
    EndTime: cfloat;
    Text: PAnsiChar;
  end;

  PSherpaOnnxForcedAlignmentInterval = ^SherpaOnnxForcedAlignmentInterval;

  SherpaOnnxForcedAlignmentTier = record
    Name: PAnsiChar;
    NumIntervals: cint32;
    Intervals: PSherpaOnnxForcedAlignmentInterval;
  end;

  PSherpaOnnxForcedAlignmentTier = ^SherpaOnnxForcedAlignmentTier;

  SherpaOnnxForcedAlignmentResult = record
    Duration: cfloat;
    TextGrid: PAnsiChar;
    NumTiers: cint32;
    Tiers: PSherpaOnnxForcedAlignmentTier;
  end;

  PSherpaOnnxForcedAlignmentResult = ^SherpaOnnxForcedAlignmentResult;

  { The fields below mirror c-api.h one for one, in the same order. }
  SherpaOnnxOfflineMachineTranslationVoxNexusModelConfig = record
    Encoder: PAnsiChar;
    Decoder: PAnsiChar;
    Tokenizer: PAnsiChar;
  end;

  SherpaOnnxOfflineMachineTranslationModelConfig = record
    VoxNexus: SherpaOnnxOfflineMachineTranslationVoxNexusModelConfig;
    NumThreads: cint32;
    Provider: PAnsiChar;
    Debug: cint32;
  end;

  SherpaOnnxOfflineMachineTranslationConfig = record
    Model: SherpaOnnxOfflineMachineTranslationModelConfig;
    SourceLanguage: PAnsiChar;
    TargetLanguage: PAnsiChar;
    MaxSourceTokens: cint32;
    MaxNewTokens: cint32;
    SplitText: cint32;
  end;

  PSherpaOnnxOfflineMachineTranslationConfig = ^SherpaOnnxOfflineMachineTranslationConfig;

  SherpaOnnxOfflineTranslationChunkResult = record
    SourceBegin: cint64;
    SourceEnd: cint64;
    SourceText: PAnsiChar;
    Text: PAnsiChar;
    TokenIds: ^cint64;
    NumTokenIds: cint32;
    InputTokens: cint64;
    GeneratedTokens: cint64;
    FinishReason: PAnsiChar;
  end;

  PSherpaOnnxOfflineTranslationChunkResult = ^SherpaOnnxOfflineTranslationChunkResult;

  SherpaOnnxOfflineTranslationResult = record
    Text: PAnsiChar;
    SourceLanguage: PAnsiChar;
    TargetLanguage: PAnsiChar;
    Chunks: PSherpaOnnxOfflineTranslationChunkResult;
    NumChunks: cint32;
    InputTokens: cint64;
    GeneratedTokens: cint64;
    Complete: cint32;
    Cancelled: cint32;
    Error: PAnsiChar;
  end;

  PSherpaOnnxOfflineTranslationResult = ^SherpaOnnxOfflineTranslationResult;

  SherpaOnnxOfflineMachineTranslationCallback = function(
    Chunk: PSherpaOnnxOfflineTranslationChunkResult; Progress: cfloat;
    UserData: Pointer): cint32; cdecl;

function SherpaOnnxCreateLinearResampler(SampleRateInHz: cint32;
  SampleRateOutHz: cint32;
  FilterCutoffHz: cfloat;
  NumZeros: cint32): Pointer; cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxGetVersionStrWrapper(): PAnsiChar; cdecl;
  external SherpaOnnxLibName name 'SherpaOnnxGetVersionStr';

function SherpaOnnxGetGitSha1Wrapper(): PAnsiChar; cdecl;
  external SherpaOnnxLibName name 'SherpaOnnxGetGitSha1';

function SherpaOnnxGetGitDateWrapper(): PAnsiChar; cdecl;
  external SherpaOnnxLibName name 'SherpaOnnxGetGitDate';

function SherpaOnnxGetVersionStr(): AnsiString;
begin
  Result := SherpaOnnxGetVersionStrWrapper();
end;

function SherpaOnnxGetGitSha1(): AnsiString;
begin
  Result := SherpaOnnxGetGitSha1Wrapper();
end;

function SherpaOnnxGetGitDate(): AnsiString;
begin
  Result := SherpaOnnxGetGitDateWrapper();
end;

function SherpaOnnxGetOnnxruntimeVersionStrWrapper(): PAnsiChar; cdecl;
  external SherpaOnnxLibName name 'SherpaOnnxGetOnnxruntimeVersionStr';

function SherpaOnnxGetOnnxruntimeVersionStr(): AnsiString;
begin
  Result := SherpaOnnxGetOnnxruntimeVersionStrWrapper();
end;

procedure SherpaOnnxDestroyLinearResampler(P: Pointer); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxLinearResamplerResample(P: Pointer;
  Samples: pcfloat;
  N: Integer;
  Flush: Integer): PSherpaOnnxResampleOut; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxLinearResamplerResampleFree(P: PSherpaOnnxResampleOut); cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxLinearResamplerReset(P: Pointer); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxCreateOfflineSpeechDenoiser(Config: PSherpaOnnxOfflineSpeechDenoiserConfig): Pointer; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxDestroyOfflineSpeechDenoiser(P: Pointer); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxOfflineSpeechDenoiserGetSampleRate(P: Pointer): cint32; cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxOfflineSpeechDenoiserRun(P: Pointer;
  Samples: pcfloat; N: cint32;SampleRate: cint32):PSherpaOnnxDenoisedAudio; cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxCreateOnlineSpeechDenoiser(Config: PSherpaOnnxOnlineSpeechDenoiserConfig): Pointer; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxDestroyOnlineSpeechDenoiser(P: Pointer); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxOnlineSpeechDenoiserGetSampleRate(P: Pointer): cint32; cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxOnlineSpeechDenoiserGetFrameShiftInSamples(P: Pointer): cint32; cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxOnlineSpeechDenoiserRun(P: Pointer;
  Samples: pcfloat; N: cint32; SampleRate: cint32): PSherpaOnnxDenoisedAudio; cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxOnlineSpeechDenoiserFlush(P: Pointer): PSherpaOnnxDenoisedAudio; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxOnlineSpeechDenoiserReset(P: Pointer); cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxDestroyDenoisedAudio(Audio: Pointer); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxCreateOfflineSpeakerDiarization(Config: PSherpaOnnxOfflineSpeakerDiarizationConfig): Pointer; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxDestroyOfflineSpeakerDiarization(P: Pointer); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxOfflineSpeakerDiarizationGetSampleRate(P: Pointer): cint32; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxOfflineSpeakerDiarizationSetConfig(P: Pointer; Config: PSherpaOnnxOfflineSpeakerDiarizationConfig); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxOfflineSpeakerDiarizationResultGetNumSegments(P: Pointer): cint32; cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxOfflineSpeakerDiarizationResultSortByStartTime(P: Pointer): PSherpaOnnxOfflineSpeakerDiarizationSegment; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxOfflineSpeakerDiarizationDestroySegment(P: Pointer); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxOfflineSpeakerDiarizationProcess(P: Pointer; Samples: pcfloat; N: cint32): Pointer; cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxOfflineSpeakerDiarizationProcessWithCallbackNoArg(P: Pointer;
  Samples: pcfloat; N: cint32;  Callback: PSherpaOnnxOfflineSpeakerDiarizationProgressCallbackNoArg): Pointer; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxOfflineSpeakerDiarizationDestroyResult(P: Pointer); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxCreateOfflineTts(Config: PSherpaOnnxOfflineTtsConfig): Pointer; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxDestroyOfflineTts(Tts: Pointer); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxOfflineTtsSampleRate(Tts: Pointer): cint32; cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxOfflineTtsNumSpeakers(Tts: Pointer): cint32; cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxOfflineTtsLang(Tts: Pointer): PAnsiChar; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxDestroyOfflineTtsLang(S: PAnsiChar); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxOfflineTtsGenerate(Tts: Pointer;
  Text: PAnsiChar; Sid: cint32; Speed: cfloat): PSherpaOnnxGeneratedAudio; cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxOfflineTtsGenerateWithCallbackWithArg(Tts: Pointer;
  Text: PAnsiChar; Sid: cint32; Speed: cfloat;
  Callback: TSherpaOnnxGeneratedAudioCallbackWithArg;
  Arg: Pointer): PSherpaOnnxGeneratedAudio; cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxOfflineTtsGenerateWithConfig(Tts: Pointer;
  Text: PAnsiChar; config: PSherpaOnnxGenerationConfig;
  Callback: TSherpaOnnxGeneratedAudioProgressCallbackWithArg;
  Arg: Pointer): PSherpaOnnxGeneratedAudio; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxDestroyOfflineTtsGeneratedAudio(Audio: Pointer); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxCreateVoiceActivityDetector(Config: PSherpaOnnxVadModelConfig;
  BufferSizeInSeconds: cfloat): Pointer; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxDestroyVoiceActivityDetector(Vad: Pointer); cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxVoiceActivityDetectorAcceptWaveform(Vad: Pointer;
  Samples: pcfloat; N: cint32); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxVoiceActivityDetectorEmpty(Vad: Pointer): cint32; cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxVoiceActivityDetectorDetected(Vad: Pointer): cint32; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxVoiceActivityDetectorPop(Vad: Pointer); cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxVoiceActivityDetectorClear(Vad: Pointer); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxVoiceActivityDetectorFront(Vad: Pointer): PSherpaOnnxSpeechSegment; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxDestroySpeechSegment(P: PSherpaOnnxSpeechSegment); cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxVoiceActivityDetectorReset(P: PSherpaOnnxSpeechSegment); cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxVoiceActivityDetectorFlush(P: PSherpaOnnxSpeechSegment); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxCreateCircularBuffer(Capacity: cint32): Pointer; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxDestroyCircularBuffer(Buffer: Pointer) ; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxCircularBufferPush(Buffer: Pointer; Samples: pcfloat; N: cint32); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxCircularBufferGet(Buffer: Pointer; StartIndex: cint64; N: cint32): pcfloat ; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxCircularBufferFree(P: pcfloat); cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxCircularBufferPop(Buffer: Pointer; N: cint32); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxCircularBufferSize(Buffer: Pointer): cint32; cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxCircularBufferHead(Buffer: Pointer): cint64; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxCircularBufferReset(Buffer: Pointer); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxCreateOnlineRecognizer(Config: PSherpaOnnxOnlineRecognizerConfig): Pointer; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxDestroyOnlineRecognizer(Recognizer: Pointer); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxCreateOnlineStream(Recognizer: Pointer): Pointer; cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxCreateOnlineStreamWithHotwords(Recognizer: Pointer; Hotwords: PAnsiChar): Pointer; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxDestroyOnlineStream(Recognizer: Pointer); cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxOnlineStreamAcceptWaveform(Stream: Pointer;
  SampleRate: cint32; Samples: pcfloat; N: cint32 ); cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxOnlineStreamInputFinished(Stream: Pointer); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxIsOnlineStreamReady(Recognizer: Pointer; Stream: Pointer): cint32; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxDecodeOnlineStream(Recognizer: Pointer; Stream: Pointer); cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxOnlineStreamReset(Recognizer: Pointer; Stream: Pointer); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxOnlineStreamIsEndpoint(Recognizer: Pointer; Stream: Pointer): cint32; cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxGetOnlineStreamResultAsJson(Recognizer: Pointer; Stream: Pointer): PAnsiChar; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxDestroyOnlineStreamResultJson(PJson: PAnsiChar); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxCreateOfflineRecognizer(Config: PSherpaOnnxOfflineRecognizerConfig): Pointer; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxDestroyOfflineRecognizer(Recognizer: Pointer); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxCreateOfflineStream(Recognizer: Pointer): Pointer; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxDestroyOfflineStream(Stream: Pointer); cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxAcceptWaveformOffline(Stream: Pointer;
  SampleRate: cint32; Samples: pcfloat; N: cint32); cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxOfflineStreamSetOption(Stream: Pointer; Key: PAnsiChar;
  Value: PAnsiChar); cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxDecodeOfflineStream(Recognizer: Pointer; Stream: Pointer); cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxOfflineRecognizerSetConfig(Recognizer: Pointer; Config: PSherpaOnnxOfflineRecognizerConfig); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxGetOfflineStreamResultAsJson(Stream: Pointer): PAnsiChar; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxDestroyOfflineStreamResultJson(Json: PAnsiChar); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxCreateForcedAligner(Config: PSherpaOnnxForcedAlignerConfig): Pointer; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxDestroyForcedAligner(Aligner: Pointer); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxForcedAlignerCreateStream(Aligner: Pointer): Pointer; cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxForcedAlignerCompute(Aligner: Pointer; Stream: Pointer;
  Text: PAnsiChar): PSherpaOnnxForcedAlignmentResult; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxDestroyForcedAlignmentResult(AlignmentResult: Pointer); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxCreateOfflineMachineTranslation(Config: PSherpaOnnxOfflineMachineTranslationConfig): Pointer; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxDestroyOfflineMachineTranslation(Translator: Pointer); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxOfflineMachineTranslationCreateStream(Translator: Pointer): Pointer; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxOfflineMachineTranslationDestroyStream(Stream: Pointer); cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxOfflineTextStreamSetSourceText(Stream: Pointer;
  Text: PAnsiChar); cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxOfflineTextStreamSetOption(Stream: Pointer; Key: PAnsiChar;
  Value: PAnsiChar); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxOfflineTextStreamHasOption(Stream: Pointer;
  Key: PAnsiChar): cint32; cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxOfflineTextStreamGetOption(Stream: Pointer;
  Key: PAnsiChar): PAnsiChar; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxOfflineMachineTranslationTranslateStream(Translator: Pointer;
  Stream: Pointer; Callback: SherpaOnnxOfflineMachineTranslationCallback;
  UserData: Pointer); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxOfflineMachineTranslationGetResultAsJson(Stream: Pointer): PAnsiChar; cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxOfflineMachineTranslationGetResult(Stream: Pointer): PSherpaOnnxOfflineTranslationResult; cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxOfflineMachineTranslationDestroyResult(Result: PSherpaOnnxOfflineTranslationResult); cdecl;
  external SherpaOnnxLibName;

procedure SherpaOnnxOfflineMachineTranslationFreeText(Text: PAnsiChar); cdecl;
  external SherpaOnnxLibName;

function SherpaOnnxReadWaveWrapper(Filename: PAnsiChar): PSherpaOnnxWave; cdecl;
  external SherpaOnnxLibName name 'SherpaOnnxReadWave';

function SherpaOnnxWriteWaveWrapper(Samples: pcfloat; N: cint32;
  SampleRate: cint32; Filename: PAnsiChar): cint32; cdecl;
  external SherpaOnnxLibName name 'SherpaOnnxWriteWave';

procedure SherpaOnnxFreeWaveWrapper(P: PSherpaOnnxWave); cdecl;
  external SherpaOnnxLibName name 'SherpaOnnxFreeWave';

function SherpaOnnxWriteWave(Filename: AnsiString;
    const Samples: array of Single; SampleRate: Integer): Boolean;
begin
  Result := SherpaOnnxWriteWaveWrapper(pcfloat(Samples), Length(Samples),
    SampleRate, PAnsiChar(Filename)) = 1;
end;

function SherpaOnnxReadWave(Filename: AnsiString): TSherpaOnnxWave;
var
  PWave: PSherpaOnnxWave;
begin
  Result.Samples := nil;
  Result.SampleRate := 0;

  PWave := SherpaOnnxReadWaveWrapper(PAnsiChar(Filename));

  if PWave = nil then
    Exit;

  Result.SampleRate := PWave^.SampleRate;
  SetLength(Result.Samples, PWave^.NumSamples);

  if PWave^.NumSamples > 0 then
    Move(PWave^.Samples[0], Result.Samples[0], PWave^.NumSamples * SizeOf(Single));

  SherpaOnnxFreeWaveWrapper(PWave);
end;

function TSherpaOnnxOnlineTransducerModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOnlineTransducerModelConfig(Encoder := %s, Decoder := %s, Joiner := %s)',
  [Self.Encoder, Self.Decoder, Self.Joiner]);
end;

function TSherpaOnnxOnlineParaformerModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOnlineParaformerModelConfig(Encoder := %s, Decoder := %s)',
  [Self.Encoder, Self.Decoder]);
end;

function TSherpaOnnxOnlineZipformer2CtcModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOnlineZipformer2CtcModelConfig(Model := %s)',
  [Self.Model]);
end;

function TSherpaOnnxOnlineNemoCtcModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOnlineNemoCtcModelConfig(Model := %s)',
  [Self.Model]);
end;

function TSherpaOnnxOnlineToneCtcModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOnlineToneCtcModelConfig(Model := %s)',
  [Self.Model]);
end;

function TSherpaOnnxKaldiModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxKaldiModelConfig(ModelDir := %s)',
  [Self.ModelDir]);
end;

function TSherpaOnnxOnlineModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOnlineModelConfig(Transducer := %s, ' +
    'Paraformer := %s,' +
    'Zipformer2Ctc := %s, ' +
    'Tokens := %s, ' +
    'NumThreads := %d, ' +
    'Provider := %s, ' +
    'Debug := %s, ' +
    'ModelType := %s, ' +
    'ModelingUnit := %s, ' +
    'BpeVocab := %s, ' +
    'NemoCtc := %s, ' +
    'ToneCtc := %s, ' +
    'Kaldi := %s)',
  [Self.Transducer.ToString, Self.Paraformer.ToString,
   Self.Zipformer2Ctc.ToString, Self.Tokens,
   Self.NumThreads, Self.Provider, Self.Debug.ToString,
   Self.ModelType, Self.ModelingUnit, Self.BpeVocab,
   Self.NemoCtc.ToString, Self.ToneCtc.ToString, Self.Kaldi.ToString
  ]);
end;

function TSherpaOnnxFeatureConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxFeatureConfig(SampleRate := %d, FeatureDim := %d)',
    [Self.SampleRate, Self.FeatureDim]);
end;

function TSherpaOnnxOnlineCtcFstDecoderConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOnlineCtcFstDecoderConfig(Graph := %s, MaxActive := %d)',
  [Self.Graph, Self.MaxActive]);
end;

function TSherpaOnnxOfflineCtcFstDecoderConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineCtcFstDecoderConfig(Graph := %s, MaxActive := %d)',
  [Self.Graph, Self.MaxActive]);
end;

function TSherpaOnnxHomophoneReplacerConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxHomophoneReplacerConfig(Lexicon := %s, RuleFsts := %s)',
  [Self.Lexicon, Self.RuleFsts]);
end;

function TSherpaOnnxOnlineRecognizerConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOnlineRecognizerConfig(FeatConfig := %s, ' +
    'ModelConfig := %s, ' +
    'DecodingMethod := %s, ' +
    'MaxActivePaths := %d, ' +
    'EnableEndpoint := %s, ' +
    'Rule1MinTrailingSilence := %.1f, ' +
    'Rule2MinTrailingSilence := %.1f, ' +
    'Rule3MinUtteranceLength := %.1f, ' +
    'HotwordsFile := %s, ' +
    'HotwordsScore := %.1f, ' +
    'CtcFstDecoderConfig := %s, ' +
    'RuleFsts := %s, ' +
    'RuleFars := %s, ' +
    'BlankPenalty := %.1f, ' +
    'Hr := %s' +
    ')'
    ,
    [Self.FeatConfig.ToString, Self.ModelConfig.ToString,
     Self.DecodingMethod, Self.MaxActivePaths, Self.EnableEndpoint.ToString,
     Self.Rule1MinTrailingSilence, Self.Rule2MinTrailingSilence,
     Self.Rule3MinUtteranceLength, Self.HotwordsFile, Self.HotwordsScore,
     Self.CtcFstDecoderConfig.ToString, Self.RuleFsts, Self.RuleFars,
     Self.BlankPenalty, Self.Hr.ToString
    ]);
end;

function TSherpaOnnxOnlineRecognizerResult.ToString: AnsiString;
var
  TokensStr: AnsiString;
  S: AnsiString;
  TimestampStr: AnsiString;
  T: Single;
  Sep: AnsiString;
begin
  TokensStr := '[';
  Sep := '';
  for S in Self.Tokens do
  begin
    TokensStr := TokensStr + Sep + S;
    Sep := ', ';
  end;
  TokensStr := TokensStr + ']';

  TimestampStr := '[';
  Sep := '';
  for T in Self.Timestamps do
  begin
    TimestampStr := TimestampStr + Sep + Format('%.2f', [T]);
    Sep := ', ';
  end;
  TimestampStr := TimestampStr + ']';

  Result := Format('TSherpaOnnxOnlineRecognizerResult(Text := %s, ' +
    'Tokens := %s, ' +
    'Timestamps := %s' +
    ')',
    [Self.Text, TokensStr, TimestampStr]);
end;

constructor TSherpaOnnxOnlineRecognizer.Create(Config: TSherpaOnnxOnlineRecognizerConfig);
var
  C: SherpaOnnxOnlineRecognizerConfig;
begin
  C := Default(SherpaOnnxOnlineRecognizerConfig);
  C.FeatConfig.SampleRate := Config.FeatConfig.SampleRate;
  C.FeatConfig.FeatureDim := Config.FeatConfig.FeatureDim;

  C.ModelConfig.Transducer.Encoder := PAnsiChar(Config.ModelConfig.Transducer.Encoder);
  C.ModelConfig.Transducer.Decoder := PAnsiChar(Config.ModelConfig.Transducer.Decoder);
  C.ModelConfig.Transducer.Joiner := PAnsiChar(Config.ModelConfig.Transducer.Joiner);

  C.ModelConfig.Paraformer.Encoder := PAnsiChar(Config.ModelConfig.Paraformer.Encoder);
  C.ModelConfig.Paraformer.Decoder := PAnsiChar(Config.ModelConfig.Paraformer.Decoder);

  C.ModelConfig.Zipformer2Ctc.Model := PAnsiChar(Config.ModelConfig.Zipformer2Ctc.Model);

  C.ModelConfig.Tokens := PAnsiChar(Config.ModelConfig.Tokens);
  C.ModelConfig.NumThreads := Config.ModelConfig.NumThreads;
  C.ModelConfig.Provider := PAnsiChar(Config.ModelConfig.Provider);
  C.ModelConfig.Debug := Ord(Config.ModelConfig.Debug);
  C.ModelConfig.ModelType := PAnsiChar(Config.ModelConfig.ModelType);
  C.ModelConfig.ModelingUnit := PAnsiChar(Config.ModelConfig.ModelingUnit);
  C.ModelConfig.BpeVocab := PAnsiChar(Config.ModelConfig.BpeVocab);
  C.ModelConfig.TokensBuf := PAnsiChar(Config.ModelConfig.TokensBuf);
  C.ModelConfig.TokensBufSize := Config.ModelConfig.TokensBufSize;
  C.ModelConfig.NemoCtc.Model := PAnsiChar(Config.ModelConfig.NemoCtc.Model);
  C.ModelConfig.ToneCtc.Model := PAnsiChar(Config.ModelConfig.ToneCtc.Model);
  C.ModelConfig.Kaldi.ModelDir := PAnsiChar(Config.ModelConfig.Kaldi.ModelDir);

  C.DecodingMethod := PAnsiChar(Config.DecodingMethod);
  C.MaxActivePaths := Config.MaxActivePaths;
  C.EnableEndpoint := Ord(Config.EnableEndpoint);
  C.Rule1MinTrailingSilence := Config.Rule1MinTrailingSilence;
  C.Rule2MinTrailingSilence := Config.Rule2MinTrailingSilence;
  C.Rule3MinUtteranceLength := Config.Rule3MinUtteranceLength;
  C.HotwordsFile := PAnsiChar(Config.HotwordsFile);
  C.HotwordsScore := Config.HotwordsScore;
  C.CtcFstDecoderConfig.Graph := PAnsiChar(Config.CtcFstDecoderConfig.Graph);
  C.CtcFstDecoderConfig.MaxActive := Config.CtcFstDecoderConfig.MaxActive;
  C.RuleFsts := PAnsiChar(Config.RuleFsts);
  C.RuleFars := PAnsiChar(Config.RuleFars);
  C.BlankPenalty := Config.BlankPenalty;
  C.Hr.Lexicon := PAnsiChar(Config.Hr.Lexicon);
  C.Hr.RuleFsts := PAnsiChar(Config.Hr.RuleFsts);

  Self.Handle := SherpaOnnxCreateOnlineRecognizer(@C);
  Self._Config := Config;
end;

destructor TSherpaOnnxOnlineRecognizer.Destroy;
begin
  SherpaOnnxDestroyOnlineRecognizer(Self.Handle);
  Self.Handle := nil;
end;

function TSherpaOnnxOnlineRecognizer.CreateStream: TSherpaOnnxOnlineStream;
var
  Stream: Pointer;
begin
  Stream := SherpaOnnxCreateOnlineStream(Self.Handle);
  Result := TSherpaOnnxOnlineStream.Create(Stream);
end;

function TSherpaOnnxOnlineRecognizer.CreateStream(Hotwords: AnsiString): TSherpaOnnxOnlineStream;
var
  Stream: Pointer;
begin
  Stream := SherpaOnnxCreateOnlineStreamWithHotwords(Self.Handle, PAnsiChar(Hotwords));
  Result := TSherpaOnnxOnlineStream.Create(Stream);
end;

function TSherpaOnnxOnlineRecognizer.IsReady(Stream: TSherpaOnnxOnlineStream): Boolean;
begin
  Result := SherpaOnnxIsOnlineStreamReady(Self.Handle, Stream.Handle) = 1;
end;

procedure TSherpaOnnxOnlineRecognizer.Decode(Stream: TSherpaOnnxOnlineStream);
begin
  SherpaOnnxDecodeOnlineStream(Self.Handle, Stream.Handle);
end;

procedure TSherpaOnnxOnlineRecognizer.Reset(Stream: TSherpaOnnxOnlineStream);
begin
  SherpaOnnxOnlineStreamReset(Self.Handle, Stream.Handle);
end;

function TSherpaOnnxOnlineRecognizer.IsEndpoint(Stream: TSherpaOnnxOnlineStream): Boolean;
begin
  Result := SherpaOnnxOnlineStreamIsEndpoint(Self.Handle, Stream.Handle) = 1;
end;

function TSherpaOnnxOnlineRecognizer.GetResult(Stream: TSherpaOnnxOnlineStream): TSherpaOnnxOnlineRecognizerResult;
var
  pJson: PAnsiChar;
  JsonData: TJSONData;
  JsonObject : TJSONObject;
  JsonEnum: TJSONEnum;
  I: Integer;
begin
  pJson := SherpaOnnxGetOnlineStreamResultAsJson(Self.Handle, Stream.Handle);

  {
   - https://www.freepascal.org/daily/doc/fcl/fpjson/getjson.html
   - https://www.freepascal.org/daily/doc/fcl/fpjson/tjsondata.html
   - https://www.freepascal.org/daily/doc/fcl/fpjson/tjsonobject.html
   - https://www.freepascal.org/daily/doc/fcl/fpjson/tjsonenum.html
  }

  JsonData := GetJSON(AnsiString(pJson), False);

  JsonObject := JsonData as TJSONObject;

  Result.Text := JsonObject.Strings['text'];

  SetLength(Result.Tokens, JsonObject.Arrays['tokens'].Count);

  I := 0;
  for JsonEnum in JsonObject.Arrays['tokens'] do
  begin
    Result.Tokens[I] := JsonEnum.Value.AsString;
    Inc(I);
  end;

  SetLength(Result.Timestamps, JsonObject.Arrays['timestamps'].Count);
  I := 0;
  for JsonEnum in JsonObject.Arrays['timestamps'] do
  begin
    Result.Timestamps[I] := JsonEnum.Value.AsFloat;
    Inc(I);
  end;

  SherpaOnnxDestroyOnlineStreamResultJson(pJson);
end;


constructor TSherpaOnnxOnlineStream.Create(P: Pointer);
begin
  Self.Handle := P;
end;

destructor TSherpaOnnxOnlineStream.Destroy;
begin
  SherpaOnnxDestroyOnlineStream(Self.Handle);
  Self.Handle := nil;
end;

procedure TSherpaOnnxOnlineStream.AcceptWaveform(const Samples: array of Single; SampleRate: Integer);
begin
  SherpaOnnxOnlineStreamAcceptWaveform(Self.Handle, SampleRate,
    pcfloat(Samples), Length(Samples));
end;

procedure TSherpaOnnxOnlineStream.InputFinished;
begin
  SherpaOnnxOnlineStreamInputFinished(Self.Handle);
end;

function TSherpaOnnxOfflineTransducerModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineTransducerModelConfig(' +
    'Encoder := %s, ' +
    'Decoder := %s, ' +
    'Joiner := %s' +
    ')',
    [Self.Encoder, Self.Decoder, Self.Joiner]);
end;

function TSherpaOnnxOfflineParaformerModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineParaformerModelConfig(Model := %s)',
    [Self.Model]);
end;

function TSherpaOnnxOfflineNemoEncDecCtcModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineNemoEncDecCtcModelConfig(Model := %s)',
    [Self.Model]);
end;

function TSherpaOnnxOfflineDolphinModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineDolphinModelConfig(Model := %s)',
    [Self.Model]);
end;

function TSherpaOnnxOfflineZipformerCtcModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineZipformerCtcModelConfig(Model := %s)',
    [Self.Model]);
end;

function TSherpaOnnxOfflineWenetCtcModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineWenetCtcModelConfig(Model := %s)',
    [Self.Model]);
end;

function TSherpaOnnxOfflineOmnilingualAsrCtcModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineOmnilingualAsrCtcModelConfig(Model := %s)',
    [Self.Model]);
end;

function TSherpaOnnxOfflineMedAsrCtcModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineMedAsrCtcModelConfig(Model := %s)',
    [Self.Model]);
end;

function TSherpaOnnxOfflineFireRedAsrCtcModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineFireRedAsrCtcModelConfig(Model := %s)',
    [Self.Model]);
end;

function TSherpaOnnxOfflineW2vBertCtcModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineW2vBertCtcModelConfig(Model := %s)',
    [Self.Model]);
end;

function TSherpaOnnxOfflineQwen3ASRModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineQwen3ASRModelConfig(' +
    'ConvFrontend := %s' +
    ', Encoder := %s' +
    ', Decoder := %s' +
    ', Tokenizer := %s' +
    ', MaxTotalLen := %d' +
    ', MaxNewTokens := %d' +
    ', Temperature := %.3f' +
    ', TopP := %.3f' +
    ', Seed := %d' +
    ', Hotwords := %s' +
    ')',
    [Self.ConvFrontend, Self.Encoder, Self.Decoder, Self.Tokenizer,
     Self.MaxTotalLen, Self.MaxNewTokens, Self.Temperature,
     Self.TopP, Self.Seed, Self.Hotwords]);
end;

function TSherpaOnnxOfflineFunAsrNanoModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineFunAsrNanoModelConfig(' +
    'EncoderAdaptor := %s' +
    ', LLM := %s' +
    ', Embedding := %s' +
    ', Tokenizer := %s' +
    ', SystemPrompt := %s' +
    ', UserPrompt := %s' +
    ', MaxNewTokens := %d' +
    ', Temperature := %.3f' +
    ', TopP := %.3f' +
    ', Seed := %d' +
    ', Language := %s' +
    ', UseItn := %s' +
    ', Hotwords := %s' +
    ')',
    [Self.EncoderAdaptor, Self.LLM, Self.Embedding, Self.Tokenizer,
     Self.SystemPrompt, Self.UserPrompt, Self.MaxNewTokens, Self.Temperature,
     Self.TopP, Self.Seed, Self.Language, Self.UseItn.ToString, Self.Hotwords]);
end;

function TSherpaOnnxOfflineWhisperModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineWhisperModelConfig(' +
    'Encoder := %s, ' +
    'Decoder := %s, ' +
    'Language := %s, ' +
    'Task := %s, ' +
    'TailPaddings := %d, ' +
    'EnableTokenTimestamps := %s, ' +
    'EnableSegmentTimestamps := %s' +
    ')',
    [Self.Encoder, Self.Decoder, Self.Language, Self.Task, Self.TailPaddings,
     Self.EnableTokenTimestamps.ToString,
     Self.EnableSegmentTimestamps.ToString]);
end;

function TSherpaOnnxOfflineCanaryModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineCanaryModelConfig(' +
    'Encoder := %s, ' +
    'Decoder := %s, ' +
    'SrcLang := %s, ' +
    'TgtLang := %s, ' +
    'UsePnc := %s' +
    ')',
    [Self.Encoder, Self.Decoder, Self.SrcLang,
     Self.TgtLang, Self.UsePnc.ToString]);
end;

function TSherpaOnnxOfflineCohereTranscribeModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineCohereTranscribeModelConfig(' +
    'Encoder := %s, ' +
    'Decoder := %s, ' +
    'Language := %s, ' +
    'UsePunct := %s, ' +
    'UseItn := %s' +
    ')',
    [Self.Encoder, Self.Decoder, Self.Language, Self.UsePunct.ToString,
     Self.UseItn.ToString]);
end;

function TSherpaOnnxOfflineFireRedAsrModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineFireRedAsrModelConfig(' +
    'Encoder := %s, ' +
    'Decoder := %s)',
    [Self.Encoder, Self.Decoder]);
end;

function TSherpaOnnxOfflineMoonshineModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineMoonshineModelConfig(' +
    'Preprocessor := %s, ' +
    'Encoder := %s, ' +
    'UncachedDecoder := %s, ' +
    'CachedDecoder := %s, ' +
    'MergedDecoder := %s)',
    [Self.Preprocessor, Self.Encoder, Self.UncachedDecoder, Self.CachedDecoder,
     Self.MergedDecoder]);
end;

function TSherpaOnnxOfflineTdnnModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineTdnnModelConfig(Model := %s)',
    [Self.Model]);
end;

function TSherpaOnnxOfflineLMConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineLMConfig(' +
    'Model := %s, ' +
    'Scale := %.1f' +
    ')',
    [Self.Model, Self.Scale]);
end;

function TSherpaOnnxOfflineSenseVoiceModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineSenseVoiceModelConfig(' +
    'Model := %s, ' +
    'Language := %s, ' +
    'UseItn := %s' +
    ')',
    [Self.Model, Self.Language, Self.UseItn.ToString]);
end;

function TSherpaOnnxOfflineModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineModelConfig(' +
    'Transducer := %s, ' +
    'Paraformer := %s, ' +
    'NeMoCtc := %s, ' +
    'Whisper := %s, ' +
    'Tdnn := %s, ' +
    'Tokens := %s, ' +
    'NumThreads := %d, ' +
    'Debug := %s, ' +
    'Provider := %s, ' +
    'ModelType := %s, ' +
    'ModelingUnit := %s, ' +
    'BpeVocab := %s, ' +
    'TeleSpeechCtc := %s, ' +
    'SenseVoice := %s, ' +
    'Moonshine := %s, ' +
    'FireRedAsr := %s, ' +
    'Dolphin := %s, ' +
    'ZipformerCtc := %s, ' +
    'Canary := %s, ' +
    'WenetCtc := %s, ' +
     'Omnilingual := %s' +
     ', MedAsr := %s' +
     ', FunAsrNano := %s' +
     ', FireRedAsrCtc := %s' +
     ', Qwen3Asr := %s' +
     ', CohereTranscribe := %s' +
     ', W2vBertCtc := %s' +
     ', Kaldi := %s' +
     ', TokensBuf := %s' +
     ', TokensBufSize := %d' +
     ')',
    [Self.Transducer.ToString, Self.Paraformer.ToString,
     Self.NeMoCtc.ToString, Self.Whisper.ToString, Self.Tdnn.ToString,
     Self.Tokens, Self.NumThreads, Self.Debug.ToString, Self.Provider,
     Self.ModelType, Self.ModelingUnit, Self.BpeVocab,
     Self.TeleSpeechCtc, Self.SenseVoice.ToString, Self.Moonshine.ToString,
     Self.FireRedAsr.ToString, Self.Dolphin.ToString,
     Self.ZipformerCtc.ToString, Self.Canary.ToString, Self.WenetCtc.ToString,
     Self.Omnilingual.ToString, Self.MedAsr.ToString,
     Self.FunAsrNano.ToString, Self.FireRedAsrCtc.ToString,
     Self.Qwen3Asr.ToString, Self.CohereTranscribe.ToString,
     Self.W2vBertCtc.ToString, Self.Kaldi.ToString,
     Self.TokensBuf, Self.TokensBufSize
      ]);
end;

function TSherpaOnnxOfflineRecognizerConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineRecognizerConfig(' +
    'FeatConfig := %s, ' +
    'ModelConfig := %s, ' +
    'LMConfig := %s, ' +
    'DecodingMethod := %s, ' +
    'MaxActivePaths := %d, ' +
    'HotwordsFile := %s, ' +
    'HotwordsScore := %.1f, ' +
    'RuleFsts := %s, ' +
    'RuleFars := %s, ' +
    'BlankPenalty := %1.f, ' +
    'Hr := %s, ' +
    'CtcFstDecoderConfig := %s' +
    ')',
    [Self.FeatConfig.ToString, Self.ModelConfig.ToString,
     Self.LMConfig.ToString, Self.DecodingMethod, Self.MaxActivePaths,
     Self.HotwordsFile, Self.HotwordsScore, Self.RuleFsts, Self.RuleFars,
     Self.BlankPenalty, Self.Hr.ToString, Self.CtcFstDecoderConfig.ToString
     ]);
end;

function ConvertOfflineRecognizerConfig(Config: TSherpaOnnxOfflineRecognizerConfig): SherpaOnnxOfflineRecognizerConfig;
var
  C: SherpaOnnxOfflineRecognizerConfig;
begin
  C := Default(SherpaOnnxOfflineRecognizerConfig);
  C.FeatConfig.SampleRate := Config.FeatConfig.SampleRate;
  C.FeatConfig.FeatureDim := Config.FeatConfig.FeatureDim;

  C.ModelConfig.Transducer.Encoder := PAnsiChar(Config.ModelConfig.Transducer.Encoder);
  C.ModelConfig.Transducer.Decoder := PAnsiChar(Config.ModelConfig.Transducer.Decoder);
  C.ModelConfig.Transducer.Joiner := PAnsiChar(Config.ModelConfig.Transducer.Joiner);

  C.ModelConfig.Paraformer.Model := PAnsiChar(Config.ModelConfig.Paraformer.Model);
  C.ModelConfig.NeMoCtc.Model := PAnsiChar(Config.ModelConfig.NeMoCtc.Model);

  C.ModelConfig.Whisper.Encoder := PAnsiChar(Config.ModelConfig.Whisper.Encoder);
  C.ModelConfig.Whisper.Decoder := PAnsiChar(Config.ModelConfig.Whisper.Decoder);
  C.ModelConfig.Whisper.Language := PAnsiChar(Config.ModelConfig.Whisper.Language);
  C.ModelConfig.Whisper.Task := PAnsiChar(Config.ModelConfig.Whisper.Task);
  C.ModelConfig.Whisper.TailPaddings := Config.ModelConfig.Whisper.TailPaddings;
  C.ModelConfig.Whisper.EnableTokenTimestamps := Ord(Config.ModelConfig.Whisper.EnableTokenTimestamps);
  C.ModelConfig.Whisper.EnableSegmentTimestamps := Ord(Config.ModelConfig.Whisper.EnableSegmentTimestamps);

  C.ModelConfig.Tdnn.Model := PAnsiChar(Config.ModelConfig.Tdnn.Model);

  C.ModelConfig.Tokens := PAnsiChar(Config.ModelConfig.Tokens);
  C.ModelConfig.TokensBuf := PAnsiChar(Config.ModelConfig.TokensBuf);
  C.ModelConfig.TokensBufSize := Config.ModelConfig.TokensBufSize;
  C.ModelConfig.NumThreads := Config.ModelConfig.NumThreads;
  C.ModelConfig.Debug := Ord(Config.ModelConfig.Debug);
  C.ModelConfig.Provider := PAnsiChar(Config.ModelConfig.Provider);
  C.ModelConfig.ModelType := PAnsiChar(Config.ModelConfig.ModelType);
  C.ModelConfig.ModelingUnit := PAnsiChar(Config.ModelConfig.ModelingUnit);
  C.ModelConfig.BpeVocab := PAnsiChar(Config.ModelConfig.BpeVocab);
  C.ModelConfig.TeleSpeechCtc := PAnsiChar(Config.ModelConfig.TeleSpeechCtc);

  C.ModelConfig.SenseVoice.Model := PAnsiChar(Config.ModelConfig.SenseVoice.Model);
  C.ModelConfig.SenseVoice.Language := PAnsiChar(Config.ModelConfig.SenseVoice.Language);
  C.ModelConfig.SenseVoice.UseItn := Ord(Config.ModelConfig.SenseVoice.UseItn);

  C.ModelConfig.Moonshine.Preprocessor := PAnsiChar(Config.ModelConfig.Moonshine.Preprocessor);
  C.ModelConfig.Moonshine.Encoder := PAnsiChar(Config.ModelConfig.Moonshine.Encoder);
  C.ModelConfig.Moonshine.UncachedDecoder := PAnsiChar(Config.ModelConfig.Moonshine.UncachedDecoder);
  C.ModelConfig.Moonshine.CachedDecoder := PAnsiChar(Config.ModelConfig.Moonshine.CachedDecoder);
  C.ModelConfig.Moonshine.MergedDecoder := PAnsiChar(Config.ModelConfig.Moonshine.MergedDecoder);

  C.ModelConfig.FireRedAsr.Encoder := PAnsiChar(Config.ModelConfig.FireRedAsr.Encoder);
  C.ModelConfig.FireRedAsr.Decoder := PAnsiChar(Config.ModelConfig.FireRedAsr.Decoder);

  C.ModelConfig.Dolphin.Model := PAnsiChar(Config.ModelConfig.Dolphin.Model);
  C.ModelConfig.ZipformerCtc.Model := PAnsiChar(Config.ModelConfig.ZipformerCtc.Model);

  C.ModelConfig.Canary.Encoder := PAnsiChar(Config.ModelConfig.Canary.Encoder);
  C.ModelConfig.Canary.Decoder := PAnsiChar(Config.ModelConfig.Canary.Decoder);
  C.ModelConfig.Canary.SrcLang := PAnsiChar(Config.ModelConfig.Canary.SrcLang);
  C.ModelConfig.Canary.TgtLang := PAnsiChar(Config.ModelConfig.Canary.TgtLang);
  C.ModelConfig.Canary.UsePnc := Ord(Config.ModelConfig.Canary.UsePnc);

  C.ModelConfig.WenetCtc.Model := PAnsiChar(Config.ModelConfig.WenetCtc.Model);
  C.ModelConfig.Omnilingual.Model := PAnsiChar(Config.ModelConfig.Omnilingual.Model);
  C.ModelConfig.MedAsr.Model := PAnsiChar(Config.ModelConfig.MedAsr.Model);

  C.ModelConfig.FunAsrNano.EncoderAdaptor := PAnsiChar(Config.ModelConfig.FunAsrNano.EncoderAdaptor);
  C.ModelConfig.FunAsrNano.LLM := PAnsiChar(Config.ModelConfig.FunAsrNano.LLM);
  C.ModelConfig.FunAsrNano.Embedding := PAnsiChar(Config.ModelConfig.FunAsrNano.Embedding);
  C.ModelConfig.FunAsrNano.Tokenizer := PAnsiChar(Config.ModelConfig.FunAsrNano.Tokenizer);
  C.ModelConfig.FunAsrNano.SystemPrompt := PAnsiChar(Config.ModelConfig.FunAsrNano.SystemPrompt);
  C.ModelConfig.FunAsrNano.UserPrompt := PAnsiChar(Config.ModelConfig.FunAsrNano.UserPrompt);
  C.ModelConfig.FunAsrNano.MaxNewTokens := Config.ModelConfig.FunAsrNano.MaxNewTokens;
  C.ModelConfig.FunAsrNano.Temperature := Config.ModelConfig.FunAsrNano.Temperature;
  C.ModelConfig.FunAsrNano.TopP := Config.ModelConfig.FunAsrNano.TopP;
  C.ModelConfig.FunAsrNano.Seed := Config.ModelConfig.FunAsrNano.Seed;
  C.ModelConfig.FunAsrNano.Language := PAnsiChar(Config.ModelConfig.FunAsrNano.Language);
  C.ModelConfig.FunAsrNano.UseItn := Ord(Config.ModelConfig.FunAsrNano.UseItn);
  C.ModelConfig.FunAsrNano.Hotwords := PAnsiChar(Config.ModelConfig.FunAsrNano.Hotwords);

  C.ModelConfig.FireRedAsrCtc.Model := PAnsiChar(Config.ModelConfig.FireRedAsrCtc.Model);

  C.ModelConfig.Qwen3Asr.ConvFrontend := PAnsiChar(Config.ModelConfig.Qwen3Asr.ConvFrontend);
  C.ModelConfig.Qwen3Asr.Encoder := PAnsiChar(Config.ModelConfig.Qwen3Asr.Encoder);
  C.ModelConfig.Qwen3Asr.Decoder := PAnsiChar(Config.ModelConfig.Qwen3Asr.Decoder);
  C.ModelConfig.Qwen3Asr.Tokenizer := PAnsiChar(Config.ModelConfig.Qwen3Asr.Tokenizer);
  C.ModelConfig.Qwen3Asr.MaxTotalLen := Config.ModelConfig.Qwen3Asr.MaxTotalLen;
  C.ModelConfig.Qwen3Asr.MaxNewTokens := Config.ModelConfig.Qwen3Asr.MaxNewTokens;
  C.ModelConfig.Qwen3Asr.Temperature := Config.ModelConfig.Qwen3Asr.Temperature;
  C.ModelConfig.Qwen3Asr.TopP := Config.ModelConfig.Qwen3Asr.TopP;
  C.ModelConfig.Qwen3Asr.Seed := Config.ModelConfig.Qwen3Asr.Seed;
  C.ModelConfig.Qwen3Asr.Hotwords := PAnsiChar(Config.ModelConfig.Qwen3Asr.Hotwords);

  C.ModelConfig.CohereTranscribe.Encoder := PAnsiChar(Config.ModelConfig.CohereTranscribe.Encoder);
  C.ModelConfig.CohereTranscribe.Decoder := PAnsiChar(Config.ModelConfig.CohereTranscribe.Decoder);
  C.ModelConfig.CohereTranscribe.Language := PAnsiChar(Config.ModelConfig.CohereTranscribe.Language);
  C.ModelConfig.CohereTranscribe.UsePunct := Ord(Config.ModelConfig.CohereTranscribe.UsePunct);
  C.ModelConfig.CohereTranscribe.UseItn := Ord(Config.ModelConfig.CohereTranscribe.UseItn);

  C.ModelConfig.W2vBertCtc.Model := PAnsiChar(Config.ModelConfig.W2vBertCtc.Model);
  C.ModelConfig.Kaldi.ModelDir := PAnsiChar(Config.ModelConfig.Kaldi.ModelDir);

  C.LMConfig.Model := PAnsiChar(Config.LMConfig.Model);
  C.LMConfig.Scale := Config.LMConfig.Scale;

  C.DecodingMethod := PAnsiChar(Config.DecodingMethod);
  C.MaxActivePaths := Config.MaxActivePaths;
  C.HotwordsFile := PAnsiChar(Config.HotwordsFile);
  C.HotwordsScore := Config.HotwordsScore;
  C.RuleFsts := PAnsiChar(Config.RuleFsts);
  C.RuleFars := PAnsiChar(Config.RuleFars);
  C.BlankPenalty := Config.BlankPenalty;

  C.Hr.Lexicon := PAnsiChar(Config.Hr.Lexicon);
  C.Hr.RuleFsts := PAnsiChar(Config.Hr.RuleFsts);

  C.CtcFstDecoderConfig.Graph := PAnsiChar(Config.CtcFstDecoderConfig.Graph);
  C.CtcFstDecoderConfig.MaxActive := Config.CtcFstDecoderConfig.MaxActive;

  Result := C;
end;

constructor TSherpaOnnxOfflineRecognizer.Create(Config: TSherpaOnnxOfflineRecognizerConfig);
var
  C: SherpaOnnxOfflineRecognizerConfig;
begin
  C := ConvertOfflineRecognizerConfig(Config);
  Self.Handle := SherpaOnnxCreateOfflineRecognizer(@C);
  Self._Config := Config;
end;

procedure TSherpaOnnxOfflineRecognizer.SetConfig(Config: TSherpaOnnxOfflineRecognizerConfig);
var
  C: SherpaOnnxOfflineRecognizerConfig;
begin
  C := ConvertOfflineRecognizerConfig(Config);
  SherpaOnnxOfflineRecognizerSetConfig(Self.Handle, @C);
  { We don't update Self._Config }
end;

destructor TSherpaOnnxOfflineRecognizer.Destroy;
begin
  SherpaOnnxDestroyOfflineRecognizer(Self.Handle);
  Self.Handle := nil;
end;

function TSherpaOnnxOfflineRecognizer.CreateStream: TSherpaOnnxOfflineStream;
var
  Stream: Pointer;
begin
  Stream := SherpaOnnxCreateOfflineStream(Self.Handle);
  Result := TSherpaOnnxOfflineStream.Create(Stream);
end;

procedure TSherpaOnnxOfflineRecognizer.Decode(Stream: TSherpaOnnxOfflineStream);
begin
  SherpaOnnxDecodeOfflineStream(Self.Handle, Stream.Handle);
end;

function TSherpaOnnxOfflineRecognizer.GetResult(Stream: TSherpaOnnxOfflineStream): TSherpaOnnxOfflineRecognizerResult;
var
  pJson: PAnsiChar;
  JsonData: TJSONData;
  JsonObject : TJSONObject;
  JsonEnum: TJSONEnum;
  I: Integer;
begin
  pJson := SherpaOnnxGetOfflineStreamResultAsJson(Stream.Handle);

  JsonData := GetJSON(AnsiString(pJson), False);

  JsonObject := JsonData as TJSONObject;

  Result.Text := JsonObject.Strings['text'];

  SetLength(Result.Tokens, JsonObject.Arrays['tokens'].Count);

  I := 0;
  for JsonEnum in JsonObject.Arrays['tokens'] do
  begin
    Result.Tokens[I] := JsonEnum.Value.AsString;
    Inc(I);
  end;

  SetLength(Result.Timestamps, JsonObject.Arrays['timestamps'].Count);
  I := 0;
  for JsonEnum in JsonObject.Arrays['timestamps'] do
  begin
    Result.Timestamps[I] := JsonEnum.Value.AsFloat;
    Inc(I);
  end;

  SherpaOnnxDestroyOfflineStreamResultJson(pJson);
end;

constructor TSherpaOnnxOfflineStream.Create(P: Pointer);
begin
  Self.Handle := P;
end;

destructor TSherpaOnnxOfflineStream.Destroy;
begin
  SherpaOnnxDestroyOfflineStream(Self.Handle);
  Self.Handle := nil;
end;

procedure TSherpaOnnxOfflineStream.AcceptWaveform(const Samples: array of Single; SampleRate: Integer);
begin
  SherpaOnnxAcceptWaveformOffline(Self.Handle, SampleRate, pcfloat(Samples),
    Length(Samples));
end;

procedure TSherpaOnnxOfflineStream.SetOption(const Key: AnsiString;
  const Value: AnsiString);
begin
  SherpaOnnxOfflineStreamSetOption(Self.Handle, PAnsiChar(Key),
    PAnsiChar(Value));
end;

function TSherpaOnnxOfflineRecognizerResult.ToString: AnsiString;
var
  TokensStr: AnsiString;
  S: AnsiString;
  TimestampStr: AnsiString;
  T: Single;
  Sep: AnsiString;
begin
  TokensStr := '[';
  Sep := '';
  for S in Self.Tokens do
  begin
    TokensStr := TokensStr + Sep + S;
    Sep := ', ';
  end;
  TokensStr := TokensStr + ']';

  TimestampStr := '[';
  Sep := '';
  for T in Self.Timestamps do
  begin
    TimestampStr := TimestampStr + Sep + Format('%.2f', [T]);
    Sep := ', ';
  end;
  TimestampStr := TimestampStr + ']';

  Result := Format('TSherpaOnnxOfflineRecognizerResult(Text := %s, ' +
    'Tokens := %s, ' +
    'Timestamps := %s' +
    ')',
    [Self.Text, TokensStr, TimestampStr]);
end;

class operator TSherpaOnnxForcedAlignmentOptions.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxForcedAlignmentOptions);
begin
  { All zero: let the C API use its own defaults }
  Dest.Beam := 0;
  Dest.RetryBeam := 0;
  Dest.TransitionScale := 0;
  Dest.SelfLoopScale := 0;
  Dest.AcousticScale := 0;
end;

class operator TSherpaOnnxForcedAlignerConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxForcedAlignerConfig);
begin
  Dest.ModelDir := '';
  Dest.Lexicon := '';
  Dest.Options.Beam := 0;
  Dest.Options.RetryBeam := 0;
  Dest.Options.TransitionScale := 0;
  Dest.Options.SelfLoopScale := 0;
  Dest.Options.AcousticScale := 0;
  Dest.Debug := 0;
end;

function ConvertForcedAlignerConfig(Config: TSherpaOnnxForcedAlignerConfig): SherpaOnnxForcedAlignerConfig;
begin
  Result.ModelDir := PAnsiChar(Config.ModelDir);
  Result.Lexicon := PAnsiChar(Config.Lexicon);
  Result.Options.Beam := Config.Options.Beam;
  Result.Options.RetryBeam := Config.Options.RetryBeam;
  Result.Options.TransitionScale := Config.Options.TransitionScale;
  Result.Options.SelfLoopScale := Config.Options.SelfLoopScale;
  Result.Options.AcousticScale := Config.Options.AcousticScale;
  Result.Debug := Config.Debug;
end;

constructor TSherpaOnnxForcedAligner.Create(Config: TSherpaOnnxForcedAlignerConfig);
var
  C: SherpaOnnxForcedAlignerConfig;
begin
  C := ConvertForcedAlignerConfig(Config);
  Self.Handle := SherpaOnnxCreateForcedAligner(@C);
end;

destructor TSherpaOnnxForcedAligner.Destroy;
begin
  SherpaOnnxDestroyForcedAligner(Self.Handle);
  Self.Handle := nil;
end;

function TSherpaOnnxForcedAligner.CreateStream: TSherpaOnnxOfflineStream;
var
  Stream: Pointer;
begin
  Stream := SherpaOnnxForcedAlignerCreateStream(Self.Handle);
  Result := TSherpaOnnxOfflineStream.Create(Stream);
end;

function TSherpaOnnxForcedAligner.Compute(Stream: TSherpaOnnxOfflineStream;
  const Text: AnsiString): TSherpaOnnxForcedAlignmentResult;
var
  R: PSherpaOnnxForcedAlignmentResult;
  Tiers: PSherpaOnnxForcedAlignmentTier;
  Intervals: PSherpaOnnxForcedAlignmentInterval;
  I: Integer;
  J: Integer;
begin
  Result.Duration := 0;
  Result.FTextGrid := '';
  SetLength(Result.Tiers, 0);

  R := SherpaOnnxForcedAlignerCompute(Self.Handle, Stream.Handle,
    PAnsiChar(Text));
  if R = nil then
    begin
      Exit
    end;

  { Copy everything before the native result is destroyed }
  Result.Duration := R^.Duration;
  Result.FTextGrid := R^.TextGrid;

  SetLength(Result.Tiers, R^.NumTiers);
  Tiers := R^.Tiers;
  for I := 0 to R^.NumTiers - 1 do
    begin
      Result.Tiers[I].Name := Tiers[I].Name;
      SetLength(Result.Tiers[I].Intervals, Tiers[I].NumIntervals);

      Intervals := Tiers[I].Intervals;
      for J := 0 to Tiers[I].NumIntervals - 1 do
        begin
          Result.Tiers[I].Intervals[J].StartTime := Intervals[J].StartTime;
          Result.Tiers[I].Intervals[J].EndTime := Intervals[J].EndTime;
          Result.Tiers[I].Intervals[J].Text := Intervals[J].Text;
        end;
    end;

  SherpaOnnxDestroyForcedAlignmentResult(R);
end;

function TSherpaOnnxForcedAlignmentResult.ToTextGrid: AnsiString;
begin
  Result := FTextGrid;
end;

function TSherpaOnnxForcedAlignmentResult.TextGrid: AnsiString;
begin
  Result := FTextGrid;
end;

function TSherpaOnnxSileroVadModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxSileroVadModelConfig(' +
    'Model := %s, ' +
    'Threshold := %.2f, ' +
    'MinSilenceDuration := %.2f, ' +
    'MinSpeechDuration := %.2f, ' +
    'WindowSize := %d, ' +
    'MaxSpeechDuration := %.2f' +
    ')',
    [Self.Model, Self.Threshold, Self.MinSilenceDuration,
     Self.MinSpeechDuration, Self.WindowSize, Self.MaxSpeechDuration
    ]);
end;

function TSherpaOnnxTenVadModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxTenVadModelConfig(' +
    'Model := %s, ' +
    'Threshold := %.2f, ' +
    'MinSilenceDuration := %.2f, ' +
    'MinSpeechDuration := %.2f, ' +
    'WindowSize := %d, ' +
    'MaxSpeechDuration := %.2f' +
    ')',
    [Self.Model, Self.Threshold, Self.MinSilenceDuration,
     Self.MinSpeechDuration, Self.WindowSize, Self.MaxSpeechDuration
    ]);
end;

function TSherpaOnnxFireRedVadModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxFireRedVadModelConfig(' +
    'Model := %s, ' +
    'Threshold := %.2f, ' +
    'MinSilenceDuration := %.2f, ' +
    'MinSpeechDuration := %.2f, ' +
    'MaxSpeechDuration := %.2f' +
    ')',
    [Self.Model, Self.Threshold, Self.MinSilenceDuration,
     Self.MinSpeechDuration, Self.MaxSpeechDuration
    ]);
end;

class operator TSherpaOnnxOfflineFunAsrNanoModelConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineFunAsrNanoModelConfig);
begin
  Dest.MaxNewTokens := 512;
  Dest.Temperature := 1e-6;
  Dest.TopP := 0.8;
  Dest.Seed := 42;
  Dest.UseItn := False;
end;

class operator TSherpaOnnxOfflineQwen3ASRModelConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineQwen3ASRModelConfig);
begin
  Dest.MaxTotalLen := 512;
  Dest.MaxNewTokens := 128;
  Dest.Temperature := 1e-6;
  Dest.TopP := 0.8;
  Dest.Seed := 42;
end;

class operator TSherpaOnnxSileroVadModelConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxSileroVadModelConfig);
begin
  Dest.Threshold := 0.5;
  Dest.MinSilenceDuration := 0.5;
  Dest.MinSpeechDuration := 0.25;
  Dest.WindowSize := 512;
  Dest.MaxSpeechDuration := 5.0;
end;

class operator TSherpaOnnxTenVadModelConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxTenVadModelConfig);
begin
  Dest.Threshold := 0.5;
  Dest.MinSilenceDuration := 0.5;
  Dest.MinSpeechDuration := 0.25;
  Dest.WindowSize := 256;
  Dest.MaxSpeechDuration := 5.0;
end;

class operator TSherpaOnnxFireRedVadModelConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxFireRedVadModelConfig);
begin
  Dest.Threshold := 0.5;
  Dest.MinSilenceDuration := 0.25;
  Dest.MinSpeechDuration := 0.25;
  Dest.MaxSpeechDuration := 20.0;
end;

function TSherpaOnnxVadModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxVadModelConfig(' +
    'SileroVad := %s, ' +
    'SampleRate := %d, ' +
    'NumThreads := %d, ' +
    'Provider := %s, ' +
    'Debug := %s, ' +
    'TenVad := %s, ' +
    'FireRedVad := %s' +
    ')',
    [Self.SileroVad.ToString, Self.SampleRate, Self.NumThreads, Self.Provider,
     Self.Debug.ToString, Self.TenVad.ToString, Self.FireRedVad.ToString
    ]);
end;

class operator TSherpaOnnxVadModelConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxVadModelConfig);
begin
  Dest.SampleRate := 16000;
  Dest.NumThreads := 1;
  Dest.Provider := 'cpu';
  Dest.Debug := False;
end;

class operator TSherpaOnnxFeatureConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxFeatureConfig);
begin
  Dest.SampleRate := 16000;
  Dest.FeatureDim := 80;
end;

class operator TSherpaOnnxOnlineCtcFstDecoderConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOnlineCtcFstDecoderConfig);
begin
  Dest.MaxActive := 3000;
end;

class operator TSherpaOnnxOfflineCtcFstDecoderConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineCtcFstDecoderConfig);
begin
  Dest.MaxActive := 3000;
end;

class operator TSherpaOnnxOnlineRecognizerConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOnlineRecognizerConfig);
begin
  Dest.DecodingMethod := 'greedy_search';
  Dest.EnableEndpoint := False;
  Dest.Rule1MinTrailingSilence := 2.4;
  Dest.Rule2MinTrailingSilence := 1.2;
  Dest.Rule3MinUtteranceLength := 20;
  Dest.HotwordsScore := 1.5;
  Dest.BlankPenalty := 0;
end;

class operator TSherpaOnnxOnlineModelConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOnlineModelConfig);
begin
  Dest.NumThreads := 1;
  Dest.Provider := 'cpu';
  Dest.Debug := False;
end;

class operator TSherpaOnnxOfflineWhisperModelConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineWhisperModelConfig);
begin
  Dest.Task := 'transcribe';
  Dest.TailPaddings := -1;
  Dest.EnableTokenTimestamps := False;
  Dest.EnableSegmentTimestamps := False;
end;

class operator TSherpaOnnxOfflineCanaryModelConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineCanaryModelConfig);
begin
  Dest.SrcLang := 'en';
  Dest.TgtLang := 'en';
  Dest.UsePnc := True;
end;

class operator TSherpaOnnxOfflineCohereTranscribeModelConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineCohereTranscribeModelConfig);
begin
  Dest.Language := '';
  Dest.UsePunct := True;
  Dest.UseItn := True;
end;

class operator TSherpaOnnxOfflineLMConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineLMConfig);
begin
  Dest.Scale := 1.0;
end;

class operator TSherpaOnnxOfflineSenseVoiceModelConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineSenseVoiceModelConfig);
begin
  Dest.UseItn := True;
end;

class operator TSherpaOnnxOfflineModelConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineModelConfig);
begin
  Dest.NumThreads := 1;
  Dest.Debug := False;
  Dest.Provider := 'cpu';
  Dest.TokensBufSize := 0;
end;

class operator TSherpaOnnxOfflineRecognizerConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineRecognizerConfig);
begin
  Dest.DecodingMethod := 'greedy_search';
  Dest.MaxActivePaths := 4;
  Dest.HotwordsScore := 1.5;
  Dest.BlankPenalty := 0;
end;

constructor TSherpaOnnxCircularBuffer.Create(Capacity: Integer);
begin
  Self.Handle := SherpaOnnxCreateCircularBuffer(Capacity);
end;

destructor TSherpaOnnxCircularBuffer.Destroy;
begin
  SherpaOnnxDestroyCircularBuffer(Self.Handle);
  Self.Handle := nil;
end;

procedure TSherpaOnnxCircularBuffer.Push(Samples: array of Single);
begin
  SherpaOnnxCircularBufferPush(Self.Handle, pcfloat(Samples), Length(Samples));
end;

procedure TSherpaOnnxCircularBuffer.Push(Samples: pcfloat; N: Integer);
begin
  SherpaOnnxCircularBufferPush(Self.Handle, Samples, N);
end;

function TSherpaOnnxCircularBuffer.Get(StartIndex: Int64; N: Integer): TSherpaOnnxSamplesArray;
var
  P: pcfloat;
begin
  Result := nil;

  if N <= 0 then
    Exit;

  P := SherpaOnnxCircularBufferGet(Self.Handle, StartIndex, N);
  if P = nil then
    Exit;

  SetLength(Result, N);

  Move(P[0], Result[0], N * SizeOf(Single));

  SherpaOnnxCircularBufferFree(P);
end;

procedure TSherpaOnnxCircularBuffer.Pop(N: Integer);
begin
  SherpaOnnxCircularBufferPop(Self.Handle, N);
end;

procedure TSherpaOnnxCircularBuffer.Reset;
begin
  SherpaOnnxCircularBufferReset(Self.Handle);
end;

function TSherpaOnnxCircularBuffer.Size: Integer;
begin
  Result := SherpaOnnxCircularBufferSize(Self.Handle);
end;

function TSherpaOnnxCircularBuffer.Head: Int64;
begin
  Result := SherpaOnnxCircularBufferHead(Self.Handle);
end;

constructor TSherpaOnnxVoiceActivityDetector.Create(Config: TSherpaOnnxVadModelConfig; BufferSizeInSeconds: Single);
var
  C: SherpaOnnxVadModelConfig ;
begin
  C := Default(SherpaOnnxVadModelConfig);
  Self._Config := Config;

  C.SileroVad.Model := PAnsiChar(Config.SileroVad.Model);
  C.SileroVad.Threshold := Config.SileroVad.Threshold;
  C.SileroVad.MinSilenceDuration := Config.SileroVad.MinSilenceDuration;
  C.SileroVad.MinSpeechDuration := Config.SileroVad.MinSpeechDuration;
  C.SileroVad.WindowSize := Config.SileroVad.WindowSize;
  C.SileroVad.MaxSpeechDuration := Config.SileroVad.MaxSpeechDuration;

  C.TenVad.Model := PAnsiChar(Config.TenVad.Model);
  C.TenVad.Threshold := Config.TenVad.Threshold;
  C.TenVad.MinSilenceDuration := Config.TenVad.MinSilenceDuration;
  C.TenVad.MinSpeechDuration := Config.TenVad.MinSpeechDuration;
  C.TenVad.WindowSize := Config.TenVad.WindowSize;
  C.TenVad.MaxSpeechDuration := Config.TenVad.MaxSpeechDuration;

  C.FireRedVad.Model := PAnsiChar(Config.FireRedVad.Model);
  C.FireRedVad.Threshold := Config.FireRedVad.Threshold;
  C.FireRedVad.MinSilenceDuration := Config.FireRedVad.MinSilenceDuration;
  C.FireRedVad.MinSpeechDuration := Config.FireRedVad.MinSpeechDuration;
  C.FireRedVad.MaxSpeechDuration := Config.FireRedVad.MaxSpeechDuration;

  C.SampleRate := Config.SampleRate;
  C.NumThreads := Config.NumThreads;
  C.Provider := PAnsiChar(Config.Provider);
  C.Debug := Ord(Config.Debug);

  Self.Handle := SherpaOnnxCreateVoiceActivityDetector(@C, BufferSizeInSeconds);
end;

destructor TSherpaOnnxVoiceActivityDetector.Destroy;
begin
  SherpaOnnxDestroyVoiceActivityDetector(Self.Handle);
  Self.Handle := nil;
end;

procedure TSherpaOnnxVoiceActivityDetector.AcceptWaveform(const Samples: array of Single);
begin
  SherpaOnnxVoiceActivityDetectorAcceptWaveform(Self.Handle, pcfloat(Samples), Length(Samples));
end;

procedure TSherpaOnnxVoiceActivityDetector.AcceptWaveform(const Samples: array of Single; Offset: Integer; N: Integer);
begin
  if Offset + N > Length(Samples) then
    begin
      WriteLn(Format('Invalid arguments!. Array length: %d, Offset: %d, N: %d',
        [Length(Samples), Offset, N]
      ));
      Exit;
    end;

  SherpaOnnxVoiceActivityDetectorAcceptWaveform(Self.Handle,
    pcfloat(Samples) + Offset, N);
end;

function TSherpaOnnxVoiceActivityDetector.IsEmpty: Boolean;
begin
  Result := SherpaOnnxVoiceActivityDetectorEmpty(Self.Handle) = 1;
end;

function TSherpaOnnxVoiceActivityDetector.IsDetected: Boolean;
begin
  Result := SherpaOnnxVoiceActivityDetectorDetected(Self.Handle) = 1;
end;

procedure TSherpaOnnxVoiceActivityDetector.Pop;
begin
  SherpaOnnxVoiceActivityDetectorPop(Self.Handle);
end;

procedure TSherpaOnnxVoiceActivityDetector.Clear;
begin
  SherpaOnnxVoiceActivityDetectorClear(Self.Handle);
end;

function TSherpaOnnxVoiceActivityDetector.Front: TSherpaOnnxSpeechSegment;
var
  P: PSherpaOnnxSpeechSegment;
begin
  Result := Default(TSherpaOnnxSpeechSegment);

  P := SherpaOnnxVoiceActivityDetectorFront(Self.Handle);
  if P = nil then
    Exit;

  Result.Start := P^.Start;
  Result.Samples := nil;
  SetLength(Result.Samples, P^.N);

  if P^.N > 0 then
    Move(P^.Samples[0], Result.Samples[0], P^.N * SizeOf(Single));

  SherpaOnnxDestroySpeechSegment(P);
end;

procedure TSherpaOnnxVoiceActivityDetector.Reset;
begin
  SherpaOnnxVoiceActivityDetectorReset(Self.Handle);
end;

procedure TSherpaOnnxVoiceActivityDetector.Flush;
begin
  SherpaOnnxVoiceActivityDetectorFlush(Self.Handle);
end;

function TSherpaOnnxOfflineTtsVitsModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineTtsVitsModelConfig(' +
    'Model := %s, ' +
    'Lexicon := %s, ' +
    'Tokens := %s, ' +
    'DataDir := %s, ' +
    'NoiseScale := %.2f, ' +
    'NoiseScaleW := %.2f, ' +
    'LengthScale := %.2f' +
    ')',
    [Self.Model, Self.Lexicon, Self.Tokens, Self.DataDir, Self.NoiseScale,
     Self.NoiseScaleW, Self.LengthScale
    ]);
end;

class operator TSherpaOnnxOfflineTtsVitsModelConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineTtsVitsModelConfig);
begin
  Dest.NoiseScale := 0.667;
  Dest.NoiseScaleW := 0.8;
  Dest.LengthScale := 1.0;
end;

class operator TSherpaOnnxGenerationConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxGenerationConfig);
begin
  Dest.SilenceScale := 0.2;
  Dest.Speed := 1.0;
  Dest.Sid := 0;
  Dest.ReferenceAudioLen := 0;
  Dest.ReferenceSampleRate := 0;
  Dest.NumSteps := 5;
end;

function TSherpaOnnxOfflineTtsMatchaModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineTtsMatchaModelConfig(' +
    'AcousticModel := %s, ' +
    'Vocoder := %s, ' +
    'Lexicon := %s, ' +
    'Tokens := %s, ' +
    'DataDir := %s, ' +
    'NoiseScale := %.2f, ' +
    'LengthScale := %.2f' +
    ')',
    [Self.AcousticModel, Self.Vocoder, Self.Lexicon, Self.Tokens,
     Self.DataDir, Self.NoiseScale, Self.LengthScale
    ]);
end;

class operator TSherpaOnnxOfflineTtsMatchaModelConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineTtsMatchaModelConfig);
begin
  Dest.NoiseScale := 0.667;
  Dest.LengthScale := 1.0;
end;

function TSherpaOnnxOfflineTtsKokoroModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineTtsKokoroModelConfig(' +
    'Model := %s, ' +
    'Voices := %s, ' +
    'Tokens := %s, ' +
    'DataDir := %s, ' +
    'LengthScale := %.2f, ' +
    'Lexicon := %s, ' +
    'Lang := %s' +
    ')',
    [Self.Model, Self.Voices, Self.Tokens, Self.DataDir, Self.LengthScale,
     Self.Lexicon, Self.Lang]);
end;

class operator TSherpaOnnxOfflineTtsKokoroModelConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineTtsKokoroModelConfig);
begin
  Dest.LengthScale := 1.0;
end;

function TSherpaOnnxOfflineTtsKittenModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineTtsKittenModelConfig(' +
    'Model := %s, ' +
    'Voices := %s, ' +
    'Tokens := %s, ' +
    'DataDir := %s, ' +
    'LengthScale := %.2f, ' +
    'Lexicon := %s' +
    ')',
    [Self.Model, Self.Voices, Self.Tokens, Self.DataDir, Self.LengthScale,
     Self.Lexicon]);
end;

class operator TSherpaOnnxOfflineTtsKittenModelConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineTtsKittenModelConfig);
begin
  Dest.LengthScale := 1.0;
end;

function TSherpaOnnxOfflineTtsZipVoiceModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineTtsZipVoiceModelConfig(' +
    'Tokens := %s, ' +
    'Encoder := %s, ' +
    'Decoder := %s, ' +
    'Vocoder := %s, ' +
    'DataDir := %s, ' +
    'Lexicon := %s, ' +
    'FeatScale := %.2f, ' +
    'Tshift := %.2f, ' +
    'TargetRms := %.2f, ' +
    'GuidanceScale := %.2f' +
    ')',
    [Self.Tokens, Self.Encoder, Self.Decoder, Self.Vocoder,
     Self.DataDir, Self.Lexicon, Self.FeatScale, Self.Tshift,
     Self.TargetRms, Self.GuidanceScale]);
end;

class operator TSherpaOnnxOfflineTtsZipVoiceModelConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineTtsZipVoiceModelConfig);
begin
  Dest.FeatScale := 0.1;
  Dest.Tshift := 0.5;
  Dest.TargetRms := 0.1;
  Dest.GuidanceScale := 1.0;
end;

class operator TSherpaOnnxOfflineTtsPocketModelConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineTtsPocketModelConfig);
begin
  Dest.VoiceEmbeddingCacheCapacity := 50;
end;

function TSherpaOnnxOfflineTtsPocketModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineTtsPocketModelConfig(' +
    'LmFlow := %s, ' +
    'LmMain := %s, ' +
    'Encoder := %s, ' +
    'Decoder := %s, ' +
    'TextConditioner := %s, ' +
    'VocabJson := %s, ' +
    'TokenScoresJson := %s, ' +
    'VoiceEmbeddingCacheCapacity := %d' +
    ')',
    [Self.LmFlow, Self.LmMain, Self.Encoder, Self.Decoder, Self.TextConditioner,
     Self.VocabJson, Self.TokenScoresJson, Self.VoiceEmbeddingCacheCapacity]);
end;

function TSherpaOnnxOfflineTtsSupertonicModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineTtsSupertonicModelConfig(' +
    'DurationPredictor := %s, ' +
    'TextEncoder := %s, ' +
    'VectorEstimator := %s, ' +
    'Vocoder := %s, ' +
    'TtsJson := %s, ' +
    'UnicodeIndexer := %s, ' +
    'VoiceStyle := %s' +
    ')',
    [Self.DurationPredictor, Self.TextEncoder, Self.VectorEstimator, Self.Vocoder,
     Self.TtsJson, Self.UnicodeIndexer, Self.VoiceStyle]);
end;

function TSherpaOnnxOfflineTtsModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineTtsModelConfig(' +
    'Vits := %s, ' +
    'NumThreads := %d, ' +
    'Debug := %s, ' +
    'Provider := %s, ' +
    'Matcha := %s, ' +
    'Kokoro := %s, ' +
    'Kitten := %s, ' +
    'ZipVoice := %s, ' +
    'Pocket := %s, ' +
    'Supertonic := %s' +
    ')',
    [Self.Vits.ToString, Self.NumThreads, Self.Debug.ToString, Self.Provider,
     Self.Matcha.ToString, Self.Kokoro.ToString, Self.Kitten.ToString,
     Self.ZipVoice.ToString, Self.Pocket.ToString, Self.Supertonic.ToString
    ]);
end;

class operator TSherpaOnnxOfflineTtsModelConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineTtsModelConfig);
begin
  Dest.NumThreads := 1;
  Dest.Debug := False;
  Dest.Provider := 'cpu';
end;

function TSherpaOnnxOfflineTtsConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineTtsConfig(' +
    'Model := %s, ' +
    'RuleFsts := %s, ' +
    'MaxNumSentences := %d, ' +
    'RuleFars := %s, ' +
    'SilenceScale := %f' +
    ')',
    [Self.Model.ToString, Self.RuleFsts, Self.MaxNumSentences, Self.RuleFars,
     Self.SilenceScale]);
end;

class operator TSherpaOnnxOfflineTtsConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineTtsConfig);
begin
  Dest.MaxNumSentences := 1;
  Dest.SilenceScale := 0.2;
end;

constructor TSherpaOnnxOfflineTts.Create(Config: TSherpaOnnxOfflineTtsConfig);
var
  C: SherpaOnnxOfflineTtsConfig;
  P: PAnsiChar;
begin
  C := Default(SherpaOnnxOfflineTtsConfig);
  Self._Config := Config;

  C.Model.Vits.Model := PAnsiChar(Config.Model.Vits.Model);
  C.Model.Vits.Lexicon := PAnsiChar(Config.Model.Vits.Lexicon);
  C.Model.Vits.Tokens := PAnsiChar(Config.Model.Vits.Tokens);
  C.Model.Vits.DataDir := PAnsiChar(Config.Model.Vits.DataDir);
  C.Model.Vits.NoiseScale := Config.Model.Vits.NoiseScale;
  C.Model.Vits.NoiseScaleW := Config.Model.Vits.NoiseScaleW;
  C.Model.Vits.LengthScale := Config.Model.Vits.LengthScale;

  C.Model.Matcha.AcousticModel := PAnsiChar(Config.Model.Matcha.AcousticModel);
  C.Model.Matcha.Vocoder := PAnsiChar(Config.Model.Matcha.Vocoder);
  C.Model.Matcha.Lexicon := PAnsiChar(Config.Model.Matcha.Lexicon);
  C.Model.Matcha.Tokens := PAnsiChar(Config.Model.Matcha.Tokens);
  C.Model.Matcha.DataDir := PAnsiChar(Config.Model.Matcha.DataDir);
  C.Model.Matcha.NoiseScale := Config.Model.Matcha.NoiseScale;
  C.Model.Matcha.LengthScale := Config.Model.Matcha.LengthScale;

  C.Model.Kokoro.Model := PAnsiChar(Config.Model.Kokoro.Model);
  C.Model.Kokoro.Voices := PAnsiChar(Config.Model.Kokoro.Voices);
  C.Model.Kokoro.Tokens := PAnsiChar(Config.Model.Kokoro.Tokens);
  C.Model.Kokoro.DataDir := PAnsiChar(Config.Model.Kokoro.DataDir);
  C.Model.Kokoro.LengthScale := Config.Model.Kokoro.LengthScale;
  C.Model.Kokoro.Lexicon := PAnsiChar(Config.Model.Kokoro.Lexicon);
  C.Model.Kokoro.Lang := PAnsiChar(Config.Model.Kokoro.Lang);

  C.Model.Kitten.Model := PAnsiChar(Config.Model.Kitten.Model);
  C.Model.Kitten.Voices := PAnsiChar(Config.Model.Kitten.Voices);
  C.Model.Kitten.Tokens := PAnsiChar(Config.Model.Kitten.Tokens);
  C.Model.Kitten.DataDir := PAnsiChar(Config.Model.Kitten.DataDir);
  C.Model.Kitten.LengthScale := Config.Model.Kitten.LengthScale;
  C.Model.Kitten.Lexicon := PAnsiChar(Config.Model.Kitten.Lexicon);

  C.Model.ZipVoice.Tokens := PAnsiChar(Config.Model.ZipVoice.Tokens);
  C.Model.ZipVoice.Encoder := PAnsiChar(Config.Model.ZipVoice.Encoder);
  C.Model.ZipVoice.Decoder := PAnsiChar(Config.Model.ZipVoice.Decoder);
  C.Model.ZipVoice.Vocoder := PAnsiChar(Config.Model.ZipVoice.Vocoder);
  C.Model.ZipVoice.DataDir := PAnsiChar(Config.Model.ZipVoice.DataDir);
  C.Model.ZipVoice.Lexicon := PAnsiChar(Config.Model.ZipVoice.Lexicon);
  C.Model.ZipVoice.FeatScale := Config.Model.ZipVoice.FeatScale;
  C.Model.ZipVoice.Tshift := Config.Model.ZipVoice.Tshift;
  C.Model.ZipVoice.TargetRms := Config.Model.ZipVoice.TargetRms;
  C.Model.ZipVoice.GuidanceScale := Config.Model.ZipVoice.GuidanceScale;

  C.Model.Pocket.LmFlow := PAnsiChar(Config.Model.Pocket.LmFlow);
  C.Model.Pocket.LmMain := PAnsiChar(Config.Model.Pocket.LmMain);
  C.Model.Pocket.Encoder := PAnsiChar(Config.Model.Pocket.Encoder);
  C.Model.Pocket.Decoder := PAnsiChar(Config.Model.Pocket.Decoder);
  C.Model.Pocket.TextConditioner := PAnsiChar(Config.Model.Pocket.TextConditioner);
  C.Model.Pocket.VocabJson := PAnsiChar(Config.Model.Pocket.VocabJson);
  C.Model.Pocket.TokenScoresJson := PAnsiChar(Config.Model.Pocket.TokenScoresJson);
  C.Model.Pocket.VoiceEmbeddingCacheCapacity := Config.Model.Pocket.VoiceEmbeddingCacheCapacity;

  C.Model.Supertonic.DurationPredictor := PAnsiChar(Config.Model.Supertonic.DurationPredictor);
  C.Model.Supertonic.TextEncoder := PAnsiChar(Config.Model.Supertonic.TextEncoder);
  C.Model.Supertonic.VectorEstimator := PAnsiChar(Config.Model.Supertonic.VectorEstimator);
  C.Model.Supertonic.Vocoder := PAnsiChar(Config.Model.Supertonic.Vocoder);
  C.Model.Supertonic.TtsJson := PAnsiChar(Config.Model.Supertonic.TtsJson);
  C.Model.Supertonic.UnicodeIndexer := PAnsiChar(Config.Model.Supertonic.UnicodeIndexer);
  C.Model.Supertonic.VoiceStyle := PAnsiChar(Config.Model.Supertonic.VoiceStyle);

  C.Model.NumThreads := Config.Model.NumThreads;
  C.Model.Provider := PAnsiChar(Config.Model.Provider);
  C.Model.Debug := Ord(Config.Model.Debug);

  C.RuleFsts := PAnsiChar(Config.RuleFsts);
  C.MaxNumSentences := Config.MaxNumSentences;
  C.RuleFars := PAnsiChar(Config.RuleFars);
  C.SilenceScale := Config.SilenceScale;

  Self.Handle := SherpaOnnxCreateOfflineTts(@C);
  if Self.Handle = nil then
    raise Exception.Create('SherpaOnnxCreateOfflineTts failed. Please check your config');

  Self.SampleRate := SherpaOnnxOfflineTtsSampleRate(Self.Handle);
  Self.NumSpeakers := SherpaOnnxOfflineTtsNumSpeakers(Self.Handle);
  P := SherpaOnnxOfflineTtsLang(Self.Handle);
  Self.Lang := P;
  SherpaOnnxDestroyOfflineTtsLang(P);
end;

destructor TSherpaOnnxOfflineTts.Destroy;
begin
  SherpaOnnxDestroyOfflineTts(Self.Handle);
  Self.Handle := nil;
end;

function ExtractGeneratedAudio(Audio: PSherpaOnnxGeneratedAudio): TSherpaOnnxGeneratedAudio;
begin
  Result := Default(TSherpaOnnxGeneratedAudio);

  if Audio = nil then
    Exit;

  SetLength(Result.Samples, Audio^.N);
  Result.SampleRate := Audio^.SampleRate;

  if Audio^.N > 0 then
    Move(Audio^.Samples[0], Result.Samples[0], Audio^.N * SizeOf(Single));

  SherpaOnnxDestroyOfflineTtsGeneratedAudio(Audio);
end;

{ Adapts TSherpaOnnxGeneratedAudioCallbackWithArg (no progress) to
  TSherpaOnnxGeneratedAudioProgressCallbackWithArg so we can use the
  non-deprecated SherpaOnnxOfflineTtsGenerateWithConfig. }
var
  _OfflineTtsCallbackWithArg: TSherpaOnnxGeneratedAudioCallbackWithArg;
  _OfflineTtsCallbackWithArgUserArg: Pointer;

function _OfflineTtsCallbackWithArgWrapper(Samples: pcfloat; N: cint32;
  P: cfloat; Arg: Pointer): cint32; cdecl;
begin
  Result := _OfflineTtsCallbackWithArg(Samples, N, _OfflineTtsCallbackWithArgUserArg);
end;

function TSherpaOnnxOfflineTts.Generate(Text: AnsiString; SpeakerId: Integer;
  Speed: Single): TSherpaOnnxGeneratedAudio;
var
  Audio: PSherpaOnnxGeneratedAudio;
  // Must be the C-layout record, not TSherpaOnnxGenerationConfig: the C API
  // reads the raw SherpaOnnxGenerationConfig (15 fields) from this address.
  C: SherpaOnnxGenerationConfig;
begin
  C := Default(SherpaOnnxGenerationConfig);
  C.Sid := SpeakerId;
  C.Speed := Speed;
  Audio := SherpaOnnxOfflineTtsGenerateWithConfig(Self.Handle, PAnsiChar(Text),
    @C, nil, nil);
  Result := ExtractGeneratedAudio(Audio);
end;

function TSherpaOnnxOfflineTts.Generate(Text: AnsiString; SpeakerId: Integer;
  Speed: Single;
  Callback: TSherpaOnnxGeneratedAudioCallbackWithArg;
  Arg: Pointer
  ): TSherpaOnnxGeneratedAudio;
var
  Audio: PSherpaOnnxGeneratedAudio;
  // Must be the C-layout record, not TSherpaOnnxGenerationConfig: the C API
  // reads the raw SherpaOnnxGenerationConfig (15 fields) from this address.
  C: SherpaOnnxGenerationConfig;
begin
  C := Default(SherpaOnnxGenerationConfig);
  C.Sid := SpeakerId;
  C.Speed := Speed;

  _OfflineTtsCallbackWithArg := Callback;
  _OfflineTtsCallbackWithArgUserArg := Arg;

  if Assigned(Callback) then
    Audio := SherpaOnnxOfflineTtsGenerateWithConfig(Self.Handle, PAnsiChar(Text),
      @C, @_OfflineTtsCallbackWithArgWrapper, nil)
  else
    Audio := SherpaOnnxOfflineTtsGenerateWithConfig(Self.Handle, PAnsiChar(Text),
      @C, nil, nil);

  Result := ExtractGeneratedAudio(Audio);
end;

function TSherpaOnnxOfflineTts.Generate(Text: AnsiString;
  GenerationConfig: TSherpaOnnxGenerationConfig;
  Callback: TSherpaOnnxGeneratedAudioProgressCallbackWithArg;
  Arg: Pointer
  ): TSherpaOnnxGeneratedAudio;
var
  Audio: PSherpaOnnxGeneratedAudio;
  C: SherpaOnnxGenerationConfig;
  ReferenceAudio: TSherpaOnnxSamplesArray;
  CReferenceAudio: pcfloat;
  ReferenceText: AnsiString;
  Extra: AnsiString;
  PhonemeCodepoints: TSherpaOnnxInt32ArrayArray;
  FlatCodepoints: TSherpaOnnxInt32Array;
  CodepointLens: TSherpaOnnxInt32Array;
  Tokens: TSherpaOnnxStringArrayArray;
  FlatTokens: array of PAnsiChar;
  TokenLens: TSherpaOnnxInt32Array;
  NumCodepoints: Integer;
  NumTokens: Integer;
  I: Integer;
  J: Integer;
  K: Integer;
begin
  C := Default(SherpaOnnxGenerationConfig);
  C.SilenceScale := GenerationConfig.SilenceScale;
  C.Speed := GenerationConfig.Speed;
  C.Sid := GenerationConfig.Sid;
  ReferenceAudio := GenerationConfig.ReferenceAudio;
  CReferenceAudio := nil;
  C.ReferenceAudio := nil;
  C.ReferenceAudioLen := Length(ReferenceAudio);
  if C.ReferenceAudioLen > 0 then
    begin
      GetMem(CReferenceAudio, C.ReferenceAudioLen * SizeOf(Single));
      Move(ReferenceAudio[0], CReferenceAudio[0], C.ReferenceAudioLen * SizeOf(Single));
      C.ReferenceAudio := CReferenceAudio;
    end;
  C.ReferenceSampleRate:= GenerationConfig.ReferenceSampleRate;
  ReferenceText := GenerationConfig.ReferenceText;
  C.ReferenceText := PAnsiChar(ReferenceText);
  C.NumSteps := GenerationConfig.NumSteps;
  Extra := GenerationConfig.Extra;
  C.Extra := PAnsiChar(Extra);

  { Flatten PhonemeCodepoints; the C API takes a flat array plus the
    length of each sentence. The local copies keep the arrays alive
    during the call. }
  PhonemeCodepoints := GenerationConfig.PhonemeCodepoints;
  NumCodepoints := 0;
  for I := 0 to High(PhonemeCodepoints) do
    Inc(NumCodepoints, Length(PhonemeCodepoints[I]));
  if (Length(PhonemeCodepoints) > 0) and (NumCodepoints > 0) then
    begin
      SetLength(FlatCodepoints, NumCodepoints);
      SetLength(CodepointLens, Length(PhonemeCodepoints));
      K := 0;
      for I := 0 to High(PhonemeCodepoints) do
        begin
          CodepointLens[I] := Length(PhonemeCodepoints[I]);
          for J := 0 to High(PhonemeCodepoints[I]) do
            begin
              FlatCodepoints[K] := PhonemeCodepoints[I][J];
              Inc(K);
            end;
        end;
      C.PhonemeCodepoints := pcint32(@FlatCodepoints[0]);
      C.PhonemeCodepointsLens := pcint32(@CodepointLens[0]);
      C.PhonemeCodepointsNumSentences := Length(CodepointLens);
    end;

  { Flatten Tokens the same way. }
  Tokens := GenerationConfig.Tokens;
  NumTokens := 0;
  for I := 0 to High(Tokens) do
    Inc(NumTokens, Length(Tokens[I]));
  if (Length(Tokens) > 0) and (NumTokens > 0) then
    begin
      SetLength(FlatTokens, NumTokens);
      SetLength(TokenLens, Length(Tokens));
      K := 0;
      for I := 0 to High(Tokens) do
        begin
          TokenLens[I] := Length(Tokens[I]);
          for J := 0 to High(Tokens[I]) do
            begin
              FlatTokens[K] := PAnsiChar(Tokens[I][J]);
              Inc(K);
            end;
        end;
      C.Tokens := PPAnsiChar(@FlatTokens[0]);
      C.TokensLens := pcint32(@TokenLens[0]);
      C.TokensNumSentences := Length(TokenLens);
    end;

  Audio := nil;
  try
    Audio := SherpaOnnxOfflineTtsGenerateWithConfig(Self.Handle, PAnsiChar(Text),
      @C, Callback, Arg);
  finally
    if CReferenceAudio <> nil then
      FreeMem(CReferenceAudio);
  end;

  Result := ExtractGeneratedAudio(Audio);
end;

constructor TSherpaOnnxLinearResampler.Create(SampleRateIn: Integer; SampleRateOut: Integer);
var
  MinFreq: Single;
  LowpassCutoff: Single;
  LowpassFilterWidth: Integer = 6;
begin
  if SampleRateIn > SampleRateOut then
    MinFreq := SampleRateOut
  else
    MinFreq := SampleRateIn;

  LowpassCutoff := 0.99 * 0.5 * MinFreq;

  Self.Handle := SherpaOnnxCreateLinearResampler(SampleRateIn,
    SampleRateOut, LowpassCutoff, LowpassFilterWidth);
  Self.InputSampleRate := SampleRateIn;
  Self.OutputSampleRate := SampleRateOut;
end;

destructor TSherpaOnnxLinearResampler.Destroy;
begin
  SherpaOnnxDestroyLinearResampler(Self.Handle);
  Self.Handle := nil;
end;

function TSherpaOnnxLinearResampler.Resample(Samples: pcfloat;
  N: Integer; Flush: Boolean): TSherpaOnnxSamplesArray;
var
  P: PSherpaOnnxResampleOut;
begin
  Result := Default(TSherpaOnnxSamplesArray);
  P := SherpaOnnxLinearResamplerResample(Self.Handle, Samples, N, Ord(Flush));
  if P = nil then
    Exit;

  SetLength(Result, P^.N);

  if P^.N > 0 then
    Move(P^.Samples[0], Result[0], P^.N * SizeOf(Single));

  SherpaOnnxLinearResamplerResampleFree(P);
end;

function TSherpaOnnxLinearResampler.Resample(const Samples: array of Single; Flush: Boolean): TSherpaOnnxSamplesArray;
begin
  Result := Self.Resample(pcfloat(Samples), Length(Samples), Flush);
end;

procedure TSherpaOnnxLinearResampler.Reset;
begin
  SherpaOnnxLinearResamplerReset(Self.Handle);
end;

function TSherpaOnnxOfflineSpeakerSegmentationPyannoteModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineSpeakerSegmentationPyannoteModelConfig(' +
    'Model := %s, WindowShiftRatio := %f)',
    [Self.Model, Self.WindowShiftRatio]);
end;

function TSherpaOnnxOfflineSpeakerSegmentationModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineSpeakerSegmentationPyannoteModelConfig(' +
    'Pyannote := %s, ' +
    'NumThreads := %d, ' +
    'Debug := %s, ' +
    'Provider := %s)',
    [Self.Pyannote.ToString, Self.NumThreads,
     Self.Debug.ToString, Self.Provider]);
end;

class operator TSherpaOnnxOfflineSpeakerSegmentationModelConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineSpeakerSegmentationModelConfig);
begin
  Dest.Pyannote.WindowShiftRatio := 0.1;
  Dest.NumThreads := 1;
  Dest.Debug := False;
  Dest.Provider := 'cpu';
end;

function TSherpaOnnxFastClusteringConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxFastClusteringConfig(' +
    'NumClusters := %d, Threshold := %.3f, ComputeConfidence := %d)',
    [Self.NumClusters, Self.Threshold, Self.ComputeConfidence]);
end;

class operator TSherpaOnnxFastClusteringConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxFastClusteringConfig);
begin
  Dest.NumClusters := -1;
  Dest.Threshold := 0.5;
  Dest.ComputeConfidence := 0;
end;

function TSherpaOnnxSpeakerEmbeddingExtractorConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxSpeakerEmbeddingExtractorConfig(' +
    'Model := %s, '+
    'NumThreads := %d, '+
    'Debug := %s, '+
    'Provider := %s)',
    [Self.Model, Self.NumThreads, Self.Debug.ToString, Self.Provider]);
end;

class operator TSherpaOnnxSpeakerEmbeddingExtractorConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxSpeakerEmbeddingExtractorConfig);
begin
  Dest.NumThreads := 1;
  Dest.Debug := False;
  Dest.Provider := 'cpu';
end;

function TSherpaOnnxOfflineSpeakerDiarizationConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineSpeakerDiarizationConfig(' +
    'Segmentation := %s, '+
    'Embedding := %s, '+
    'Clustering := %s, '+
    'MinDurationOn := %.3f, '+
    'MinDurationOff := %.3f)',
    [Self.Segmentation.ToString, Self.Embedding.ToString,
     Self.Clustering.ToString, Self.MinDurationOn, Self.MinDurationOff]);
end;

class operator TSherpaOnnxOfflineSpeakerDiarizationConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineSpeakerDiarizationConfig);
begin
  Dest.MinDurationOn := 0.2;
  Dest.MinDurationOff := 0.5;
end;

function TSherpaOnnxOfflineSpeakerDiarizationSegment.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineSpeakerDiarizationSegment(' +
    'Start := %.3f, '+
    'Stop := %.3f, '+
    'Speaker := %d, '+
    'Confidence := %.3f)',
    [Self.Start, Self.Stop, Self.Speaker, Self.Confidence]);
end;

constructor TSherpaOnnxOfflineSpeakerDiarization.Create(Config: TSherpaOnnxOfflineSpeakerDiarizationConfig);
var
  C: SherpaOnnxOfflineSpeakerDiarizationConfig;
begin
  C := Default(SherpaOnnxOfflineSpeakerDiarizationConfig);
  C.Segmentation.Pyannote.Model := PAnsiChar(Config.Segmentation.Pyannote.Model);
  C.Segmentation.Pyannote.WindowShiftRatio :=
    Config.Segmentation.Pyannote.WindowShiftRatio;
  C.Segmentation.NumThreads := Config.Segmentation.NumThreads;
  C.Segmentation.Debug := Ord(Config.Segmentation.Debug);
  C.Segmentation.Provider := PAnsiChar(Config.Segmentation.Provider);

  C.Embedding.Model := PAnsiChar(Config.Embedding.Model);
  C.Embedding.NumThreads := Config.Embedding.NumThreads;
  C.Embedding.Debug := Ord(Config.Embedding.Debug);
  C.Embedding.Provider := PAnsiChar(Config.Embedding.Provider);

  C.Clustering.NumClusters := Config.Clustering.NumClusters;
  C.Clustering.Threshold := Config.Clustering.Threshold;
  C.Clustering.ComputeConfidence := Config.Clustering.ComputeConfidence;

  C.MinDurationOn := Config.MinDurationOn;
  C.MinDurationOff := Config.MinDurationOff;

  Self.Handle := SherpaOnnxCreateOfflineSpeakerDiarization(@C);
  Self._Config := Config;
  Self.SampleRate :=  0;

  if Self.Handle <> nil then
    begin
      Self.SampleRate := SherpaOnnxOfflineSpeakerDiarizationGetSampleRate(Self.Handle);
    end;
end;

destructor TSherpaOnnxOfflineSpeakerDiarization.Destroy;
begin
  SherpaOnnxDestroyOfflineSpeakerDiarization(Self.Handle);
  Self.Handle := nil;
end;

procedure TSherpaOnnxOfflineSpeakerDiarization.SetConfig(Config: TSherpaOnnxOfflineSpeakerDiarizationConfig);
var
  C: SherpaOnnxOfflineSpeakerDiarizationConfig;
begin
  C := Default(SherpaOnnxOfflineSpeakerDiarizationConfig);

  C.Clustering.NumClusters := Config.Clustering.NumClusters;
  C.Clustering.Threshold := Config.Clustering.Threshold;
  C.Clustering.ComputeConfidence := Config.Clustering.ComputeConfidence;

  SherpaOnnxOfflineSpeakerDiarizationSetConfig(Self.Handle, @C);
end;

function TSherpaOnnxOfflineSpeakerDiarization.Process(const Samples: array of Single): TSherpaOnnxOfflineSpeakerDiarizationSegmentArray;
var
  R: Pointer;
  NumSegments: Integer;
  I: Integer;
  Segments: PSherpaOnnxOfflineSpeakerDiarizationSegment;
begin
  Result := nil;

  R := SherpaOnnxOfflineSpeakerDiarizationProcess(Self.Handle, pcfloat(Samples), Length(Samples));
  if R = nil then
    begin
      Exit
    end;
  NumSegments := SherpaOnnxOfflineSpeakerDiarizationResultGetNumSegments(R);

  Segments := SherpaOnnxOfflineSpeakerDiarizationResultSortByStartTime(R);

  SetLength(Result, NumSegments);
  for I := Low(Result) to High(Result) do
    begin
      Result[I].Start := Segments[I].Start;
      Result[I].Stop := Segments[I].Stop;
      Result[I].Speaker := Segments[I].Speaker;
      Result[I].Confidence := Segments[I].Confidence;
    end;

  SherpaOnnxOfflineSpeakerDiarizationDestroySegment(Segments);
  SherpaOnnxOfflineSpeakerDiarizationDestroyResult(R);
end;

function TSherpaOnnxOfflineSpeakerDiarization.Process(const Samples: array of Single;
  callback: PSherpaOnnxOfflineSpeakerDiarizationProgressCallbackNoArg): TSherpaOnnxOfflineSpeakerDiarizationSegmentArray;
var
  R: Pointer;
  NumSegments: Integer;
  I: Integer;
  Segments: PSherpaOnnxOfflineSpeakerDiarizationSegment;
begin
  Result := nil;

  R := SherpaOnnxOfflineSpeakerDiarizationProcessWithCallbackNoArg(Self.Handle, pcfloat(Samples), Length(Samples), callback);
  if R = nil then
    begin
      Exit
    end;
  NumSegments := SherpaOnnxOfflineSpeakerDiarizationResultGetNumSegments(R);

  Segments := SherpaOnnxOfflineSpeakerDiarizationResultSortByStartTime(R);

  SetLength(Result, NumSegments);
  for I := Low(Result) to High(Result) do
    begin
      Result[I].Start := Segments[I].Start;
      Result[I].Stop := Segments[I].Stop;
      Result[I].Speaker := Segments[I].Speaker;
      Result[I].Confidence := Segments[I].Confidence;
    end;

  SherpaOnnxOfflineSpeakerDiarizationDestroySegment(Segments);
  SherpaOnnxOfflineSpeakerDiarizationDestroyResult(R);
end;

function TSherpaOnnxOfflineSpeechDenoiserGtcrnModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineSpeechDenoiserGtcrnModelConfig(' +
    'Model := %s)', [Self.Model]);
end;

function TSherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig(' +
    'Model := %s, AttenuationLimitDb := %f)',
    [Self.Model, Self.AttenuationLimitDb]);
end;

function TSherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig(' +
    'EnrollModel := %s, ChunkModel := %s, VoiceSample := %s)',
    [Self.EnrollModel, Self.ChunkModel, Self.VoiceSample]);
end;

function TSherpaOnnxOfflineSpeechDenoiserModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineSpeechDenoiserModelConfig(' +
    'Gtcrn := %s, '+
    'DpdfNet := %s, '+
    'VoxLock := %s, '+
    'NumThreads := %d, '+
    'Debug := %s, '+
    'Provider := %s)',
    [Self.Gtcrn.ToString, Self.DpdfNet.ToString, Self.VoxLock.ToString, Self.NumThreads, Self.Debug.ToString, Self.Provider]);
end;

class operator TSherpaOnnxOfflineSpeechDenoiserModelConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineSpeechDenoiserModelConfig);
begin
  Dest.NumThreads := 1;
  Dest.Debug := False;
  Dest.Provider := 'cpu';
end;

function TSherpaOnnxOfflineSpeechDenoiserConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineSpeechDenoiserConfig(' +
    'Model := %s)', [Self.Model.ToString]);
end;

function TSherpaOnnxOnlineSpeechDenoiserConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOnlineSpeechDenoiserConfig(' +
    'Model := %s)', [Self.Model.ToString]);
end;

function ExtractDenoisedAudio(Audio: PSherpaOnnxDenoisedAudio): TSherpaOnnxDenoisedAudio;
begin
  Result := Default(TSherpaOnnxDenoisedAudio);

  if Audio = nil then
    Exit;

  SetLength(Result.Samples, Audio^.N);
  Result.SampleRate := Audio^.SampleRate;

  if Audio^.N > 0 then
    Move(Audio^.Samples[0], Result.Samples[0], Audio^.N * SizeOf(Single));

  SherpaOnnxDestroyDenoisedAudio(Audio);
end;

constructor TSherpaOnnxOfflineSpeechDenoiser.Create(Config: TSherpaOnnxOfflineSpeechDenoiserConfig);
var
  C: SherpaOnnxOfflineSpeechDenoiserConfig;
begin
  C := Default(SherpaOnnxOfflineSpeechDenoiserConfig);
  C.Model.Gtcrn.Model := PAnsiChar(Config.Model.Gtcrn.Model);
  C.Model.DpdfNet.Model := PAnsiChar(Config.Model.DpdfNet.Model);
  C.Model.DpdfNet.AttenuationLimitDb :=
    Config.Model.DpdfNet.AttenuationLimitDb;
  C.Model.VoxLock.EnrollModel := PAnsiChar(Config.Model.VoxLock.EnrollModel);
  C.Model.VoxLock.ChunkModel := PAnsiChar(Config.Model.VoxLock.ChunkModel);
  C.Model.VoxLock.VoiceSample := PAnsiChar(Config.Model.VoxLock.VoiceSample);
  C.Model.NumThreads := Config.Model.NumThreads;
  C.Model.Debug := Ord(Config.Model.Debug);
  C.Model.Provider := PAnsiChar(Config.Model.Provider);

  Self.Handle := SherpaOnnxCreateOfflineSpeechDenoiser(@C);
  Self._Config := Config;
  Self.SampleRate :=  0;

  if Self.Handle <> nil then
    begin
      Self.SampleRate := SherpaOnnxOfflineSpeechDenoiserGetSampleRate(Self.Handle);
    end;
end;

destructor TSherpaOnnxOfflineSpeechDenoiser.Destroy;
begin
  SherpaOnnxDestroyOfflineSpeechDenoiser(Self.Handle);
  Self.Handle := nil;
end;

function TSherpaOnnxOfflineSpeechDenoiser.Run(const Samples: array of Single; InputSampleRate: Integer): TSherpaOnnxDenoisedAudio;
var
  Audio: PSherpaOnnxDenoisedAudio;
begin
  Audio := SherpaOnnxOfflineSpeechDenoiserRun(Self.Handle, pcfloat(Samples), Length(Samples), InputSampleRate);
  Result := ExtractDenoisedAudio(Audio);
end;

constructor TSherpaOnnxOnlineSpeechDenoiser.Create(Config: TSherpaOnnxOnlineSpeechDenoiserConfig);
var
  C: SherpaOnnxOnlineSpeechDenoiserConfig;
begin
  C := Default(SherpaOnnxOnlineSpeechDenoiserConfig);
  C.Model.Gtcrn.Model := PAnsiChar(Config.Model.Gtcrn.Model);
  C.Model.DpdfNet.Model := PAnsiChar(Config.Model.DpdfNet.Model);
  C.Model.VoxLock.EnrollModel := PAnsiChar(Config.Model.VoxLock.EnrollModel);
  C.Model.VoxLock.ChunkModel := PAnsiChar(Config.Model.VoxLock.ChunkModel);
  C.Model.VoxLock.VoiceSample := PAnsiChar(Config.Model.VoxLock.VoiceSample);
  C.Model.NumThreads := Config.Model.NumThreads;
  C.Model.Debug := Ord(Config.Model.Debug);
  C.Model.Provider := PAnsiChar(Config.Model.Provider);

  Self.Handle := SherpaOnnxCreateOnlineSpeechDenoiser(@C);
  Self._Config := Config;
  Self.SampleRate := 0;
  Self.FrameShiftInSamples := 0;

  if Self.Handle <> nil then
    begin
      Self.SampleRate := SherpaOnnxOnlineSpeechDenoiserGetSampleRate(Self.Handle);
      Self.FrameShiftInSamples := SherpaOnnxOnlineSpeechDenoiserGetFrameShiftInSamples(Self.Handle);
    end;
end;

destructor TSherpaOnnxOnlineSpeechDenoiser.Destroy;
begin
  SherpaOnnxDestroyOnlineSpeechDenoiser(Self.Handle);
  Self.Handle := nil;
end;

function TSherpaOnnxOnlineSpeechDenoiser.Run(const Samples: array of Single; InputSampleRate: Integer): TSherpaOnnxDenoisedAudio;
var
  Audio: PSherpaOnnxDenoisedAudio;
begin
  Audio := SherpaOnnxOnlineSpeechDenoiserRun(Self.Handle, pcfloat(Samples), Length(Samples), InputSampleRate);
  Result := ExtractDenoisedAudio(Audio);
end;

function TSherpaOnnxOnlineSpeechDenoiser.Flush: TSherpaOnnxDenoisedAudio;
var
  Audio: PSherpaOnnxDenoisedAudio;
begin
  Audio := SherpaOnnxOnlineSpeechDenoiserFlush(Self.Handle);
  Result := ExtractDenoisedAudio(Audio);
end;

procedure TSherpaOnnxOnlineSpeechDenoiser.Reset;
begin
  SherpaOnnxOnlineSpeechDenoiserReset(Self.Handle);
end;

function TSherpaOnnxOfflineMachineTranslationVoxNexusModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineMachineTranslationVoxNexusModelConfig(' +
    'Encoder := %s, ' +
    'Decoder := %s, ' +
    'Tokenizer := %s' +
    ')',
    [Self.Encoder, Self.Decoder, Self.Tokenizer
    ]);
end;

function TSherpaOnnxOfflineMachineTranslationModelConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineMachineTranslationModelConfig(' +
    'VoxNexus := %s, ' +
    'NumThreads := %d, ' +
    'Provider := %s, ' +
    'Debug := %s' +
    ')',
    [Self.VoxNexus.ToString, Self.NumThreads, Self.Provider,
     Self.Debug.ToString
    ]);
end;

class operator TSherpaOnnxOfflineMachineTranslationModelConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineMachineTranslationModelConfig);
begin
  Dest.NumThreads := 1;
  Dest.Provider := 'cpu';
  Dest.Debug := False;
end;

function TSherpaOnnxOfflineMachineTranslationConfig.ToString: AnsiString;
begin
  Result := Format('TSherpaOnnxOfflineMachineTranslationConfig(' +
    'Model := %s, ' +
    'SourceLanguage := %s, ' +
    'TargetLanguage := %s, ' +
    'MaxSourceTokens := %d, ' +
    'MaxNewTokens := %d, ' +
    'SplitText := %d' +
    ')',
    [Self.Model.ToString, Self.SourceLanguage, Self.TargetLanguage,
     Self.MaxSourceTokens, Self.MaxNewTokens, Self.SplitText
    ]);
end;

class operator TSherpaOnnxOfflineMachineTranslationConfig.Initialize({$IFDEF FPC}var{$ELSE}out{$ENDIF} Dest: TSherpaOnnxOfflineMachineTranslationConfig);
begin
  Dest.Model.NumThreads := 1;
  Dest.Model.Provider := 'cpu';
  Dest.Model.Debug := False;
  Dest.SourceLanguage := '';
  Dest.TargetLanguage := '';
  { The C API applies the same values when a limit is zero. }
  Dest.MaxSourceTokens := 64;
  Dest.MaxNewTokens := 128;
  Dest.SplitText := 1;
end;

function ConvertOfflineMachineTranslationConfig(
  Config: TSherpaOnnxOfflineMachineTranslationConfig): SherpaOnnxOfflineMachineTranslationConfig;
begin
  Result.Model.VoxNexus.Encoder := PAnsiChar(Config.Model.VoxNexus.Encoder);
  Result.Model.VoxNexus.Decoder := PAnsiChar(Config.Model.VoxNexus.Decoder);
  Result.Model.VoxNexus.Tokenizer := PAnsiChar(Config.Model.VoxNexus.Tokenizer);
  Result.Model.NumThreads := Config.Model.NumThreads;
  Result.Model.Provider := PAnsiChar(Config.Model.Provider);
  Result.Model.Debug := Ord(Config.Model.Debug);
  Result.SourceLanguage := PAnsiChar(Config.SourceLanguage);
  Result.TargetLanguage := PAnsiChar(Config.TargetLanguage);
  Result.MaxSourceTokens := Config.MaxSourceTokens;
  Result.MaxNewTokens := Config.MaxNewTokens;
  Result.SplitText := Config.SplitText;
end;

{ Copies one chunk out of the native result. Every pointer inside the native
  chunk is owned by the result, and the C API keeps them only for the duration
  of a callback, so all of them are copied here. }
function ExtractTranslationChunk(
  Chunk: PSherpaOnnxOfflineTranslationChunkResult): TSherpaOnnxOfflineTranslationChunkResult;
var
  I: Integer;
begin
  Result.SourceBegin := 0;
  Result.SourceEnd := 0;
  Result.SourceText := '';
  Result.Text := '';
  Result.TokenIds := nil;
  Result.InputTokens := 0;
  Result.GeneratedTokens := 0;
  Result.FinishReason := '';

  if Chunk = nil then
    begin
      Exit
    end;

  Result.SourceBegin := Chunk^.SourceBegin;
  Result.SourceEnd := Chunk^.SourceEnd;
  Result.SourceText := Chunk^.SourceText;
  Result.Text := Chunk^.Text;
  Result.InputTokens := Chunk^.InputTokens;
  Result.GeneratedTokens := Chunk^.GeneratedTokens;
  Result.FinishReason := Chunk^.FinishReason;

  SetLength(Result.TokenIds, Chunk^.NumTokenIds);
  for I := 0 to Chunk^.NumTokenIds - 1 do
    begin
      Result.TokenIds[I] := Chunk^.TokenIds[I];
    end;
end;

{ The C API stops when the callback returns zero and continues on any other
  value, so True has to reach it as a nonzero integer.

  The callback and its argument travel as the user_data of a single call,
  which the C API passes back unchanged to every chunk of that call. One
  record per call keeps them apart, so a callback that starts another
  translation cannot redirect the chunks of the call it belongs to. }
type
  _OfflineMachineTranslationCallbackContext = record
    Callback: TSherpaOnnxOfflineMachineTranslationCallback;
    Arg: Pointer;
  end;
  POfflineMachineTranslationCallbackContext = ^_OfflineMachineTranslationCallbackContext;

function _OfflineMachineTranslationCallbackWrapper(
  Chunk: PSherpaOnnxOfflineTranslationChunkResult; Progress: cfloat;
  UserData: Pointer): cint32; cdecl;
var
  Context: POfflineMachineTranslationCallbackContext;
  Callback: TSherpaOnnxOfflineMachineTranslationCallback;
  Arg: Pointer;
begin
  Callback := nil;
  Arg := nil;

  Context := POfflineMachineTranslationCallbackContext(UserData);
  if Context <> nil then
    begin
      Callback := Context^.Callback;
      Arg := Context^.Arg
    end;

  if not Assigned(Callback) then
    begin
      { No callback was registered for this call, so keep translating. }
      Result := 1;
      Exit
    end;

  if Callback(ExtractTranslationChunk(Chunk), Progress, Arg) then
    begin
      Result := 1
    end
  else
    begin
      Result := 0
    end;
end;

constructor TSherpaOnnxOfflineMachineTranslation.Create(
  Config: TSherpaOnnxOfflineMachineTranslationConfig);
var
  C: SherpaOnnxOfflineMachineTranslationConfig;
begin
  C := ConvertOfflineMachineTranslationConfig(Config);
  Self.Handle := SherpaOnnxCreateOfflineMachineTranslation(@C);
  Self._Config := Config;
end;

destructor TSherpaOnnxOfflineMachineTranslation.Destroy;
begin
  SherpaOnnxDestroyOfflineMachineTranslation(Self.Handle);
  Self.Handle := nil;
end;

function TSherpaOnnxOfflineMachineTranslation.CreateStream: TSherpaOnnxOfflineTextStream;
var
  Stream: Pointer;
begin
  Stream := SherpaOnnxOfflineMachineTranslationCreateStream(Self.Handle);
  Result := TSherpaOnnxOfflineTextStream.Create(Stream);
end;

procedure TSherpaOnnxOfflineMachineTranslation.Translate(
  Stream: TSherpaOnnxOfflineTextStream);
begin
  SherpaOnnxOfflineMachineTranslationTranslateStream(Self.Handle, Stream.Handle,
    nil, nil);
end;

procedure TSherpaOnnxOfflineMachineTranslation.Translate(
  Stream: TSherpaOnnxOfflineTextStream;
  Callback: TSherpaOnnxOfflineMachineTranslationCallback; Arg: Pointer);
var
  Context: _OfflineMachineTranslationCallbackContext;
begin
  if Assigned(Callback) then
    begin
      Context.Callback := Callback;
      Context.Arg := Arg;
      SherpaOnnxOfflineMachineTranslationTranslateStream(Self.Handle,
        Stream.Handle, @_OfflineMachineTranslationCallbackWrapper, @Context)
    end
  else
    begin
      SherpaOnnxOfflineMachineTranslationTranslateStream(Self.Handle,
        Stream.Handle, nil, nil)
    end;
end;

function TSherpaOnnxOfflineMachineTranslation.GetResult(
  Stream: TSherpaOnnxOfflineTextStream): TSherpaOnnxOfflineTranslationResult;
var
  R: PSherpaOnnxOfflineTranslationResult;
  Chunks: PSherpaOnnxOfflineTranslationChunkResult;
  I: Integer;
begin
  Result.Text := '';
  Result.SourceLanguage := '';
  Result.TargetLanguage := '';
  Result.Chunks := nil;
  Result.InputTokens := 0;
  Result.GeneratedTokens := 0;
  Result.Complete := False;
  Result.Cancelled := False;
  Result.Error := '';

  R := SherpaOnnxOfflineMachineTranslationGetResult(Stream.Handle);
  if R = nil then
    begin
      Exit
    end;

  { Copy everything before the native result is destroyed }
  Result.Text := R^.Text;
  Result.SourceLanguage := R^.SourceLanguage;
  Result.TargetLanguage := R^.TargetLanguage;
  Result.InputTokens := R^.InputTokens;
  Result.GeneratedTokens := R^.GeneratedTokens;
  Result.Complete := R^.Complete <> 0;
  Result.Cancelled := R^.Cancelled <> 0;
  Result.Error := R^.Error;

  SetLength(Result.Chunks, R^.NumChunks);
  Chunks := R^.Chunks;
  for I := 0 to R^.NumChunks - 1 do
    begin
      Result.Chunks[I] := ExtractTranslationChunk(@Chunks[I]);
    end;

  SherpaOnnxOfflineMachineTranslationDestroyResult(R);
end;

function TSherpaOnnxOfflineMachineTranslation.GetResultAsJson(
  Stream: TSherpaOnnxOfflineTextStream): AnsiString;
var
  P: PAnsiChar;
begin
  Result := '';

  P := SherpaOnnxOfflineMachineTranslationGetResultAsJson(Stream.Handle);
  if P = nil then
    begin
      Exit
    end;

  Result := P;
  SherpaOnnxOfflineMachineTranslationFreeText(P);
end;

constructor TSherpaOnnxOfflineTextStream.Create(P: Pointer);
begin
  Self.Handle := P;
end;

destructor TSherpaOnnxOfflineTextStream.Destroy;
begin
  SherpaOnnxOfflineMachineTranslationDestroyStream(Self.Handle);
  Self.Handle := nil;
end;

procedure TSherpaOnnxOfflineTextStream.SetSourceText(const Text: AnsiString);
begin
  SherpaOnnxOfflineTextStreamSetSourceText(Self.Handle, PAnsiChar(Text));
end;

procedure TSherpaOnnxOfflineTextStream.SetOption(const Key: AnsiString;
  const Value: AnsiString);
begin
  SherpaOnnxOfflineTextStreamSetOption(Self.Handle, PAnsiChar(Key),
    PAnsiChar(Value));
end;

function TSherpaOnnxOfflineTextStream.HasOption(const Key: AnsiString): Boolean;
begin
  Result := SherpaOnnxOfflineTextStreamHasOption(Self.Handle, PAnsiChar(Key)) <> 0;
end;

function TSherpaOnnxOfflineTextStream.GetOption(const Key: AnsiString): AnsiString;
begin
  Result := SherpaOnnxOfflineTextStreamGetOption(Self.Handle, PAnsiChar(Key));
end;

initialization
  { Match the C API's default behavior. PocketTTS can raise FP overflow flags
    during native inference on some platforms, and Free Pascal would otherwise
    surface them as EOverflow.
    See also https://github.com/k2-fsa/sherpa-onnx/pull/3351
  }
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow,
    exUnderflow, exPrecision]);

end.
