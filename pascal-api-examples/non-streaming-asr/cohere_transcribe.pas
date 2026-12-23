{ Copyright (c)  2026  Xiaomi Corporation }

{
This example decodes an audio file with Cohere Transcribe v2 Nano.
From non-streaming-asr, run ./run-cohere-transcribe.sh to download the model,
build, and run this example.

Model documentation:
https://k2-fsa.github.io/sherpa/onnx/cohere_transcribe/index.html

v2 supports explicit language codes or 'auto' for language detection, and
transcript modes 'verbatim' (default) and 'clean'. v1 requires an explicit
language code and does not support transcript modes. UsePunct and UseItn
are supported only by v1; do not set them for v2.
}

program cohere_transcribe;

{$mode objfpc}

uses
  sherpa_onnx,
  DateUtils,
  SysUtils;

var
  Wave: TSherpaOnnxWave;
  WaveFilename: AnsiString;

  Config: TSherpaOnnxOfflineRecognizerConfig;
  Recognizer: TSherpaOnnxOfflineRecognizer;
  Stream: TSherpaOnnxOfflineStream;
  RecognitionResult: TSherpaOnnxOfflineRecognizerResult;

  Start: TDateTime;
  Stop: TDateTime;

  Elapsed: Single;
  Duration: Single;
  RealTimeFactor: Single;
begin
  Initialize(Config);

  Config.ModelConfig.CohereTranscribe.Encoder := './sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-encoder.int8.onnx';
  Config.ModelConfig.CohereTranscribe.Decoder := './sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-decoder.int8.onnx';
  Config.ModelConfig.Tokens := './sherpa-onnx-cohere-transcribe-2.0-nano-int8/tokens.txt';
  Config.ModelConfig.Provider := 'cpu';
  Config.ModelConfig.NumThreads := 1;
  Config.ModelConfig.Debug := True;

  WaveFilename := './sherpa-onnx-cohere-transcribe-2.0-nano-int8/test_wavs/en_us-1671__row_000110.wav';

  Wave := SherpaOnnxReadWave(WaveFilename);

  Recognizer := TSherpaOnnxOfflineRecognizer.Create(Config);
  Stream := Recognizer.CreateStream();
  Stream.SetOption('language', 'en');
  { For v2, replace 'en' above with 'auto' to detect the spoken language.
    v1 requires an explicit language code such as 'en' or 'zh'. }
  // Stream.SetOption('language', 'auto');

  { For v2, uncomment this line to remove fillers and repetitions.
    The default mode is 'verbatim', preserving fillers and repetitions. }
  // Stream.SetOption('transcript_mode', 'clean');

  Start := Now;

  Stream.AcceptWaveform(Wave.Samples, Wave.SampleRate);
  Recognizer.Decode(Stream);

  RecognitionResult := Recognizer.GetResult(Stream);

  Stop := Now;

  Elapsed := MilliSecondsBetween(Stop, Start) / 1000;
  Duration := Length(Wave.Samples) / Wave.SampleRate;
  RealTimeFactor := Elapsed / Duration;

  WriteLn(RecognitionResult.ToString);
  WriteLn(Format('NumThreads %d', [Config.ModelConfig.NumThreads]));
  WriteLn(Format('Elapsed %.3f s', [Elapsed]));
  WriteLn(Format('Wave duration %.3f s', [Duration]));
  WriteLn(Format('RTF = %.3f/%.3f = %.3f', [Elapsed, Duration, RealTimeFactor]));

  FreeAndNil(Stream);
  FreeAndNil(Recognizer);
end.
