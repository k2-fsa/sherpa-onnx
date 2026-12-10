{ Copyright (c)  2026  Xiaomi Corporation }

program vosk;

{$mode objfpc}

uses
  sherpa_onnx,
  DateUtils,
  SysUtils;

var
  Config: TSherpaOnnxOfflineRecognizerConfig;
  Recognizer: TSherpaOnnxOfflineRecognizer;
  Stream: TSherpaOnnxOfflineStream;
  RecognitionResult: TSherpaOnnxOfflineRecognizerResult;
  Wave: TSherpaOnnxWave;
  Start: TDateTime;
  Elapsed: Double;
  Duration: Double;
begin
  Initialize(Config);
  Config.ModelConfig.Kaldi.ModelDir := './vosk-model-small-en-us-0.15-onnx-int8';
  Config.ModelConfig.NumThreads := 1;

  Wave := SherpaOnnxReadWave('./vosk-model-small-en-us-0.15-onnx-int8/test_wavs/en.wav');
  Recognizer := TSherpaOnnxOfflineRecognizer.Create(Config);
  Stream := Recognizer.CreateStream();
  Start := Now;

  Stream.AcceptWaveform(Wave.Samples, Wave.SampleRate);
  Recognizer.Decode(Stream);

  RecognitionResult := Recognizer.GetResult(Stream);
  Elapsed := MilliSecondsBetween(Now, Start) / 1000;
  Duration := Length(Wave.Samples) / Wave.SampleRate;

  WriteLn(RecognitionResult.Text);
  WriteLn(Format('Elapsed seconds: %.3f', [Elapsed]));
  WriteLn(Format('Audio duration in seconds: %.3f', [Duration]));
  WriteLn(Format('RTF: %.3f/%.3f = %.3f', [Elapsed, Duration, Elapsed / Duration]));

  FreeAndNil(Stream);
  FreeAndNil(Recognizer);
end.
