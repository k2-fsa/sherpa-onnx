{ Copyright (c)  2026  Xiaomi Corporation }

program vosk;

{$mode objfpc}

uses
  sherpa_onnx,
  DateUtils,
  SysUtils;

var
  Config: TSherpaOnnxOnlineRecognizerConfig;
  Recognizer: TSherpaOnnxOnlineRecognizer;
  Stream: TSherpaOnnxOnlineStream;
  RecognitionResult: TSherpaOnnxOnlineRecognizerResult;
  Wave: TSherpaOnnxWave;
  Start: TDateTime;
  Elapsed: Double;
  Duration: Double;
  Chunk: array of Single;
  ChunkSize: Integer;
  Offset: Integer;
  N: Integer;
  LastText: AnsiString;
begin
  Initialize(Config);
  Config.ModelConfig.Kaldi.ModelDir := './vosk-model-small-en-us-0.15-onnx-int8';
  Config.ModelConfig.NumThreads := 1;

  Wave := SherpaOnnxReadWave('./vosk-model-small-en-us-0.15-onnx-int8/test_wavs/en.wav');
  Recognizer := TSherpaOnnxOnlineRecognizer.Create(Config);
  Stream := Recognizer.CreateStream();
  Start := Now;

  {Simulate streaming with 0.1-second chunks, including the last partial chunk.}
  ChunkSize := Wave.SampleRate div 10;
  Offset := 0;
  LastText := '';
  while Offset < Length(Wave.Samples) do
  begin
    N := ChunkSize;
    if N > Length(Wave.Samples) - Offset then
      N := Length(Wave.Samples) - Offset;
    Chunk := Copy(Wave.Samples, Offset, N);
    Stream.AcceptWaveform(Chunk, Wave.SampleRate);
    while Recognizer.IsReady(Stream) do
      Recognizer.Decode(Stream);
    RecognitionResult := Recognizer.GetResult(Stream);
    if (RecognitionResult.Text <> '') and (RecognitionResult.Text <> LastText) then
    begin
      WriteLn(RecognitionResult.Text);
      LastText := RecognitionResult.Text;
    end;
    Inc(Offset, N);
  end;

  Stream.InputFinished();
  while Recognizer.IsReady(Stream) do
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
