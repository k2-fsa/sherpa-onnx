{ Copyright (c)  2026  Xiaomi Corporation }

{
This file shows how to use a VAD model together with a non-streaming
ASR model to decode a wave file.

Three VAD models are supported: silero, ten and fire-red.
Two ASR models are supported: whisper and sense-voice.

You can download the model files from
https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
}

program vad_asr;

{$mode objfpc}

uses
  sherpa_onnx,
  SysUtils;

{Return the value that follows Name on the command line,
 or DefaultValue if Name is not given.}
function GetOption(const Name: AnsiString;
  const DefaultValue: AnsiString = ''): AnsiString;
var
  I: Integer;
begin
  Result := DefaultValue;
  I := 1;
  while I < ParamCount do
    begin
      if ParamStr(I) = Name then
        begin
          Result := ParamStr(I + 1);
          Exit;
        end;

      Inc(I);
    end;
end;

function CreateVad(const VadType, VadModel: AnsiString): TSherpaOnnxVoiceActivityDetector;
var
  Config: TSherpaOnnxVadModelConfig;
begin
  Initialize(Config);

  Config.NumThreads := 1;
  Config.Debug := False;
  Config.Provider := 'cpu';

  if VadType = 'silero' then
    begin
      Config.SileroVad.Model := VadModel;
      Config.SileroVad.Threshold := 0.5;
      Config.SileroVad.MinSpeechDuration := 0.25;
      Config.SileroVad.MinSilenceDuration := 0.5;
      Config.SileroVad.WindowSize := 512;
      Config.SileroVad.MaxSpeechDuration := 5.0;
    end
  else if VadType = 'ten' then
    begin
      Config.TenVad.Model := VadModel;
      Config.TenVad.Threshold := 0.5;
      Config.TenVad.MinSpeechDuration := 0.25;
      Config.TenVad.MinSilenceDuration := 0.5;
      Config.TenVad.WindowSize := 256;
      Config.TenVad.MaxSpeechDuration := 5.0;
    end
  else if VadType = 'fire-red' then
    begin
      Config.FireRedVad.Model := VadModel;
      Config.FireRedVad.Threshold := 0.5;
      Config.FireRedVad.MinSpeechDuration := 0.25;
      Config.FireRedVad.MinSilenceDuration := 0.25;
      Config.FireRedVad.MaxSpeechDuration := 20.0;
    end
  else
    raise Exception.CreateFmt('Unknown VAD: %s. Use silero, ten, or fire-red',
      [VadType]);

  Result := TSherpaOnnxVoiceActivityDetector.Create(Config, 30);
end;

function CreateRecognizer(const AsrType, Encoder, Decoder,
  Model, Tokens: AnsiString): TSherpaOnnxOfflineRecognizer;
var
  Config: TSherpaOnnxOfflineRecognizerConfig;
begin
  Initialize(Config);

  Config.ModelConfig.Tokens := Tokens;
  Config.ModelConfig.Provider := 'cpu';
  Config.ModelConfig.NumThreads := 1;
  Config.ModelConfig.Debug := False;

  if AsrType = 'whisper' then
    begin
      Config.ModelConfig.Whisper.Encoder := Encoder;
      Config.ModelConfig.Whisper.Decoder := Decoder;
    end
  else if AsrType = 'sense-voice' then
    begin
      Config.ModelConfig.SenseVoice.Model := Model;
      Config.ModelConfig.SenseVoice.Language := 'auto';
      Config.ModelConfig.SenseVoice.UseItn := False;
    end
  else
    raise Exception.CreateFmt('Unknown ASR: %s. Use whisper or sense-voice',
      [AsrType]);

  Result := TSherpaOnnxOfflineRecognizer.Create(Config);
end;

var
  Input: AnsiString;
  VadType: AnsiString;
  VadModel: AnsiString;
  AsrType: AnsiString;
  Encoder: AnsiString;
  Decoder: AnsiString;
  Model: AnsiString;
  Tokens: AnsiString;

  Wave: TSherpaOnnxWave;

  Recognizer: TSherpaOnnxOfflineRecognizer;
  Vad: TSherpaOnnxVoiceActivityDetector;

  SampleRate: Integer;
  Offset: Integer;
  ChunkSize: Integer;
  SpeechSegment: TSherpaOnnxSpeechSegment;

  Start: Double;
  Duration: Double;

  Stream: TSherpaOnnxOfflineStream;
  RecognitionResult: TSherpaOnnxOfflineRecognizerResult;
begin
  Input := GetOption('--input');
  VadType := GetOption('--vad', 'silero');
  VadModel := GetOption('--vad-model');
  AsrType := GetOption('--asr');
  Encoder := GetOption('--encoder');
  Decoder := GetOption('--decoder');
  Model := GetOption('--model');
  Tokens := GetOption('--tokens');

  if (Input = '') or (VadModel = '') or (AsrType = '') or (Tokens = '') then
    begin
      WriteLn('Usage: ', ParamStr(0), ' --input ./Obama.wav \\');
      WriteLn('         --vad silero|ten|fire-red --vad-model ./silero_vad.onnx \\');
      WriteLn('         --asr whisper|sense-voice \\');
      WriteLn('         --encoder ./tiny.en-encoder.int8.onnx \\');
      WriteLn('         --decoder ./tiny.en-decoder.int8.onnx \\');
      WriteLn('         --model ./model.int8.onnx --tokens ./tokens.txt');
      Exit;
    end;

  WriteLn(Format('VAD: %s (%s), ASR: %s', [VadType, VadModel, AsrType]));

  Vad := CreateVad(VadType, VadModel);
  Recognizer := CreateRecognizer(AsrType, Encoder, Decoder, Model, Tokens);

  SampleRate := 16000; {Please don't change it unless you know the details}

  Wave := SherpaOnnxReadWave(Input);
  if Wave.SampleRate <> SampleRate then
    begin
      WriteLn(Format('Expected sample rate: %d. Given: %d',
        [SampleRate, Wave.SampleRate]));

      Exit;
    end;

  {The VAD buffers whatever we feed it, so the chunk size is up to us.}
  ChunkSize := 1600;
  Offset := 0;
  while Offset + ChunkSize <= Length(Wave.Samples) do
    begin
      Vad.AcceptWaveform(Wave.Samples, Offset, ChunkSize);
      Inc(Offset, ChunkSize);

      while not Vad.IsEmpty do
        begin
          SpeechSegment := Vad.Front();
          Vad.Pop();
          Stream := Recognizer.CreateStream();

          Stream.AcceptWaveform(SpeechSegment.Samples, Wave.SampleRate);
          Recognizer.Decode(Stream);
          RecognitionResult := Recognizer.GetResult(Stream);

          Start := SpeechSegment.Start / Wave.SampleRate;
          Duration := Length(SpeechSegment.Samples) / Wave.SampleRate;
          WriteLn(Format('%.3f -- %.3f %s',
            [Start, Start + Duration, RecognitionResult.Text]));

          FreeAndNil(Stream);
        end;
    end;

  Vad.Flush;

  while not Vad.IsEmpty do
    begin
      SpeechSegment := Vad.Front();
      Vad.Pop();
      Stream := Recognizer.CreateStream();

      Stream.AcceptWaveform(SpeechSegment.Samples, Wave.SampleRate);
      Recognizer.Decode(Stream);
      RecognitionResult := Recognizer.GetResult(Stream);

      Start := SpeechSegment.Start / Wave.SampleRate;
      Duration := Length(SpeechSegment.Samples) / Wave.SampleRate;
      WriteLn(Format('%.3f -- %.3f %s',
        [Start, Start + Duration, RecognitionResult.Text]));

      FreeAndNil(Stream);
    end;

  FreeAndNil(Recognizer);
  FreeAndNil(Vad);
end.
