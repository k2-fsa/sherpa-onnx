{ Copyright (c)  2026  Xiaomi Corporation }
{
This file shows how to use the offline machine translation API of sherpa-onnx
with the VoxNexus MT 0.6B model. It translates one English text into several
target languages with a single translator and a single reused stream, prints
every decoded source chunk from the progress callback, and then prints the
combined translation, the completion status, and token and timing information.

Model download: https://github.com/k2-fsa/sherpa-onnx/releases/tag/mt-models

License: the model weights are not covered by sherpa-onnx's Apache-2.0 license.
They are governed by the VoxNexus MT Community License 1.0
(https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B/blob/main/LICENSE) and
Google's Gemma Terms of Use (https://ai.google.dev/gemma/terms). Read the
LICENSE, GEMMA_TERMS, and NOTICE files included in the model package before you
use or redistribute the model. Keep the extracted files together, because the
encoder and decoder read shared_weights.data from the directory that holds them.
}
program main;

{$mode delphi}

uses
  sherpa_onnx,
  SysUtils,
  DateUtils;

const
  ModelDir = './sherpa-onnx-voxnexus-mt-0.6b-int4';

var
  Text: AnsiString;

  Config: TSherpaOnnxOfflineMachineTranslationConfig;
  Translator: TSherpaOnnxOfflineMachineTranslation;
  Stream: TSherpaOnnxOfflineTextStream;
  Translation: TSherpaOnnxOfflineTranslationResult;
  TargetLanguages: array of AnsiString;
  TargetLanguage: AnsiString;
  Start: TDateTime;
  Json: AnsiString;

function OnChunk(const Chunk: TSherpaOnnxOfflineTranslationChunkResult;
  Progress: Single; Arg: Pointer): Boolean; cdecl;
begin
  WriteLn(Format('Chunk %.0f%% [%d:%d]',
    [Progress * 100, Chunk.SourceBegin, Chunk.SourceEnd]));
  WriteLn('Source: ', Chunk.SourceText);
  WriteLn('Target: ', Chunk.Text);
  WriteLn(Format('Finish reason: %s, token IDs: %d',
    [Chunk.FinishReason, Length(Chunk.TokenIds)]));

  { True keeps translating. Returning False would stop before the next chunk. }
  Result := True;
end;

function OnFirstChunkThenStop(const Chunk: TSherpaOnnxOfflineTranslationChunkResult;
  Progress: Single; Arg: Pointer): Boolean; cdecl;
begin
  WriteLn(Format('Cancelling after the first chunk at %.0f%%', [Progress * 100]));

  { False stops the translation before the next chunk. }
  Result := False;
end;

function TranslateOne(Translator: TSherpaOnnxOfflineMachineTranslation;
  Stream: TSherpaOnnxOfflineTextStream; const SourceLanguage: AnsiString;
  const TargetLanguage: AnsiString): TSherpaOnnxOfflineTranslationResult;
var
  Start: TDateTime;
  Elapsed: Double;
begin
  WriteLn(Format('===== %s -> %s =====', [SourceLanguage, TargetLanguage]));

  Stream.SetSourceText(Text);

  { The per-request options override the language pair from the config. They
    are how one stream is reused for more than one target language. }
  Stream.SetOption('source_language', SourceLanguage);
  Stream.SetOption('target_language', TargetLanguage);
  if not Stream.HasOption('target_language') then
    begin
      WriteLn('Failed to set the target_language stream option');
      Halt(1);
    end;

  Start := Now;
  Translator.Translate(Stream, @OnChunk, nil);
  Elapsed := MilliSecondsBetween(Start, Now) / 1000.0;

  Result := Translator.GetResult(Stream);

  WriteLn('Source language: ', Result.SourceLanguage);
  WriteLn('Target language: ', Result.TargetLanguage);
  WriteLn('Translation: ', Result.Text);
  WriteLn(Format('Complete: %s, cancelled: %s',
    [BoolToStr(Result.Complete, True), BoolToStr(Result.Cancelled, True)]));
  WriteLn(Format('Input tokens: %d, generated tokens: %d',
    [Result.InputTokens, Result.GeneratedTokens]));
  WriteLn(Format('Translation time: %.3f s', [Elapsed]));
  if Elapsed > 0 then
    begin
      WriteLn(Format('Input/output tokens per second: %.2f / %.2f',
        [Result.InputTokens / Elapsed, Result.GeneratedTokens / Elapsed]));
    end;

  if Result.Error <> '' then
    begin
      WriteLn('Error: ', Result.Error);
      Halt(1);
    end;

  if (not Result.Complete) or Result.Cancelled then
    begin
      WriteLn('Translation did not complete');
      Halt(1);
    end;

  if Trim(Result.Text) = '' then
    begin
      WriteLn('Translation returned empty text');
      Halt(1);
    end;
end;

begin
  Text := 'Most of us take life for granted. We know that one day we must die, ' +
    'but usually we picture that day as far in the future. When we are in ' +
    'buoyant health, death is all but unimaginable. We seldom think of it. ' +
    'The days stretch out in an endless vista. So we go about our petty ' +
    'tasks, hardly aware of our listless attitude toward life.';

  Initialize(Config);

  Config.Model.VoxNexus.Encoder := ModelDir + '/encoder.onnx';
  Config.Model.VoxNexus.Decoder := ModelDir + '/decoder.onnx';
  Config.Model.VoxNexus.Tokenizer := ModelDir + '/tokenizer.json';
  Config.Model.NumThreads := 1;
  Config.Model.Provider := 'cpu';
  Config.SourceLanguage := 'en';
  Config.TargetLanguage := 'zh';

  WriteLn('Loading the machine translation model...');
  Start := Now;
  Translator := TSherpaOnnxOfflineMachineTranslation.Create(Config);
  if Translator.GetHandle = nil then
    begin
      WriteLn('Failed to create the translator. Check the model paths and the language pair.');
      Halt(1);
    end;
  WriteLn(Format('Model loaded in %.3f s', [MilliSecondsBetween(Start, Now) / 1000.0]));

  Stream := Translator.CreateStream;
  if Stream.GetHandle = nil then
    begin
      WriteLn('Failed to create a machine translation stream');
      Halt(1);
    end;

  TargetLanguages := ['zh', 'de'];
  for TargetLanguage in TargetLanguages do
    begin
      Translation := TranslateOne(Translator, Stream, 'en', TargetLanguage);
    end;

  { The result of the last request, as the C API serializes it. }
  Json := Translator.GetResultAsJson(Stream);
  WriteLn('Result as JSON:');
  WriteLn(Json);

  { A callback that returns False has to cancel the translation. Checking it
    here keeps the answer polarity tested instead of assumed: a translator
    that treats True as stop would have cancelled every translation above, and
    one that treats False as continue would report this request as complete. }
  WriteLn('===== en -> zh, cancelled from the callback =====');
  Stream.SetSourceText(Text);
  Stream.SetOption('source_language', 'en');
  Stream.SetOption('target_language', 'zh');
  Translator.Translate(Stream, @OnFirstChunkThenStop, nil);

  Translation := Translator.GetResult(Stream);
  WriteLn(Format('Complete: %s, cancelled: %s, chunks: %d',
    [BoolToStr(Translation.Complete, True),
     BoolToStr(Translation.Cancelled, True),
     Length(Translation.Chunks)]));

  if not Translation.Cancelled then
    begin
      WriteLn('A callback that returned False did not cancel the translation');
      Halt(1);
    end;

  FreeAndNil(Stream);
  FreeAndNil(Translator);

  WriteLn('Done');
end.
