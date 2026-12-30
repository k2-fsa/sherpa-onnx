// SPDX-License-Identifier: Apache-2.0
//
// Download a model from:
// https://github.com/k2-fsa/sherpa-onnx/releases/tag/mt-models
//
// wget https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
// tar xvf sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
//
// Model weights are not covered by sherpa-onnx's Apache-2.0 license.
// They are subject to the VoxNexus MT Community License 1.0
// https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B/blob/main/LICENSE
// and Google's Gemma Terms of Use https://ai.google.dev/gemma/terms
// Read the included LICENSE, GEMMA_TERMS and NOTICE before using or
// redistributing the weights. Evaluation and non-commercial personal,
// academic and research use need no registration; commercial use has
// registration or enterprise licensing requirements.
//
// Run: dotnet run
// Or use dotnet run -- --test to exercise the stream and cancellation APIs.

using System.Diagnostics;
using System.Text;
using System.Text.Json;
using SherpaOnnx;

class OfflineMachineTranslationDemo
{
    static void Check(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }

    static void CheckThrows<T>(Action action, string message) where T : Exception
    {
        try
        {
            action();
        }
        catch (T)
        {
            return;
        }
        throw new InvalidOperationException(message);
    }

    static void CheckResult(OfflineTranslationResult result, string source)
    {
        Check(result.Complete && !result.Cancelled && result.Error.Length == 0,
            $"Incomplete translation: {result.Error}");
        Check(!string.IsNullOrWhiteSpace(result.Text) && result.Chunks.Length > 0,
            "Translation returned no text or chunks");
        byte[] bytes = Encoding.UTF8.GetBytes(source);
        long inputTokens = 0;
        long generatedTokens = 0;
        foreach (var chunk in result.Chunks)
        {
            Check(chunk.SourceBegin >= 0 && chunk.SourceEnd > chunk.SourceBegin &&
                chunk.SourceEnd <= bytes.Length, "Invalid UTF-8 source offsets");
            Check(chunk.SourceText == Encoding.UTF8.GetString(bytes,
                (int)chunk.SourceBegin, (int)(chunk.SourceEnd - chunk.SourceBegin)),
                "Source chunk does not match its byte offsets");
            Check(chunk.FinishReason == "eos" && chunk.TokenIds.LongLength == chunk.GeneratedTokens,
                "Unexpected chunk finish reason or token count");
            inputTokens += chunk.InputTokens;
            generatedTokens += chunk.GeneratedTokens;
        }
        Check(result.InputTokens == inputTokens && result.GeneratedTokens == generatedTokens,
            "Incorrect total token counts");
    }

    static void Main(string[] args)
    {
        bool test = args.Contains("--test");
        var config = new OfflineMachineTranslationConfig();
        config.Model.VoxNexus.Encoder = "./sherpa-onnx-voxnexus-mt-0.6b-int4/encoder.onnx";
        config.Model.VoxNexus.Decoder = "./sherpa-onnx-voxnexus-mt-0.6b-int4/decoder.onnx";
        config.Model.VoxNexus.Tokenizer = "./sherpa-onnx-voxnexus-mt-0.6b-int4/tokenizer.json";
        config.Model.NumThreads = 2;
        config.Model.Provider = "cpu";
        config.SourceLanguage = "en";
        config.TargetLanguage = "zh";

        using var translator = new OfflineMachineTranslation(config);
        using var stream = translator.CreateStream();
        const string source = "Good morning! The library opens at nine, and the garden is quiet today.";
        stream.SetSourceText(source);
        var callbackChunks = new List<OfflineTranslationChunkResult>();
        var timer = Stopwatch.StartNew();
        translator.TranslateStream(stream, (chunk, progress) =>
        {
            callbackChunks.Add(chunk);
            Console.WriteLine($"Chunk {progress:P0} [{chunk.SourceBegin}:{chunk.SourceEnd}]");
            Console.WriteLine($"Source: {chunk.SourceText}");
            Console.WriteLine($"Target: {chunk.Text}");
            Console.WriteLine($"Input tokens: {chunk.InputTokens}, output tokens: {chunk.GeneratedTokens}, finish: {chunk.FinishReason}");
            return true;
        });
        timer.Stop();
        OfflineTranslationResult result = stream.Result;
        Console.WriteLine($"Languages: {result.SourceLanguage} → {result.TargetLanguage}");
        Console.WriteLine($"Translation: {result.Text}");
        Console.WriteLine($"Complete: {result.Complete}; cancelled: {result.Cancelled}; error: {result.Error}");
        Console.WriteLine($"Input tokens: {result.InputTokens}; output tokens: {result.GeneratedTokens}; elapsed: {timer.Elapsed.TotalSeconds:F2}s");
        CheckResult(result, source);

        if (!test)
        {
            return;
        }

        Check(callbackChunks.Count == result.Chunks.Length, "Unexpected callback count");
        Check(callbackChunks[0].Text == result.Chunks[0].Text &&
            callbackChunks[0].TokenIds.SequenceEqual(result.Chunks[0].TokenIds),
            "Callback snapshot did not survive the native callback");

        using (var json = JsonDocument.Parse(stream.GetResultAsJson()))
        {
            Check(json.RootElement.GetProperty("text").GetString() == result.Text,
                "JSON and structured results disagree");
        }

        Check(!stream.HasOption("target_language") && stream.GetOption("target_language") == "",
            "Unexpected initial stream options");
        stream.SetOption("target_language", "en");
        stream.SetOption("source_language", "zh");
        stream.SetOption("test_utf8", "中文✓");
        Check(stream.GetOption("test_utf8") == "中文✓" && stream.HasOption("test_utf8"),
            "UTF-8 option round trip failed");

        const string chinese = "今天天气不错，我想去图书馆。";
        stream.SetSourceText(chinese);
        Check(stream.Result.Chunks.Length == 0 && stream.Result.Text.Length == 0,
            "Replacing the source did not clear the previous result");
        Check(stream.GetOption("target_language") == "en",
            "Replacing source text did not preserve stream options");
        translator.TranslateStream(stream);
        var secondResult = stream.Result;
        CheckResult(secondResult, chinese);
        Console.WriteLine($"Reused stream translation: {secondResult.Text}");
        Check(result.Text.Length > 0 && callbackChunks[0].SourceText.Length > 0,
            "Original snapshots were invalidated by stream reuse");

        stream.SetOption("source_language", "en");
        stream.SetOption("target_language", "zh");
        stream.SetOption("max_source_tokens", "64");
        stream.SetSourceText(string.Join("\n\n", Enumerable.Repeat(source, 12)));
        int callbacks = 0;
        translator.TranslateStream(stream, (chunk, progress) =>
        {
            ++callbacks;
            CheckThrows<InvalidOperationException>(() => stream.SetSourceText("new text"),
                "Source mutation was allowed during a callback");
            CheckThrows<InvalidOperationException>(() => stream.Dispose(),
                "Stream disposal was allowed during a callback");
            CheckThrows<InvalidOperationException>(() => translator.Dispose(),
                "Translator disposal was allowed during a callback");
            return false;
        });
        var cancelled = stream.Result;
        Check(callbacks == 1 && cancelled.Cancelled && !cancelled.Complete &&
            cancelled.Chunks.Length == 1, "Callback cancellation failed");
        translator.Dispose();
        Check(stream.Result.Cancelled, "Disposing the engine invalidated a live stream");
        CheckThrows<ObjectDisposedException>(() => translator.CreateStream(),
            "A disposed translator created a new stream");
        stream.Dispose();
        stream.Dispose();
        CheckThrows<ObjectDisposedException>(() => stream.SetSourceText(source),
            "A disposed stream accepted source text");
        Console.WriteLine("PASS: UTF-8 options, structured/JSON snapshots, stream reuse, callback cancellation and lifetime guards");
    }
}
