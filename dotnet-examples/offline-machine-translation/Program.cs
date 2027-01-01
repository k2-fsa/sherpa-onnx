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

using System.Diagnostics;
using SherpaOnnx;

class OfflineMachineTranslationDemo
{
    static int Main()
    {
        var config = new OfflineMachineTranslationConfig();
        config.Model.VoxNexus.Encoder = "./sherpa-onnx-voxnexus-mt-0.6b-int4/encoder.onnx";
        config.Model.VoxNexus.Decoder = "./sherpa-onnx-voxnexus-mt-0.6b-int4/decoder.onnx";
        config.Model.VoxNexus.Tokenizer = "./sherpa-onnx-voxnexus-mt-0.6b-int4/tokenizer.json";
        config.Model.NumThreads = 1;
        config.Model.Provider = "cpu";
        config.SourceLanguage = "en";
        config.TargetLanguage = "zh";

        using var translator = new OfflineMachineTranslation(config);
        using var stream = translator.CreateStream();
        stream.SetSourceText("Good morning! The library opens at nine, and the garden is quiet today.");

        var timer = Stopwatch.StartNew();
        translator.TranslateStream(stream, (chunk, progress) =>
        {
            Console.WriteLine($"Progress: {progress:P0}");
            Console.WriteLine($"Source: {chunk.SourceText}");
            Console.WriteLine($"Target: {chunk.Text}");
            return true;
        });
        timer.Stop();

        var result = stream.Result;
        Console.WriteLine($"Translation: {result.Text}");
        Console.WriteLine($"Input tokens: {result.InputTokens}, generated tokens: {result.GeneratedTokens}");
        Console.WriteLine($"Complete: {result.Complete}, elapsed: {timer.Elapsed.TotalSeconds:F2}s");

        return result.Complete ? 0 : 1;
    }
}
