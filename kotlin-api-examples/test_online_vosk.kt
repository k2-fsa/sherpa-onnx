package com.k2fsa.sherpa.onnx

// Download and extract the exported Vosk ONNX model:
// https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
fun main() {
    val modelDir = "./vosk-model-small-en-us-0.15-onnx-int8"
    val config = OnlineRecognizerConfig(
        modelConfig = OnlineModelConfig(
            kaldi = KaldiModelConfig(modelDir = modelDir),
            numThreads = 1,
        ),
        enableEndpoint = false,
    )
    val recognizer = OnlineRecognizer(config = config)
    val waveFilename = "$modelDir/test_wavs/en.wav"
    // Exclude model loading; time one pass including audio loading and decoding.
    val startTime = System.nanoTime()
    val waveData = WaveReader.readWaveFromFile(waveFilename)
    val stream = recognizer.createStream()
    // Simulate streaming with 0.2-second chunks at the input sample rate.
    val chunkSize = maxOf(1, (waveData.sampleRate * 0.2).toInt())
    for (offset in waveData.samples.indices step chunkSize) {
        val chunk = waveData.samples.copyOfRange(
            offset, minOf(offset + chunkSize, waveData.samples.size),
        )
        stream.acceptWaveform(chunk, sampleRate = waveData.sampleRate)
        while (recognizer.isReady(stream)) {
            recognizer.decode(stream)
        }
        println(recognizer.getResult(stream).text)
    }

    // Flush the final chunk without artificial silence padding.
    stream.inputFinished()
    while (recognizer.isReady(stream)) {
        recognizer.decode(stream)
    }

    val elapsedSeconds = (System.nanoTime() - startTime) / 1e9
    val audioDuration = waveData.samples.size.toDouble() / waveData.sampleRate
    val rtf = elapsedSeconds / audioDuration

    println("filename: $waveFilename")
    println("result: ${recognizer.getResult(stream).text}")
    println("Audio duration: %.3f s".format(audioDuration))
    println("Elapsed seconds: %.3f s".format(elapsedSeconds))
    println("Real time factor (RTF): %.3f / %.3f = %.3f".format(
        elapsedSeconds, audioDuration, rtf,
    ))
    stream.release()
    recognizer.release()
}
