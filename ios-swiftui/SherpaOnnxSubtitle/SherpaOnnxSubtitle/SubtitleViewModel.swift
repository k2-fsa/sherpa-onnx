//
//  SubtitleViewModel.swift
//  SherpaOnnxSubtitle
//
//  Created by knight on 2023/9/23.
//

#if canImport(SherpaOnnx)
import SherpaOnnx
#elseif canImport(SherpaOnnxShared)
import SherpaOnnxShared
#else
#error("SherpaOnnx module not found. Please check your SPM dependency configuration.")
#endif
import SherpaOnnxC
import AVFoundation
import PhotosUI
import SwiftUI

enum LoadState {
    case initial
    case loading
    case loaded(Audio)
    case done
    case failed
}

class SubtitleViewModel: ObservableObject {
    var modelType = "whisper"
    let sampleRate = 16000

    var modelConfig: SherpaOnnxOfflineModelConfig?
    // modelType = "paraformer"

    var recognizer: SherpaOnnxOfflineRecognizer?

    var vad: SherpaOnnxVoiceActivityDetectorWrapper?

    @Published var loadState: LoadState = .initial

    @Published var selectedItem: PhotosPickerItem? = nil

    @Published var importNow: Bool = false {
        didSet {
            loadState = .loading
        }
    }

    @Published var exportNow: Bool = false

    var srtName: String = "unknown.srt"
    var content: String = ""

    var srtDocument: Document {
        let content = content.data(using: .utf8)
        return Document(data: content)
    }

    var hasAudio: Bool {
        return selectedItem != nil
    }

    init() {
        if modelType == "whisper" {
            // for English
            self.modelConfig = getNonStreamingWhisperTinyEn()
        } else if modelType == "paraformer" {
            // for Chinese
            self.modelConfig = getNonStreamingZhParaformer20230914()
        } else {
            print("Please specify a supported modelType \(modelType)")
            return
        }

        let featConfig = sherpaOnnxFeatureConfig(
            sampleRate: sampleRate,
            featureDim: 80
        )

        guard let modelConfig else {
            return
        }

        var config = sherpaOnnxOfflineRecognizerConfig(
            featConfig: featConfig,
            modelConfig: modelConfig
        )

        recognizer = SherpaOnnxOfflineRecognizer(config: &config)

        let sileroVadConfig = sherpaOnnxSileroVadModelConfig(
            model: getResource("silero_vad", "onnx")
        )

        var vadModelConfig = sherpaOnnxVadModelConfig(sileroVad: sileroVadConfig)
        vad = SherpaOnnxVoiceActivityDetectorWrapper(
            config: &vadModelConfig, buffer_size_in_seconds: 120
        )
    }

    func restoreState() {
        loadState = .initial
    }

    func generateSRT(from file: URL) {
        print("gen srt from: \(file)")
        content = ""

        // restore state
        defer {
            loadState = .done
        }
        guard let recognizer else {
            return
        }
        guard let vad else {
            return
        }

        do {
            let audioFile = try AVAudioFile(forReading: file)
            let audioFormat = audioFile.processingFormat
            assert(audioFormat.sampleRate == Double(sampleRate))
            assert(audioFormat.channelCount == 1)
            assert(audioFormat.commonFormat == AVAudioCommonFormat.pcmFormatFloat32)

            let audioFrameCount = UInt32(audioFile.length)
            let audioFileBuffer = AVAudioPCMBuffer(pcmFormat: audioFormat, frameCapacity: audioFrameCount)

            try audioFile.read(into: audioFileBuffer!)
            guard let array = audioFileBuffer?.array() else {
                return
            }

            let vadStream = vad.createStream()
            let chunkSize = max(1, Int(audioFormat.sampleRate * 0.2))
            let vadSampleRate = vad.sampleRate()

            var segments: [SpeechSegment] = []

            func drainSegments() {
                while !vad.isEmpty(stream: vadStream) {
                    let s = vad.front(stream: vadStream)
                    vad.pop(stream: vadStream)
                    let result = recognizer.decode(samples: s.samples, sampleRate: vadSampleRate)

                    segments.append(
                        SpeechSegment(
                            start: Double(s.start) / Double(vadSampleRate),
                            duration: Double(s.samples.count) / Double(vadSampleRate),
                            text: result.text
                        ))

                    print(segments.last!)
                }
            }

            for offset in stride(from: 0, to: array.count, by: chunkSize) {
                let end = min(offset + chunkSize, array.count)
                vadStream.acceptWaveform(
                    samples: [Float](array[offset ..< end]), sampleRate: Int(audioFormat.sampleRate)
                )

                while vad.isReady(stream: vadStream) {
                    vad.process(stream: vadStream)
                    if vad.isSpeechDetected(stream: vadStream) {
                        print("Speech is detected")
                    }
                    drainSegments()
                }
            }

            vad.flush(stream: vadStream)
            while vad.isReady(stream: vadStream) {
                vad.process(stream: vadStream)
                if vad.isSpeechDetected(stream: vadStream) {
                    print("Speech is detected")
                }
                drainSegments()
            }
            drainSegments()

            content = zip(segments.indices, segments).map { index, element in
                "\(index + 1)\n\(element)"
            }.joined(separator: "\n\n")
        } catch {
            print("error: \(error.localizedDescription)")
        }
        exportNow = true

        let last = file.lastPathComponent
        srtName = "\(last).srt"
    }
}
