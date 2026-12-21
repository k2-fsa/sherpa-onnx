import {
  circularBufferGet,
  circularBufferHead,
  circularBufferPop,
  circularBufferPush,
  circularBufferReset,
  circularBufferSize,
  createCircularBuffer,
  createVoiceActivityDetector,
  voiceActivityDetectorAcceptWaveform,
  voiceActivityDetectorClear,
  voiceActivityDetectorFlush,
  voiceActivityDetectorFront,
  voiceActivityDetectorIsDetected,
  voiceActivityDetectorIsEmpty,
  voiceActivityDetectorPop,
  voiceActivityDetectorReset,
  voiceActivityDetectorSampleRate,
  voiceActivityDetectorCreateStream,
  voiceActivityDetectorStreamOp,
} from 'libsherpa_onnx.so';

import { OnlineStream } from './StreamingAsr';

export class SileroVadConfig {
  public model: string;
  public threshold: number;
  public minSpeechDuration: number;
  public minSilenceDuration: number;
  public windowSize: number;
  public maxSpeechDuration: number;

  public constructor(model: string, threshold: number, minSpeechDuration: number, minSilenceDuration: number,
    windowSize: number, maxSpeechDuration: number = 20) {
    this.model = model;
    this.threshold = threshold;
    this.minSpeechDuration = minSpeechDuration;
    this.minSilenceDuration = minSilenceDuration;
    this.windowSize = windowSize;
    this.maxSpeechDuration = maxSpeechDuration
  }
}

export class TenVadConfig {
  public model: string;
  public threshold: number;
  public minSpeechDuration: number;
  public minSilenceDuration: number;
  public windowSize: number;
  public maxSpeechDuration: number;

  public constructor(model: string, threshold: number, minSpeechDuration: number, minSilenceDuration: number,
    windowSize: number, maxSpeechDuration: number = 20) {
    this.model = model;
    this.threshold = threshold;
    this.minSpeechDuration = minSpeechDuration;
    this.minSilenceDuration = minSilenceDuration;
    this.windowSize = windowSize;
    this.maxSpeechDuration = maxSpeechDuration
  }
}

export class FireRedVadConfig {
  // The model path must be readable by the application. Use the resource
  // manager argument to Vad when loading models from Harmony resources.
  public model: string;
  public threshold: number;
  public minSpeechDuration: number;
  public minSilenceDuration: number;
  public maxSpeechDuration: number;

  public constructor(model: string, threshold: number, minSpeechDuration: number, minSilenceDuration: number,
    maxSpeechDuration: number = 20) {
    this.model = model;
    this.threshold = threshold;
    this.minSpeechDuration = minSpeechDuration;
    this.minSilenceDuration = minSilenceDuration;
    this.maxSpeechDuration = maxSpeechDuration;
  }
}

export class NomoPvadConfig {
  // Use filesystem paths or paths relative to the supplied resource manager.
  public model: string;
  public speakerEmbedding?: Float32Array;
  public speakerEmbeddingFile?: string;
  public threshold: number = 0.7;
  public minSilenceDuration: number = 0.5;
  public minSpeechDuration: number = 0.25;
  public maxSpeechDuration: number = 20;
  public negThreshold: number = -1;

  public constructor(model: string, speakerEmbedding?: Float32Array, speakerEmbeddingFile?: string) {
    this.model = model;
    this.speakerEmbedding = speakerEmbedding;
    this.speakerEmbeddingFile = speakerEmbeddingFile;
  }
}

export class VadConfig {
  public sileroVad: SileroVadConfig;
  public tenVad: TenVadConfig;
  public fireRedVad?: FireRedVadConfig;
  public nomoPvad?: NomoPvadConfig;
  public sampleRate: number;
  public debug: boolean;
  public numThreads: number;
  public provider: string = 'cpu';

  public constructor(sileroVad: SileroVadConfig, tenVad: TenVadConfig, sampleRate: number, debug: boolean,
    numThreads: number, provider: string = 'cpu', fireRedVad?: FireRedVadConfig, nomoPvad?: NomoPvadConfig) {
    this.sileroVad = sileroVad;
    this.tenVad = tenVad;
    this.fireRedVad = fireRedVad;
    this.nomoPvad = nomoPvad;
    this.sampleRate = sampleRate;
    this.debug = debug;
    this.numThreads = numThreads;
    this.provider = provider;
  }
}

export class CircularBuffer {
  private handle: object;

  constructor(capacity: number) {
    this.handle = createCircularBuffer(capacity);
  }

  // samples is a float32 array
  push(samples: Float32Array) {
    circularBufferPush(this.handle, samples);
  }

  // return a float32 array
  get(startIndex: number, n: number, enableExternalBuffer: boolean = true): Float32Array {
    return circularBufferGet(this.handle, startIndex, n, enableExternalBuffer);
  }

  pop(n: number) {
    circularBufferPop(this.handle, n);
  }

  size(): number {
    return circularBufferSize(this.handle);
  }

  head(): number {
    return circularBufferHead(this.handle);
  }

  reset() {
    circularBufferReset(this.handle);
  }
}

export interface SpeechSegment {
  samples: Float32Array;
  start: number;
}

export class Vad {
  public config: VadConfig;
  private handle: object;

  constructor(config: VadConfig, bufferSizeInSeconds: number = 60, mgr?: object) {
    this.handle = createVoiceActivityDetector(config, bufferSizeInSeconds, mgr);
    this.config = config;
  }

  sampleRate(): number {
    return voiceActivityDetectorSampleRate(this.handle);
  }

  createStream(): OnlineStream {
    return new OnlineStream(voiceActivityDetectorCreateStream(this.handle));
  }

  acceptWaveform(samples: Float32Array): void {
    voiceActivityDetectorAcceptWaveform(this.handle, samples);
  }

  isEmpty(stream?: OnlineStream): boolean {
    if (stream) {
      return voiceActivityDetectorStreamOp(
        this.handle, stream.handle, 'empty') as boolean;
    }
    return voiceActivityDetectorIsEmpty(this.handle);
  }

  isDetected(stream?: OnlineStream): boolean {
    if (stream) {
      return voiceActivityDetectorStreamOp(
        this.handle, stream.handle, 'detected') as boolean;
    }
    return voiceActivityDetectorIsDetected(this.handle);
  }

  isReady(stream: OnlineStream): boolean {
    return voiceActivityDetectorStreamOp(
      this.handle, stream.handle, 'ready') as boolean;
  }

  process(stream: OnlineStream): void {
    voiceActivityDetectorStreamOp(this.handle, stream.handle, 'process');
  }

  pop(stream?: OnlineStream): void {
    if (stream) {
      voiceActivityDetectorStreamOp(this.handle, stream.handle, 'pop');
      return;
    }
    voiceActivityDetectorPop(this.handle);
  }

  clear(stream?: OnlineStream): void {
    if (stream) {
      voiceActivityDetectorStreamOp(this.handle, stream.handle, 'clear');
      return;
    }
    voiceActivityDetectorClear(this.handle);
  }

  // Stream segments use external buffers by default, matching front() without
  // a stream. Pass false for a JavaScript-owned copy, such as in Electron.
  front(
    streamOrEnableExternalBuffer: OnlineStream | boolean = true,
    enableExternalBuffer: boolean = true): SpeechSegment {
    if (streamOrEnableExternalBuffer instanceof OnlineStream) {
      return voiceActivityDetectorStreamOp(
        this.handle, streamOrEnableExternalBuffer.handle, 'front',
        enableExternalBuffer) as SpeechSegment;
    }
    if (typeof streamOrEnableExternalBuffer !== 'boolean') {
      throw new TypeError('front() expects a VAD stream or a boolean');
    }
    return voiceActivityDetectorFront(this.handle, streamOrEnableExternalBuffer);
  }

  // enableExternalBuffer defaults to true, matching front().
  currentSegment(
    stream: OnlineStream,
    enableExternalBuffer: boolean = true): SpeechSegment {
    return voiceActivityDetectorStreamOp(
      this.handle, stream.handle, 'current', enableExternalBuffer) as SpeechSegment;
  }

  reset(stream?: OnlineStream): void {
    if (stream) {
      voiceActivityDetectorStreamOp(this.handle, stream.handle, 'reset');
      return;
    }
    voiceActivityDetectorReset(this.handle);
  }

  flush(stream?: OnlineStream): void {
    if (stream) {
      voiceActivityDetectorStreamOp(this.handle, stream.handle, 'flush');
      return;
    }
    voiceActivityDetectorFlush(this.handle);
  }
}
