import {
  circularBufferGet,
  circularBufferHead,
  circularBufferPop,
  circularBufferPush,
  circularBufferReset,
  circularBufferSize,
  createCircularBuffer,
  createVoiceActivityDetector,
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

export class VadConfig {
  public sileroVad: SileroVadConfig;
  public tenVad: TenVadConfig;
  public fireRedVad?: FireRedVadConfig;
  public sampleRate: number;
  public debug: boolean;
  public numThreads: number;
  public provider: string = 'cpu';

  public constructor(sileroVad: SileroVadConfig, tenVad: TenVadConfig, sampleRate: number, debug: boolean,
    numThreads: number, provider: string = 'cpu', fireRedVad?: FireRedVadConfig) {
    this.sileroVad = sileroVad;
    this.tenVad = tenVad;
    this.fireRedVad = fireRedVad;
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
  private defaultStream?: OnlineStream;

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

  private getDefaultStream(): OnlineStream {
    if (this.defaultStream === undefined) {
      this.defaultStream = this.createStream();
    }
    return this.defaultStream;
  }

  acceptWaveform(samples: Float32Array): void {
    const stream = this.getDefaultStream();
    stream.acceptWaveform({
      samples: samples,
      sampleRate: this.sampleRate(),
    });
    while (this.isReady(stream)) {
      this.process(stream);
    }
  }

  isEmpty(stream?: OnlineStream): boolean {
    const target = stream === undefined ? this.getDefaultStream() : stream;
    return voiceActivityDetectorStreamOp(
      this.handle, target.handle, 'empty') as boolean;
  }

  isDetected(stream?: OnlineStream): boolean {
    const target = stream === undefined ? this.getDefaultStream() : stream;
    return voiceActivityDetectorStreamOp(
      this.handle, target.handle, 'detected') as boolean;
  }

  isReady(stream: OnlineStream): boolean {
    return voiceActivityDetectorStreamOp(
      this.handle, stream.handle, 'ready') as boolean;
  }

  process(stream: OnlineStream): void {
    voiceActivityDetectorStreamOp(this.handle, stream.handle, 'process');
  }

  pop(stream?: OnlineStream): void {
    const target = stream === undefined ? this.getDefaultStream() : stream;
    voiceActivityDetectorStreamOp(this.handle, target.handle, 'pop');
  }

  clear(stream?: OnlineStream): void {
    const target = stream === undefined ? this.getDefaultStream() : stream;
    voiceActivityDetectorStreamOp(this.handle, target.handle, 'clear');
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
    return voiceActivityDetectorStreamOp(
      this.handle, this.getDefaultStream().handle, 'front',
      streamOrEnableExternalBuffer) as SpeechSegment;
  }

  // enableExternalBuffer defaults to true, matching front().
  currentSegment(
    stream: OnlineStream,
    enableExternalBuffer: boolean = true): SpeechSegment {
    return voiceActivityDetectorStreamOp(
      this.handle, stream.handle, 'current', enableExternalBuffer) as SpeechSegment;
  }

  reset(stream?: OnlineStream): void {
    const target = stream === undefined ? this.getDefaultStream() : stream;
    voiceActivityDetectorStreamOp(this.handle, target.handle, 'reset');
  }

  flush(stream?: OnlineStream): void {
    const target = stream === undefined ? this.getDefaultStream() : stream;
    voiceActivityDetectorStreamOp(this.handle, target.handle, 'flush');
  }
}
