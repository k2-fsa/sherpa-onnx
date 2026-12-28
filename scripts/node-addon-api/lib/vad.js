/** @typedef {import('./types').CircularBufferHandle} CircularBufferHandle */
/** @typedef {import('./types').VoiceActivityDetectorHandle} VoiceActivityDetectorHandle */
/** @typedef {import('./types').SpeechSegment} SpeechSegment */
/** @typedef {import('./streaming-asr').OnlineStream} OnlineStreamClass */
/** @typedef {import('./types').VadConfig} VadConfig */

const addon = require('./addon.js');
const externalBuffer = require('./external-buffer.js');
const {OnlineStream} = require('./streaming-asr.js');

/**
 * CircularBuffer stores float32 samples internally.
 */
class CircularBuffer {
  /**
   * @param {number} capacity - capacity in samples (integer)
   */
  constructor(capacity) {
    this.handle = addon.createCircularBuffer(capacity);
  }

  /**
   * Push samples into the buffer.
   * @param {Float32Array} samples
   */
  push(samples) {
    addon.circularBufferPush(this.handle, samples);
  }

  /**
   * Get a slice of samples.
   * @param {number} startIndex
   * @param {number} n
   * @param {boolean} [enableExternalBuffer=true]
   * @returns {Float32Array}
   */
  get(startIndex, n, enableExternalBuffer = true) {
    return addon.circularBufferGet(
        this.handle, startIndex, n,
        externalBuffer.shouldUseExternalBuffer(enableExternalBuffer));
  }

  /**
   * Pop n samples from the buffer.
   * @param {number} n
   */
  pop(n) {
    return addon.circularBufferPop(this.handle, n);
  }

  /**
   * Get current size in samples.
   * @returns {number}
   */
  size() {
    return addon.circularBufferSize(this.handle);
  }

  /**
   * Get head index.
   * @returns {number}
   */
  head() {
    return addon.circularBufferHead(this.handle);
  }

  /** Reset the buffer. */
  reset() {
    addon.circularBufferReset(this.handle);
  }
}

/**
 * Voice Activity Detector (VAD).
 *
 * acceptWaveform() on the input stream only queues audio. Each process(stream)
 * call advances one model window and updates speech state and the segment
 * queue. Check isDetected(stream) and drain isEmpty(stream)/front(stream)/
 * pop(stream) immediately after each process(stream), inside the readiness
 * loop. Consume completed segments before processing the next window so
 * transitions are observed and queued audio does not accumulate in the finite
 * VAD buffer. Follow the same ordering as the C/C++/Python VAD examples.
 *
 * @example
 * const stream = vad.createStream();
 * stream.acceptWaveform({samples, sampleRate});
 * while (vad.isReady(stream)) {
 *   vad.process(stream);
 *   while (!vad.isEmpty(stream)) {
 *     const segment = vad.front(stream);
 *     // Consume segment.samples at vad.sampleRate().
 *     vad.pop(stream);
 *   }
 * }
 * // At end of input, flush finalizes pending speech. Drain it even if the
 * // stream has no more ready windows.
 * vad.flush(stream);
 * while (!vad.isEmpty(stream)) {
 *   const segment = vad.front(stream);
 *   // Consume the final segment.
 *   vad.pop(stream);
 * }
 */
class Vad {
  /**
   * @param {VadConfig} config
   * @param {number} bufferSizeInSeconds
   */
  constructor(config, bufferSizeInSeconds) {
    this.handle =
        addon.createVoiceActivityDetector(config, bufferSizeInSeconds);
    this.config = config;
    this._defaultStream = null;
  }

  /** Return the sample rate reported by the loaded VAD model. */
  sampleRate() {
    return addon.voiceActivityDetectorSampleRate(this.handle);
  }

  createStream() {
    const handle = addon.voiceActivityDetectorCreateStream(this.handle);
    return new OnlineStream(handle);
  }

  _getDefaultStream() {
    if (this._defaultStream === null) {
      this._defaultStream = this.createStream();
    }
    return this._defaultStream;
  }

  /**
   * Feed audio to the lazily created default stream. Prefer createStream()
   * when managing more than one VAD stream.
   * @param {Float32Array} samples
   */
  acceptWaveform(samples) {
    const stream = this._getDefaultStream();
    stream.acceptWaveform({
      samples,
      sampleRate: this.sampleRate(),
    });
    while (this.isReady(stream)) {
      this.process(stream);
    }
  }

  /** Query the default VAD stream, or the given VAD stream. */
  isEmpty(stream) {
    return this._streamOp(stream || this._getDefaultStream(), 'empty');
  }

  /** Query speech state for the default VAD stream or the given stream. */
  isDetected(stream) {
    return this._streamOp(stream || this._getDefaultStream(), 'detected');
  }

  /**
   * Pop a segment from the default VAD stream or the given stream.
   * @param {OnlineStreamClass} [stream]
   */
  pop(stream) {
    this._streamOp(stream || this._getDefaultStream(), 'pop');
  }

  /** @param {OnlineStreamClass} [stream] */
  clear(stream) {
    this._streamOp(stream || this._getDefaultStream(), 'clear');
  }

  /**
   * Return the segment at the front of the default stream or a given stream.
   * Stream calls accept an optional enableExternalBuffer argument, which
   * defaults to true like the legacy API. Electron uses copied buffers.
   * @param {OnlineStreamClass|boolean} [streamOrEnableExternalBuffer=true]
   * @param {boolean} [enableExternalBuffer=true]
   * @returns {SpeechSegment}
   */
  front(streamOrEnableExternalBuffer = true, enableExternalBuffer = true) {
    if (streamOrEnableExternalBuffer instanceof OnlineStream) {
      return this._streamOp(
          streamOrEnableExternalBuffer, 'front',
          externalBuffer.shouldUseExternalBuffer(enableExternalBuffer));
    }
    if (typeof streamOrEnableExternalBuffer !== 'boolean') {
      throw new TypeError('front() expects a VAD stream or a boolean');
    }
    return this._streamOp(
        this._getDefaultStream(), 'front',
        externalBuffer.shouldUseExternalBuffer(streamOrEnableExternalBuffer));
  }

  /** @param {OnlineStreamClass} [stream] */
  reset(stream) {
    this._streamOp(stream || this._getDefaultStream(), 'reset');
  }

  /** @param {OnlineStreamClass} [stream] */
  flush(stream) {
    this._streamOp(stream || this._getDefaultStream(), 'flush');
  }

  /** @param {OnlineStreamClass} stream @returns {boolean} */
  isReady(stream) {
    return this._streamOp(stream, 'ready');
  }

  /**
   * Process one ready window. Immediately inspect speech state and drain
   * completed segments inside the same loop, before calling process() again.
   * @param {OnlineStreamClass} stream
   */
  process(stream) {
    this._streamOp(stream, 'process');
  }

  /**
   * Return the current segment. External buffers default to true, matching
   * front(); Electron always receives a copied buffer.
   * @param {OnlineStreamClass} stream
   * @param {boolean} [enableExternalBuffer=true]
   * @returns {SpeechSegment}
   */
  currentSegment(stream, enableExternalBuffer = true) {
    return this._streamOp(
        stream, 'current',
        externalBuffer.shouldUseExternalBuffer(enableExternalBuffer));
  }

  _streamOp(stream, op, enableExternalBuffer = true) {
    if (!(stream instanceof OnlineStream)) {
      throw new TypeError('stream should be an OnlineStream');
    }
    return addon.voiceActivityDetectorStreamOp(
        this.handle, stream.handle, op,
        externalBuffer.shouldUseExternalBuffer(enableExternalBuffer));
  }

}

module.exports = {
  Vad,
  CircularBuffer,
}
