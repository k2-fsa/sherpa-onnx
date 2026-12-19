// This file and the ASR wrapper are loaded as classic browser scripts. Their
// top-level lexical declarations share one global scope, so using the same
// `OnlineStreamClass` const in both files causes a duplicate-declaration
// SyntaxError and prevents this wrapper's browser exports from being created.
// Keep the VAD binding distinct from the ASR wrapper's binding.
const VadOnlineStreamClass = typeof require == 'function' ?
    require('./sherpa-onnx-online-stream.js').OnlineStream :
    globalThis.SherpaOnnxOnlineStream;

function freeConfig(config, Module) {
  if ('buffer' in config) {
    Module._free(config.buffer);
  }

  if ('extraBuffers' in config) {
    for (const b of config.extraBuffers) {
      if (b) {
        Module._free(b);
      }
    }
  }

  if ('sileroVad' in config) {
    freeConfig(config.sileroVad, Module)
  }

  if ('tenVad' in config) {
    freeConfig(config.tenVad, Module)
  }

  if ('fireRedVad' in config) {
    freeConfig(config.fireRedVad, Module)
  }

  if ('nomoPvad' in config) {
    freeConfig(config.nomoPvad, Module)
  }


  Module._free(config.ptr);
}

// The user should free the returned pointers
function initSherpaOnnxSileroVadModelConfig(config, Module) {
  const modelLen = Module.lengthBytesUTF8(config.model || '') + 1;

  const n = modelLen;

  const buffer = Module._malloc(n);

  const len = 6 * 4;
  const ptr = Module._malloc(len);

  Module.stringToUTF8(config.model || '', buffer, modelLen);

  let offset = 0;
  Module.setValue(ptr, buffer, 'i8*');
  offset += 4;

  Module.setValue(ptr + offset, config.threshold || 0, 'float');
  offset += 4;

  Module.setValue(ptr + offset, config.minSilenceDuration || 0, 'float');
  offset += 4;

  Module.setValue(ptr + offset, config.minSpeechDuration || 0, 'float');
  offset += 4;

  Module.setValue(ptr + offset, config.windowSize || 0, 'i32');
  offset += 4;

  Module.setValue(ptr + offset, config.maxSpeechDuration || 0, 'float');
  offset += 4;

  return {
    buffer: buffer,
    ptr: ptr,
    len: len,
  };
}

function initSherpaOnnxTenVadModelConfig(config, Module) {
  const modelLen = Module.lengthBytesUTF8(config.model || '') + 1;

  const n = modelLen;

  const buffer = Module._malloc(n);

  const len = 6 * 4;
  const ptr = Module._malloc(len);

  Module.stringToUTF8(config.model || '', buffer, modelLen);

  let offset = 0;
  Module.setValue(ptr, buffer, 'i8*');
  offset += 4;

  Module.setValue(ptr + offset, config.threshold || 0, 'float');
  offset += 4;

  Module.setValue(ptr + offset, config.minSilenceDuration || 0, 'float');
  offset += 4;

  Module.setValue(ptr + offset, config.minSpeechDuration || 0, 'float');
  offset += 4;

  Module.setValue(ptr + offset, config.windowSize || 0, 'i32');
  offset += 4;

  Module.setValue(ptr + offset, config.maxSpeechDuration || 0, 'float');
  offset += 4;

  return {
    buffer: buffer,
    ptr: ptr,
    len: len,
  };
}

function initSherpaOnnxFireRedVadModelConfig(config, Module) {
  const modelLen = Module.lengthBytesUTF8(config.model || '') + 1;
  const buffer = Module._malloc(modelLen);
  const len = 5 * 4;
  const ptr = Module._malloc(len);

  Module.stringToUTF8(config.model || '', buffer, modelLen);

  let offset = 0;
  Module.setValue(ptr + offset, buffer, 'i8*');
  offset += 4;

  Module.setValue(ptr + offset, config.threshold || 0, 'float');
  offset += 4;

  Module.setValue(ptr + offset, config.minSilenceDuration || 0, 'float');
  offset += 4;

  Module.setValue(ptr + offset, config.minSpeechDuration || 0, 'float');
  offset += 4;

  Module.setValue(ptr + offset, config.maxSpeechDuration || 0, 'float');

  return {buffer, ptr, len};
}

function initSherpaOnnxNomoPvadModelConfig(config, Module) {
  const modelLen = Module.lengthBytesUTF8(config.model || '') + 1;
  const modelBuffer = Module._malloc(modelLen);
  Module.stringToUTF8(config.model || '', modelBuffer, modelLen);

  const fileLen =
      Module.lengthBytesUTF8(config.speakerEmbeddingFile || '') + 1;
  const fileBuffer = Module._malloc(fileLen);
  Module.stringToUTF8(config.speakerEmbeddingFile || '', fileBuffer, fileLen);

  let embBuffer = 0;
  let embDim = 0;
  if (config.speakerEmbedding && config.speakerEmbedding.length > 0) {
    embDim = config.speakerEmbedding.length;
    embBuffer = Module._malloc(embDim * 4);
    for (let i = 0; i < embDim; ++i) {
      Module.setValue(embBuffer + i * 4, config.speakerEmbedding[i], 'float');
    }
  }

  // The order must match SherpaOnnxNomoPvadModelConfig in c-api.h.
  const len = 9 * 4;
  const ptr = Module._malloc(len);

  let offset = 0;

  Module.setValue(ptr + offset, modelBuffer, 'i8*');  // model
  offset += 4;

  Module.setValue(ptr + offset, embBuffer, 'i8*');  // speaker_embedding
  offset += 4;

  Module.setValue(ptr + offset, embDim, 'i32');  // speaker_embedding_dim
  offset += 4;

  Module.setValue(ptr + offset, fileBuffer, 'i8*');  // speaker_embedding_file
  offset += 4;

  Module.setValue(ptr + offset, config.threshold || 0.7, 'float');
  offset += 4;

  Module.setValue(ptr + offset, config.minSilenceDuration || 0.5, 'float');
  offset += 4;

  Module.setValue(ptr + offset, config.minSpeechDuration || 0.25, 'float');
  offset += 4;

  Module.setValue(ptr + offset, config.maxSpeechDuration || 20, 'float');
  offset += 4;

  Module.setValue(ptr + offset, config.negThreshold || -1, 'float');
  offset += 4;

  return {
    buffer: modelBuffer,
    extraBuffers: [fileBuffer, embBuffer],
    ptr: ptr,
    len: len,
  };
}

function initSherpaOnnxVadModelConfig(config, Module) {
  if (!('sileroVad' in config)) {
    config.sileroVad = {
      model: '',
    };
  }

  if (!('tenVad' in config)) {
    config.tenVad = {
      model: '',
    };
  }

  if (!('fireRedVad' in config)) {
    config.fireRedVad = {
      model: '',
    };
  }

  if (!('nomoPvad' in config)) {
    config.nomoPvad = {
      model: '',
      speakerEmbedding: [],
      speakerEmbeddingFile: '',
      threshold: 0.70,
      minSilenceDuration: 0.50,
      minSpeechDuration: 0.25,
      maxSpeechDuration: 20,
      negThreshold: -1,
    };
  }

  const sileroVad =
      initSherpaOnnxSileroVadModelConfig(config.sileroVad, Module);

  const tenVad = initSherpaOnnxTenVadModelConfig(config.tenVad, Module);
  const fireRedVad =
      initSherpaOnnxFireRedVadModelConfig(config.fireRedVad, Module);

  const nomoPvad =
      initSherpaOnnxNomoPvadModelConfig(config.nomoPvad, Module);

  const len =
      sileroVad.len + 4 * 4 + tenVad.len + fireRedVad.len + nomoPvad.len;
  const ptr = Module._malloc(len);

  const providerLen = Module.lengthBytesUTF8(config.provider || '') + 1;
  const buffer = Module._malloc(providerLen);
  Module.stringToUTF8(config.provider || '', buffer, providerLen);

  let offset = 0;
  Module._CopyHeap(sileroVad.ptr, sileroVad.len, ptr + offset);
  offset += sileroVad.len;

  Module.setValue(ptr + offset, config.sampleRate || 0, 'i32');
  offset += 4;

  Module.setValue(ptr + offset, config.numThreads || 0, 'i32');
  offset += 4;

  Module.setValue(ptr + offset, buffer, 'i8*');  // provider
  offset += 4;

  Module.setValue(ptr + offset, config.debug || 0, 'i32');
  offset += 4;

  Module._CopyHeap(tenVad.ptr, tenVad.len, ptr + offset);
  offset += tenVad.len;

  Module._CopyHeap(fireRedVad.ptr, fireRedVad.len, ptr + offset);
  offset += fireRedVad.len;
  Module._CopyHeap(nomoPvad.ptr, nomoPvad.len, ptr + offset);
  offset += nomoPvad.len;

  return {
    buffer: buffer,
    ptr: ptr,
    len: len,
    sileroVad: sileroVad,
    tenVad: tenVad,
    fireRedVad: fireRedVad,
    nomoPvad: nomoPvad,
  };
}

function createVad(Module, myConfig) {
  const sileroVad = {
    model: './silero_vad.onnx',
  };

  const tenVad = {
    model: '',
  };

  const fireRedVad = {
    model: '',
  };

  let config = {
    sileroVad: sileroVad,
    tenVad: tenVad,
    fireRedVad: fireRedVad,
    numThreads: 1,
    provider: 'cpu',
    debug: 0,
    bufferSizeInSeconds: 30,
  };

  if (myConfig) {
    config = myConfig;
  }

  return new Vad(config, Module);
}


class CircularBuffer {
  constructor(capacity, Module) {
    this.handle = Module._SherpaOnnxCreateCircularBuffer(capacity);
    this.Module = Module;
  }

  free() {
    this.Module._SherpaOnnxDestroyCircularBuffer(this.handle);
    this.handle = 0
  }

  /**
   * @param samples {Float32Array}
   */
  push(samples) {
    const pointer =
        this.Module._malloc(samples.length * samples.BYTES_PER_ELEMENT);
    this.Module.HEAPF32.set(samples, pointer / samples.BYTES_PER_ELEMENT);
    this.Module._SherpaOnnxCircularBufferPush(
        this.handle, pointer, samples.length);
    this.Module._free(pointer);
  }

  get(startIndex, n) {
    // start_index is int64_t in the C API. The wasm build uses
    // -sWASM_BIGINT=1, so it must be passed as a BigInt.
    const p = this.Module._SherpaOnnxCircularBufferGet(
        this.handle, BigInt(startIndex), n);

    const samplesPtr = p / 4;
    const samples = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      samples[i] = this.Module.HEAPF32[samplesPtr + i];
    }

    this.Module._SherpaOnnxCircularBufferFree(p);

    return samples;
  }

  pop(n) {
    this.Module._SherpaOnnxCircularBufferPop(this.handle, n);
  }

  size() {
    return this.Module._SherpaOnnxCircularBufferSize(this.handle);
  }

  head() {
    // int64_t return value; BigInt under -sWASM_BIGINT=1.
    return Number(this.Module._SherpaOnnxCircularBufferHead(this.handle));
  }

  reset() {
    this.Module._SherpaOnnxCircularBufferReset(this.handle);
  }
}

class Vad {
  constructor(configObj, Module) {
    this.config = configObj;
    const config = initSherpaOnnxVadModelConfig(configObj, Module);
    const handle = Module._SherpaOnnxCreateVoiceActivityDetector(
        config.ptr, configObj.bufferSizeInSeconds || 30);
    freeConfig(config, Module);

    if (!handle) {
      throw new Error(
          'Failed to create VoiceActivityDetector. Config:\n' +
          JSON.stringify(configObj, null, 2));
    }

    this.handle = handle;
    this.Module = Module;
  }

  free() {
    if (this.handle) {
      this.Module._SherpaOnnxDestroyVoiceActivityDetector(this.handle);
      this.handle = 0;
    }
  }

  getSampleRate() {
    return this.Module._SherpaOnnxVoiceActivityDetectorSampleRate(this.handle);
  }

  createStream() {
    const handle =
        this.Module._SherpaOnnxVoiceActivityDetectorCreateStream(this.handle);
    if (!handle) throw new Error('Failed to create VAD stream');
    return new VadOnlineStreamClass(handle, this.Module);
  }

  // Deprecated detector-wide API. Prefer createStream() and pass the stream
  // to the detector methods below.
  acceptWaveform(sampleRate, samples) {
    // sampleRate was accepted by the old JavaScript API but was not used by
    // the detector-wide native API. Keep accepting it for compatibility.
    if (samples === undefined) {
      samples = sampleRate;
    }
    const pointer = this.Module._malloc(samples.length * 4);
    this.Module.HEAPF32.set(samples, pointer / 4);
    this.Module._SherpaOnnxVoiceActivityDetectorAcceptWaveform(
        this.handle, pointer, samples.length);
    this.Module._free(pointer);
  }

  // Call process() for every ready window. isDetected(), front(), and the
  // segment queue are updated by process(), so query them inside this loop.
  isReady(stream) {
    if (!stream) throw new Error('isReady() requires a VAD stream');
    return this.Module._SherpaOnnxVoiceActivityDetectorIsReady(
               this.handle, stream.handle) == 1;
  }

  process(stream) {
    if (!stream) throw new Error('process() requires a VAD stream');
    this.Module._SherpaOnnxVoiceActivityDetectorProcess(
        this.handle, stream.handle);
  }

  isEmpty(stream) {
    if (!stream) {
      return this.Module._SherpaOnnxVoiceActivityDetectorEmpty(this.handle) ==
          1;
    }
    return this.Module._SherpaOnnxVoiceActivityDetectorEmptyWithStream(
               this.handle, stream.handle) == 1;
  }

  isDetected(stream) {
    if (!stream) {
      return this.Module._SherpaOnnxVoiceActivityDetectorDetected(
                 this.handle) == 1;
    }
    return this.Module._SherpaOnnxVoiceActivityDetectorDetectedWithStream(
               this.handle, stream.handle) == 1;
  }

  pop(stream) {
    if (!stream) {
      this.Module._SherpaOnnxVoiceActivityDetectorPop(this.handle);
      return;
    }
    this.Module._SherpaOnnxVoiceActivityDetectorPopWithStream(
        this.handle, stream.handle);
  }

  clear(stream) {
    if (!stream) {
      this.Module._SherpaOnnxVoiceActivityDetectorClear(this.handle);
      return;
    }
    this.Module._SherpaOnnxVoiceActivityDetectorClearWithStream(
        this.handle, stream.handle);
  }

  /*
{
  samples: a 1-d float32 array,
  start: a number (int64 sample index; exact up to 2^53)
}
   */
  front(stream) {
    const h = stream ?
        this.Module._SherpaOnnxVoiceActivityDetectorFrontWithStream(
            this.handle, stream.handle) :
        this.Module._SherpaOnnxVoiceActivityDetectorFront(this.handle);
    if (!h) {
      return {samples: new Float32Array(0), start: -1};
    }

    // SherpaOnnxSpeechSegment layout (wasm32):
    //   int64_t start  at byte 0   (HEAP32 words 0 and 1)
    //   float  *samples at byte 8  (HEAP32 word 2)
    //   int32_t n      at byte 12  (HEAP32 word 3)
    //
    // Rebuild the 64-bit `start` from its two little-endian 32-bit heap halves:
    //   value = high * 2^32 + low, where 2^32 = 4294967296 = 0x100000000.
    // `>>> 0` reads the low half unsigned (HEAP32 is signed).
    // A JS Number is an IEEE754 double and holds integers exactly up to 2^53,
    // i.e. ~17,800 years of 16 kHz samples, so no BigInt is needed here.
    const startLo = this.Module.HEAP32[h / 4] >>> 0;
    const startHi = this.Module.HEAP32[h / 4 + 1];
    const start = startHi * 4294967296 /* 2^32 */ + startLo;
    const samplesPtr = this.Module.HEAP32[h / 4 + 2] / 4;
    const numSamples = this.Module.HEAP32[h / 4 + 3];

    const samples = new Float32Array(numSamples);
    for (let i = 0; i < numSamples; i++) {
      samples[i] = this.Module.HEAPF32[samplesPtr + i];
    }

    this.Module._SherpaOnnxDestroySpeechSegment(h);
    return {samples: samples, start: start};
  }

  currentSegment(stream) {
    if (!stream) throw new Error('currentSegment() requires a VAD stream');
    const h =
        this.Module._SherpaOnnxVoiceActivityDetectorCurrentSegmentWithStream(
            this.handle, stream.handle);
    if (!h) {
      return {samples: new Float32Array(0), start: -1};
    }

    const startLo = this.Module.HEAP32[h / 4] >>> 0;
    const startHi = this.Module.HEAP32[h / 4 + 1];
    const start = startHi * 4294967296 /* 2^32 */ + startLo;
    const samplesPtr = this.Module.HEAP32[h / 4 + 2] / 4;
    const numSamples = this.Module.HEAP32[h / 4 + 3];
    const samples = new Float32Array(numSamples);
    for (let i = 0; i < numSamples; i++) {
      samples[i] = this.Module.HEAPF32[samplesPtr + i];
    }

    this.Module._SherpaOnnxDestroySpeechSegment(h);
    return {samples: samples, start: start};
  }

  reset(stream) {
    if (!stream) {
      this.Module._SherpaOnnxVoiceActivityDetectorReset(this.handle);
      return;
    }
    this.Module._SherpaOnnxVoiceActivityDetectorResetWithStream(
        this.handle, stream.handle);
  }

  flush(stream) {
    if (!stream) {
      this.Module._SherpaOnnxVoiceActivityDetectorFlush(this.handle);
      return;
    }
    this.Module._SherpaOnnxVoiceActivityDetectorFlushWithStream(
        this.handle, stream.handle);
  }
};

if (typeof globalThis == 'object') {
  globalThis[Symbol.for('sherpaOnnx.createVad')] = createVad;
  globalThis.SherpaOnnx = globalThis.SherpaOnnx || {};
  globalThis.SherpaOnnx.createVad = createVad;
  globalThis.createVad = createVad;
  globalThis.SherpaOnnxCreateVad = createVad;
  globalThis.CircularBuffer = CircularBuffer;
}

if (typeof process == 'object' && typeof process.versions == 'object' &&
    typeof process.versions.node == 'string') {
  module.exports = {
    createVad,
    CircularBuffer,
  };
}
