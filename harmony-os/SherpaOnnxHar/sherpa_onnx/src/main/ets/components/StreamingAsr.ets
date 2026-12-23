import {
  acceptWaveformOnline,
  onlineStreamSetOption,
  onlineStreamGetOption,
  onlineStreamHasOption,
  createCtcGraph,
  createOnlineRecognizer,
  createOnlineStream,
  createOnlineStreamWithCtcGraph,
  decodeOnlineStream,
  getOnlineStreamResultAsJson,
  inputFinished,
  isEndpoint,
  isOnlineStreamReady,
  reset,
} from 'libsherpa_onnx.so';

import { FeatureConfig, HomophoneReplacerConfig, KaldiModelConfig, Samples } from './NonStreamingAsr';

export class OnlineStream {
  public handle: object;

  constructor(handle: object) {
    this.handle = handle;
  }

  // obj is {samples: samples, sampleRate: sampleRate}
  // samples is a float32 array containing samples in the range [-1, 1]
  // sampleRate is a number
  acceptWaveform(obj: Samples) {
    acceptWaveformOnline(this.handle, obj)
  }

  /**
   * Set a per-stream option; it overrides the config for this stream only.
   * For example multilingual streaming Nemotron models read the option
   * 'language' (e.g. 'en', 'de') from each stream on every decode call;
   * leaving it unset selects automatic language detection.
   */
  setOption(key: string, value: string): void {
    onlineStreamSetOption(this.handle, key, value);
  }

  /**
   * Get a string option of this stream. Returns an empty string if the
   * option has not been set; use hasOption() to distinguish an unset
   * option from an empty value.
   */
  getOption(key: string): string {
    return onlineStreamGetOption(this.handle, key);
  }

  /**
   * Check whether an option has been set on this stream.
   */
  hasOption(key: string): boolean {
    return onlineStreamHasOption(this.handle, key);
  }

  inputFinished() {
    inputFinished(this.handle)
  }
}

export class OnlineTransducerModelConfig {
  public encoder: string = '';
  public decoder: string = '';
  public joiner: string = '';
}

export class OnlineParaformerModelConfig {
  public encoder: string = '';
  public decoder: string = '';
}

export class OnlineZipformer2CtcModelConfig {
  public model: string = '';
}

export class OnlineNemoCtcModelConfig {
  public model: string = '';
}

export class OnlineToneCtcModelConfig {
  public model: string = '';
}

export class OnlineModelConfig {
  public transducer: OnlineTransducerModelConfig = new OnlineTransducerModelConfig();
  public paraformer: OnlineParaformerModelConfig = new OnlineParaformerModelConfig();
  public zipformer2Ctc: OnlineZipformer2CtcModelConfig = new OnlineZipformer2CtcModelConfig();
  public nemoCtc: OnlineNemoCtcModelConfig = new OnlineNemoCtcModelConfig();
  public toneCtc: OnlineToneCtcModelConfig = new OnlineToneCtcModelConfig();
  public tokens: string = '';
  public numThreads: number = 1;
  public provider: string = 'cpu';
  public debug: boolean = false;
  public modelType: string = '';
  public modelingUnit: string = "cjkchar";
  public bpeVocab: string = '';
  // Raw string data mirrored from the native OHOS binding; size is the string length.
  public tokensBuf: string = '';
  public tokensBufSize: number = 0;
  public kaldi: KaldiModelConfig = new KaldiModelConfig();
}

export class OnlineCtcFstDecoderConfig {
  public graph: string = '';
  public maxActive: number = 3000;
}

export class OnlineRecognizerConfig {
  public featConfig: FeatureConfig = new FeatureConfig();
  public modelConfig: OnlineModelConfig = new OnlineModelConfig();
  public decodingMethod: string = 'greedy_search';
  public maxActivePaths: number = 4;
  public enableEndpoint: boolean = false;
  public rule1MinTrailingSilence: number = 2.4;
  public rule2MinTrailingSilence: number = 1.2;
  public rule3MinUtteranceLength: number = 20;
  public hotwordsFile: string = '';
  public hotwordsScore: number = 1.5;
  public ctcFstDecoderConfig: OnlineCtcFstDecoderConfig = new OnlineCtcFstDecoderConfig();
  public ruleFsts: string = '';
  public ruleFars: string = '';
  public blankPenalty: number = 0;
  // Raw string data mirrored from the native OHOS binding; size is the string length.
  public hotwordsBuf: string = '';
  public hotwordsBufSize: number = 0;
  public hr: HomophoneReplacerConfig = new HomophoneReplacerConfig();
}

interface OnlineRecognizerResultJson {
  text: string;
  timestamps: number[];
  tokens: string[];
}

export class OnlineRecognizerResult {
  public text: string = '';
  public tokens: string[] = [];
  public timestamps: number[] = [];
  public json: string = '';
}

/**
 * Decoding graph for CTC models.
 *
 * It is read-only, so many streams can share it. Each stream created with it
 * keeps the native graph alive.
 */
export class CtcGraph {
  public handle: object;

  /**
   * filename is the path to an H.fst, HL.fst, or HLG.fst. It must be a file,
   * not a rawfile, as for OnlineCtcFstDecoderConfig.graph. An error is thrown
   * if it cannot be read.
   */
  constructor(filename: string) {
    this.handle = createCtcGraph(filename);
  }
}

export class OnlineRecognizer {
  public handle: object;
  public config: OnlineRecognizerConfig

  constructor(config: OnlineRecognizerConfig, mgr?: object) {
    this.handle = createOnlineRecognizer(config, mgr);
    this.config = config
  }

  /**
   * If graph is given, the stream is decoded with it instead of with the graph
   * of the recognizer. Streams with different graphs can share one recognizer,
   * and so one copy of the model. The recognizer must use a CTC model and be
   * created with ctcFstDecoderConfig.graph; otherwise, an error is thrown.
   */
  createStream(graph?: CtcGraph): OnlineStream {
    const handle: object = graph ?
      createOnlineStreamWithCtcGraph(this.handle, graph.handle) :
      createOnlineStream(this.handle);
    return new OnlineStream(handle);
  }

  isReady(stream: OnlineStream): boolean {
    return isOnlineStreamReady(this.handle, stream.handle);
  }

  decode(stream: OnlineStream) {
    decodeOnlineStream(this.handle, stream.handle);
  }

  isEndpoint(stream: OnlineStream): boolean {
    return isEndpoint(this.handle, stream.handle);
  }

  reset(stream: OnlineStream) {
    reset(this.handle, stream.handle);
  }

  getResult(stream: OnlineStream): OnlineRecognizerResult {
    const jsonStr: string = getOnlineStreamResultAsJson(this.handle, stream.handle);

    let o = JSON.parse(jsonStr) as OnlineRecognizerResultJson;

    const r = new OnlineRecognizerResult()
    r.text = o.text
    r.timestamps = o.timestamps;
    r.tokens = o.tokens;
    r.json = jsonStr;

    return r;
  }
}
