/** @typedef {import('./types').OfflineMachineTranslationConfig} OfflineMachineTranslationConfig */
/** @typedef {import('./types').OfflineMachineTranslationHandle} OfflineMachineTranslationHandle */
/** @typedef {import('./types').OfflineTextStreamHandle} OfflineTextStreamHandle */
/** @typedef {import('./types').OfflineTranslationChunkResult} OfflineTranslationChunkResult */
/** @typedef {import('./types').OfflineTranslationResult} OfflineTranslationResult */
/** @typedef {import('./types').OfflineTranslationCallback} OfflineTranslationCallback */

const addon = require('./addon.js');

/**
 * A reusable request: source text, per-request options and the last result.
 * Create it with OfflineMachineTranslation.createStream(). Reuse it for one
 * request at a time.
 */
class OfflineTextStream {
  /**
   * @param {OfflineTextStreamHandle} handle
   */
  constructor(handle) {
    /** @type {OfflineTextStreamHandle} */
    this.handle = handle;
    /** @type {boolean} */
    this.busy = false;
  }

  /** Throw if the stream is being translated. */
  checkNotBusy() {
    if (this.busy) {
      throw new Error(
          'Do not change a text stream while it is being translated');
    }
  }

  /**
   * Set the source text. It also clears the previous result.
   * @param {string} text
   */
  setSourceText(text) {
    this.checkNotBusy();
    addon.offlineTextStreamSetSourceText(this.handle, text);
  }

  /**
   * Set a per-request option, e.g., source_language, target_language,
   * max_source_tokens, max_new_tokens or split_text. Options are stored as
   * strings. Numbers are converted with String(), and booleans become '1' or
   * '0', because integer options such as split_text do not accept
   * 'true' or 'false'.
   * @param {string} key
   * @param {string|number|boolean} value
   */
  setOption(key, value) {
    this.checkNotBusy();
    if (typeof value === 'boolean') {
      value = value ? '1' : '0';
    }
    addon.offlineTextStreamSetOption(this.handle, key, String(value));
  }

  /**
   * @param {string} key
   * @returns {boolean}
   */
  hasOption(key) {
    return addon.offlineTextStreamHasOption(this.handle, key);
  }

  /**
   * @param {string} key
   * @returns {string} An empty string if the option is not set.
   */
  getOption(key) {
    return addon.offlineTextStreamGetOption(this.handle, key);
  }

  /**
   * Return a copy of the result of the last translation.
   * @returns {OfflineTranslationResult}
   */
  getResult() {
    return addon.offlineMachineTranslationGetResult(this.handle);
  }

  /**
   * Return the result of the last translation as a JSON string.
   * @returns {string}
   */
  getResultAsJson() {
    return addon.offlineMachineTranslationGetResultAsJson(this.handle);
  }
}

class OfflineMachineTranslation {
  /**
   * @param {OfflineMachineTranslationConfig} config
   */
  constructor(config) {
    /** @type {OfflineMachineTranslationHandle} */
    this.handle = addon.createOfflineMachineTranslation(config);
    this.config = config;
    /** @type {boolean} */
    this.busy = false;
  }

  /**
   * @returns {OfflineTextStream}
   */
  createStream() {
    return new OfflineTextStream(
        addon.offlineMachineTranslationCreateStream(this.handle));
  }

  /**
   * Translate the source text of `stream` synchronously and return the
   * result.
   *
   * If `callback` is given, it is called after each decoded source chunk
   * with `(chunk, progress)`, where progress is in [0, 1]. Return `false`
   * (or 0) from the callback to stop. If the callback throws, translation
   * stops and the error is rethrown here.
   *
   * Do not call translateStream() again or change `stream` from inside the
   * callback.
   *
   * @param {OfflineTextStream} stream
   * @param {OfflineTranslationCallback} [callback]
   * @returns {OfflineTranslationResult}
   */
  translateStream(stream, callback) {
    if (this.busy) {
      throw new Error('translateStream() cannot be called from its callback');
    }
    stream.checkNotBusy();

    this.busy = true;
    stream.busy = true;
    try {
      addon.offlineMachineTranslationTranslateStream(
          this.handle, stream.handle, callback);
    } finally {
      this.busy = false;
      stream.busy = false;
    }

    return stream.getResult();
  }
}

module.exports = {
  OfflineMachineTranslation,
  OfflineTextStream,
};
