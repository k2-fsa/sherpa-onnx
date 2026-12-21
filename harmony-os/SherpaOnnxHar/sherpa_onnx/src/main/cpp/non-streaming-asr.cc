// scripts/node-addon-api/src/non-streaming-asr.cc
//
// Copyright (c)  2024  Xiaomi Corporation
#include <algorithm>
#include <memory>
#include <sstream>
#include <string>

#include "macros.h"  // NOLINT
#include "napi.h"    // NOLINT
#include "sherpa-onnx/c-api/c-api.h"
#include "typed-array.h"  // NOLINT

// defined in ./streaming-asr.cc
SherpaOnnxFeatureConfig GetFeatureConfig(Napi::Object obj);
SherpaOnnxKaldiModelConfig GetKaldiModelConfig(Napi::Object obj);
SherpaOnnxHomophoneReplacerConfig GetHomophoneReplacerConfig(Napi::Object obj);

static SherpaOnnxOfflineTransducerModelConfig GetOfflineTransducerModelConfig(
    Napi::Object obj) {
  SherpaOnnxOfflineTransducerModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("transducer") || !obj.Get("transducer").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("transducer").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(encoder, encoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(decoder, decoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(joiner, joiner);

  return c;
}

static SherpaOnnxOfflineParaformerModelConfig GetOfflineParaformerModelConfig(
    Napi::Object obj) {
  SherpaOnnxOfflineParaformerModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("paraformer") || !obj.Get("paraformer").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("paraformer").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(model, model);

  return c;
}

static SherpaOnnxOfflineZipformerCtcModelConfig
GetOfflineZipformerCtcModelConfig(Napi::Object obj) {
  SherpaOnnxOfflineZipformerCtcModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("zipformerCtc") || !obj.Get("zipformerCtc").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("zipformerCtc").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(model, model);

  return c;
}

static SherpaOnnxOfflineWenetCtcModelConfig GetOfflineWenetCtcModelConfig(
    Napi::Object obj) {
  SherpaOnnxOfflineWenetCtcModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("wenetCtc") || !obj.Get("wenetCtc").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("wenetCtc").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(model, model);

  return c;
}

static SherpaOnnxOfflineOmnilingualAsrCtcModelConfig
GetOfflineOmnilingualAsrCtcModelConfig(Napi::Object obj) {
  SherpaOnnxOfflineOmnilingualAsrCtcModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("omnilingual") || !obj.Get("omnilingual").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("omnilingual").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(model, model);

  return c;
}

static SherpaOnnxOfflineMedAsrCtcModelConfig GetOfflineMedAsrCtcModelConfig(
    Napi::Object obj) {
  SherpaOnnxOfflineMedAsrCtcModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("medasr") || !obj.Get("medasr").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("medasr").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(model, model);

  return c;
}

static SherpaOnnxOfflineFireRedAsrCtcModelConfig
GetOfflineFireRedAsrCtcModelConfig(Napi::Object obj) {
  SherpaOnnxOfflineFireRedAsrCtcModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("fireRedAsrCtc") || !obj.Get("fireRedAsrCtc").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("fireRedAsrCtc").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(model, model);

  return c;
}

static SherpaOnnxOfflineFunASRNanoModelConfig GetOfflineFunAsrNanoModelConfig(
    Napi::Object obj) {
  SherpaOnnxOfflineFunASRNanoModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("funasrNano") || !obj.Get("funasrNano").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("funasrNano").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(encoder_adaptor, encoderAdaptor);
  SHERPA_ONNX_ASSIGN_ATTR_STR(llm, llm);
  SHERPA_ONNX_ASSIGN_ATTR_STR(embedding, embedding);
  SHERPA_ONNX_ASSIGN_ATTR_STR(tokenizer, tokenizer);
  SHERPA_ONNX_ASSIGN_ATTR_STR(system_prompt, systemPrompt);
  SHERPA_ONNX_ASSIGN_ATTR_STR(user_prompt, userPrompt);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(max_new_tokens, maxNewTokens);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(temperature, temperature);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(top_p, topP);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(seed, seed);
  SHERPA_ONNX_ASSIGN_ATTR_STR(language, language);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(itn, itn);
  SHERPA_ONNX_ASSIGN_ATTR_STR(hotwords, hotwords);

  return c;
}

static SherpaOnnxOfflineQwen3ASRModelConfig GetOfflineQwen3AsrModelConfig(
    Napi::Object obj) {
  SherpaOnnxOfflineQwen3ASRModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("qwen3Asr") || !obj.Get("qwen3Asr").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("qwen3Asr").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(conv_frontend, convFrontend);
  SHERPA_ONNX_ASSIGN_ATTR_STR(encoder, encoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(decoder, decoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(tokenizer, tokenizer);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(max_total_len, maxTotalLen);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(max_new_tokens, maxNewTokens);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(temperature, temperature);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(top_p, topP);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(seed, seed);
  SHERPA_ONNX_ASSIGN_ATTR_STR(hotwords, hotwords);

  return c;
}

static SherpaOnnxOfflineCohereTranscribeModelConfig
GetOfflineCohereTranscribeModelConfig(Napi::Object obj) {
  SherpaOnnxOfflineCohereTranscribeModelConfig c;
  memset(&c, 0, sizeof(c));
  c.use_punct = 1;
  c.use_itn = 1;

  if (!obj.Has("cohereTranscribe") || !obj.Get("cohereTranscribe").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("cohereTranscribe").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(encoder, encoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(decoder, decoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(language, language);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(use_punct, usePunct);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(use_itn, useItn);

  return c;
}

static SherpaOnnxOfflineW2vBertCtcModelConfig GetOfflineW2vBertCtcModelConfig(
    Napi::Object obj) {
  SherpaOnnxOfflineW2vBertCtcModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("w2vBertCtc") || !obj.Get("w2vBertCtc").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("w2vBertCtc").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(model, model);

  return c;
}

static SherpaOnnxOfflineDolphinModelConfig GetOfflineDolphinModelConfig(
    Napi::Object obj) {
  SherpaOnnxOfflineDolphinModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("dolphin") || !obj.Get("dolphin").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("dolphin").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(model, model);

  return c;
}

static SherpaOnnxOfflineNemoEncDecCtcModelConfig GetOfflineNeMoCtcModelConfig(
    Napi::Object obj) {
  SherpaOnnxOfflineNemoEncDecCtcModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("nemoCtc") || !obj.Get("nemoCtc").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("nemoCtc").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(model, model);

  return c;
}

static SherpaOnnxOfflineCanaryModelConfig GetOfflineCanaryModelConfig(
    Napi::Object obj) {
  SherpaOnnxOfflineCanaryModelConfig c;
  memset(&c, 0, sizeof(c));
  c.use_pnc = 1;  // Align default with JS default

  if (!obj.Has("canary") || !obj.Get("canary").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("canary").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(encoder, encoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(decoder, decoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(src_lang, srcLang);
  SHERPA_ONNX_ASSIGN_ATTR_STR(tgt_lang, tgtLang);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(use_pnc, usePnc);

  return c;
}

static SherpaOnnxOfflineWhisperModelConfig GetOfflineWhisperModelConfig(
    Napi::Object obj) {
  SherpaOnnxOfflineWhisperModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("whisper") || !obj.Get("whisper").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("whisper").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(encoder, encoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(decoder, decoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(language, language);
  SHERPA_ONNX_ASSIGN_ATTR_STR(task, task);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(tail_paddings, tailPaddings);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(enable_token_timestamps, enableTokenTimestamps);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(enable_segment_timestamps,
                                enableSegmentTimestamps);

  return c;
}

static SherpaOnnxOfflineFireRedAsrModelConfig GetOfflineFireRedAsrModelConfig(
    Napi::Object obj) {
  SherpaOnnxOfflineFireRedAsrModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("fireRedAsr") || !obj.Get("fireRedAsr").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("fireRedAsr").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(encoder, encoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(decoder, decoder);

  return c;
}

static SherpaOnnxOfflineMoonshineModelConfig GetOfflineMoonshineModelConfig(
    Napi::Object obj) {
  SherpaOnnxOfflineMoonshineModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("moonshine") || !obj.Get("moonshine").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("moonshine").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(preprocessor, preprocessor);
  SHERPA_ONNX_ASSIGN_ATTR_STR(encoder, encoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(uncached_decoder, uncachedDecoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(cached_decoder, cachedDecoder);
  SHERPA_ONNX_ASSIGN_ATTR_STR(merged_decoder, mergedDecoder);

  return c;
}

static SherpaOnnxOfflineTdnnModelConfig GetOfflineTdnnModelConfig(
    Napi::Object obj) {
  SherpaOnnxOfflineTdnnModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("tdnn") || !obj.Get("tdnn").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("tdnn").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(model, model);

  return c;
}

static SherpaOnnxOfflineSenseVoiceModelConfig GetOfflineSenseVoiceModelConfig(
    Napi::Object obj) {
  SherpaOnnxOfflineSenseVoiceModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("senseVoice") || !obj.Get("senseVoice").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("senseVoice").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(model, model);
  SHERPA_ONNX_ASSIGN_ATTR_STR(language, language);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(use_itn, useInverseTextNormalization);

  return c;
}

static SherpaOnnxOfflineModelConfig GetOfflineModelConfig(Napi::Object obj) {
  SherpaOnnxOfflineModelConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("modelConfig") || !obj.Get("modelConfig").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("modelConfig").As<Napi::Object>();

  c.transducer = GetOfflineTransducerModelConfig(o);
  c.paraformer = GetOfflineParaformerModelConfig(o);
  c.nemo_ctc = GetOfflineNeMoCtcModelConfig(o);
  c.whisper = GetOfflineWhisperModelConfig(o);
  c.tdnn = GetOfflineTdnnModelConfig(o);

  SHERPA_ONNX_ASSIGN_ATTR_STR(tokens, tokens);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(num_threads, numThreads);

  SHERPA_ONNX_ASSIGN_ATTR_BOOL(debug, debug);

  SHERPA_ONNX_ASSIGN_ATTR_STR(provider, provider);
  SHERPA_ONNX_ASSIGN_ATTR_STR(model_type, modelType);
  SHERPA_ONNX_ASSIGN_ATTR_STR(modeling_unit, modelingUnit);
  SHERPA_ONNX_ASSIGN_ATTR_STR(bpe_vocab, bpeVocab);
  SHERPA_ONNX_ASSIGN_ATTR_STR(telespeech_ctc, teleSpeechCtc);

  c.sense_voice = GetOfflineSenseVoiceModelConfig(o);
  c.moonshine = GetOfflineMoonshineModelConfig(o);
  c.fire_red_asr = GetOfflineFireRedAsrModelConfig(o);
  c.dolphin = GetOfflineDolphinModelConfig(o);
  c.zipformer_ctc = GetOfflineZipformerCtcModelConfig(o);
  c.canary = GetOfflineCanaryModelConfig(o);
  c.wenet_ctc = GetOfflineWenetCtcModelConfig(o);
  c.omnilingual = GetOfflineOmnilingualAsrCtcModelConfig(o);
  c.medasr = GetOfflineMedAsrCtcModelConfig(o);
  c.funasr_nano = GetOfflineFunAsrNanoModelConfig(o);
  c.fire_red_asr_ctc = GetOfflineFireRedAsrCtcModelConfig(o);
  c.qwen3_asr = GetOfflineQwen3AsrModelConfig(o);
  c.cohere_transcribe = GetOfflineCohereTranscribeModelConfig(o);
  c.w2v_bert_ctc = GetOfflineW2vBertCtcModelConfig(o);
  c.kaldi = GetKaldiModelConfig(o);
  SHERPA_ONNX_ASSIGN_ATTR_STR(litert_accelerator, litertAccelerator);
  SHERPA_ONNX_ASSIGN_ATTR_STR(litert_dispatch_dir, litertDispatchDir);

  return c;
}

static SherpaOnnxOfflineLMConfig GetOfflineLMConfig(Napi::Object obj) {
  SherpaOnnxOfflineLMConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("lmConfig") || !obj.Get("lmConfig").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("lmConfig").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(model, model);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(scale, scale);

  return c;
}

static SherpaOnnxOfflineCtcFstDecoderConfig GetOfflineCtcFstDecoderConfig(
    Napi::Object obj) {
  SherpaOnnxOfflineCtcFstDecoderConfig c;
  memset(&c, 0, sizeof(c));

  if (!obj.Has("ctcFstDecoderConfig") ||
      !obj.Get("ctcFstDecoderConfig").IsObject()) {
    return c;
  }

  Napi::Object o = obj.Get("ctcFstDecoderConfig").As<Napi::Object>();

  SHERPA_ONNX_ASSIGN_ATTR_STR(graph, graph);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(max_active, maxActive);

  return c;
}

static SherpaOnnxOfflineRecognizerConfig ParseConfig(Napi::Object o) {
  SherpaOnnxOfflineRecognizerConfig c;
  memset(&c, 0, sizeof(c));
  c.feat_config = GetFeatureConfig(o);
  c.model_config = GetOfflineModelConfig(o);
  c.lm_config = GetOfflineLMConfig(o);
  c.hr = GetHomophoneReplacerConfig(o);
  c.ctc_fst_decoder_config = GetOfflineCtcFstDecoderConfig(o);

  SHERPA_ONNX_ASSIGN_ATTR_STR(decoding_method, decodingMethod);
  SHERPA_ONNX_ASSIGN_ATTR_INT32(max_active_paths, maxActivePaths);
  SHERPA_ONNX_ASSIGN_ATTR_STR(hotwords_file, hotwordsFile);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(hotwords_score, hotwordsScore);
  SHERPA_ONNX_ASSIGN_ATTR_STR(rule_fsts, ruleFsts);
  SHERPA_ONNX_ASSIGN_ATTR_STR(rule_fars, ruleFars);
  SHERPA_ONNX_ASSIGN_ATTR_FLOAT(blank_penalty, blankPenalty);

  return c;
}

static void FreeConfig(const SherpaOnnxOfflineRecognizerConfig &c) {
  SHERPA_ONNX_DELETE_C_STR(c.model_config.transducer.encoder);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.transducer.decoder);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.transducer.joiner);

  SHERPA_ONNX_DELETE_C_STR(c.model_config.paraformer.model);

  SHERPA_ONNX_DELETE_C_STR(c.model_config.nemo_ctc.model);

  SHERPA_ONNX_DELETE_C_STR(c.model_config.whisper.encoder);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.whisper.decoder);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.whisper.language);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.whisper.task);

  SHERPA_ONNX_DELETE_C_STR(c.model_config.tdnn.model);

  SHERPA_ONNX_DELETE_C_STR(c.model_config.sense_voice.model);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.sense_voice.language);

  SHERPA_ONNX_DELETE_C_STR(c.model_config.moonshine.preprocessor);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.moonshine.encoder);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.moonshine.uncached_decoder);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.moonshine.cached_decoder);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.moonshine.merged_decoder);

  SHERPA_ONNX_DELETE_C_STR(c.model_config.fire_red_asr.encoder);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.fire_red_asr.decoder);

  SHERPA_ONNX_DELETE_C_STR(c.model_config.dolphin.model);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.zipformer_ctc.model);

  SHERPA_ONNX_DELETE_C_STR(c.model_config.canary.encoder);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.canary.decoder);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.canary.src_lang);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.canary.tgt_lang);

  SHERPA_ONNX_DELETE_C_STR(c.model_config.wenet_ctc.model);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.omnilingual.model);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.medasr.model);

  SHERPA_ONNX_DELETE_C_STR(c.model_config.funasr_nano.hotwords);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.funasr_nano.language);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.funasr_nano.user_prompt);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.funasr_nano.system_prompt);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.funasr_nano.tokenizer);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.funasr_nano.embedding);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.funasr_nano.llm);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.funasr_nano.encoder_adaptor);

  SHERPA_ONNX_DELETE_C_STR(c.model_config.qwen3_asr.conv_frontend);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.qwen3_asr.encoder);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.qwen3_asr.decoder);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.qwen3_asr.tokenizer);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.qwen3_asr.hotwords);

  SHERPA_ONNX_DELETE_C_STR(c.model_config.cohere_transcribe.encoder);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.cohere_transcribe.decoder);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.cohere_transcribe.language);

  SHERPA_ONNX_DELETE_C_STR(c.model_config.fire_red_asr_ctc.model);

  SHERPA_ONNX_DELETE_C_STR(c.model_config.w2v_bert_ctc.model);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.kaldi.model_dir);

  SHERPA_ONNX_DELETE_C_STR(c.model_config.tokens);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.provider);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.model_type);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.modeling_unit);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.bpe_vocab);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.telespeech_ctc);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.litert_accelerator);
  SHERPA_ONNX_DELETE_C_STR(c.model_config.litert_dispatch_dir);

  SHERPA_ONNX_DELETE_C_STR(c.lm_config.model);

  SHERPA_ONNX_DELETE_C_STR(c.decoding_method);
  SHERPA_ONNX_DELETE_C_STR(c.hotwords_file);
  SHERPA_ONNX_DELETE_C_STR(c.rule_fsts);
  SHERPA_ONNX_DELETE_C_STR(c.rule_fars);
  SHERPA_ONNX_DELETE_C_STR(c.hr.lexicon);
  SHERPA_ONNX_DELETE_C_STR(c.hr.rule_fsts);
  SHERPA_ONNX_DELETE_C_STR(c.ctc_fst_decoder_config.graph);
}

static Napi::External<SherpaOnnxOfflineRecognizer>
CreateOfflineRecognizerWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
#if __OHOS__
  // the last argument is the NativeResourceManager
  if (info.Length() != 1 && info.Length() != 2) {
    std::ostringstream os;
    os << "Expect 1 or 2 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }
#else
  if (info.Length() != 1) {
    std::ostringstream os;
    os << "Expect only 1 argument. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }
#endif

  if (!info[0].IsObject()) {
    Napi::TypeError::New(env, "Expect an object as the argument")
        .ThrowAsJavaScriptException();

    return {};
  }

#if __OHOS__
  bool use_resource_manager =
      info.Length() == 2 && !info[1].IsUndefined() && !info[1].IsNull();
  if (use_resource_manager && !info[1].IsObject()) {
    Napi::TypeError::New(
        env, "You should pass a resource manager as the second argument.")
        .ThrowAsJavaScriptException();

    return {};
  }
#endif

  Napi::Object o = info[0].As<Napi::Object>();

  SherpaOnnxOfflineRecognizerConfig c = ParseConfig(o);

#if __OHOS__
  const SherpaOnnxOfflineRecognizer *recognizer = nullptr;

  if (use_resource_manager) {
    std::unique_ptr<NativeResourceManager,
                    decltype(&OH_ResourceManager_ReleaseNativeResourceManager)>
        mgr(OH_ResourceManager_InitNativeResourceManager(env, info[1]),
            &OH_ResourceManager_ReleaseNativeResourceManager);

    recognizer = SherpaOnnxCreateOfflineRecognizerOHOS(&c, mgr.get());
  } else {
    recognizer = SherpaOnnxCreateOfflineRecognizer(&c);
  }
#else
  const SherpaOnnxOfflineRecognizer *recognizer =
      SherpaOnnxCreateOfflineRecognizer(&c);
#endif

  FreeConfig(c);

  if (!recognizer) {
    Napi::TypeError::New(
        env,
        ConfigErrorMessage(info[0], "Failed to create offline recognizer."))
        .ThrowAsJavaScriptException();

    return {};
  }

  return Napi::External<SherpaOnnxOfflineRecognizer>::New(
      env, const_cast<SherpaOnnxOfflineRecognizer *>(recognizer),
      [](Napi::Env env, SherpaOnnxOfflineRecognizer *recognizer) {
        SherpaOnnxDestroyOfflineRecognizer(recognizer);
      });
}

class CreateRecognizerAsyncWorker : public Napi::AsyncWorker {
 public:
  CreateRecognizerAsyncWorker(const Napi::Env &env,
                              const SherpaOnnxOfflineRecognizerConfig &cfg,
                              const Napi::Promise::Deferred &deferred,
                                 const std::string &error_message)
      : Napi::AsyncWorker(env), cfg_(cfg), deferred_(deferred),
        error_message_(error_message) {}

  void Execute() override {
    recognizer_ = SherpaOnnxCreateOfflineRecognizer(&cfg_);
    FreeConfig(cfg_);

    if (!recognizer_) {
      SetError(error_message_);
    }
  }

  void OnOK() override {
    Napi::Env env = Env();

    deferred_.Resolve(Napi::External<SherpaOnnxOfflineRecognizer>::New(
        env, const_cast<SherpaOnnxOfflineRecognizer *>(recognizer_),
        [](Napi::Env /*env*/, SherpaOnnxOfflineRecognizer *r) {
          SherpaOnnxDestroyOfflineRecognizer(r);
        }));
  }

  void OnError(const Napi::Error &e) override { deferred_.Reject(e.Value()); }

 private:
  SherpaOnnxOfflineRecognizerConfig cfg_;
  const SherpaOnnxOfflineRecognizer *recognizer_ = nullptr;
  Napi::Promise::Deferred deferred_;
  std::string error_message_;
};

Napi::Value CreateOfflineRecognizerAsyncWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() != 1 || !info[0].IsObject()) {
    Napi::TypeError::New(env, "Expected config object")
        .ThrowAsJavaScriptException();
    return env.Null();
  }

  const std::string error_message = ConfigErrorMessage(
      info[0], "Failed to create offline recognizer.");

  SherpaOnnxOfflineRecognizerConfig cfg =
      ParseConfig(info[0].As<Napi::Object>());

  Napi::Promise::Deferred deferred = Napi::Promise::Deferred::New(env);

  auto *worker =
      new CreateRecognizerAsyncWorker(env, cfg, deferred, error_message);
  worker->Queue();

  return deferred.Promise();
}

static Napi::External<SherpaOnnxOfflineStream> CreateOfflineStreamWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() != 1 && info.Length() != 2) {
    std::ostringstream os;
    os << "Expect only 1 or 2 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(
        env,
        "You should pass an offline recognizer pointer as the first argument")
        .ThrowAsJavaScriptException();

    return {};
  }

  const SherpaOnnxOfflineRecognizer *recognizer =
      info[0].As<Napi::External<SherpaOnnxOfflineRecognizer>>().Data();

  const SherpaOnnxOfflineStream *stream = nullptr;
  if (info.Length() == 2) {
    // Optional per-stream hotwords for contextual biasing. Note that only
    // transducer models decoded with modified_beam_search support hotwords.
    if (!info[1].IsString()) {
      Napi::TypeError::New(env, "Argument 2 should be a string.")
          .ThrowAsJavaScriptException();

      return {};
    }

    std::string hotwords = info[1].As<Napi::String>().Utf8Value();
    stream =
        SherpaOnnxCreateOfflineStreamWithHotwords(recognizer, hotwords.c_str());
  } else {
    stream = SherpaOnnxCreateOfflineStream(recognizer);
  }

  if (!stream) {
    Napi::TypeError::New(env,
                         "Failed to create offline stream. Please check if "
                         "your model and decoding method support hotwords.")
        .ThrowAsJavaScriptException();

    return {};
  }

  return Napi::External<SherpaOnnxOfflineStream>::New(
      env, const_cast<SherpaOnnxOfflineStream *>(stream),
      [](Napi::Env env, SherpaOnnxOfflineStream *stream) {
        SherpaOnnxDestroyOfflineStream(stream);
      });
}

static void AcceptWaveformOfflineWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 2) {
    std::ostringstream os;
    os << "Expect only 2 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return;
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be an offline stream pointer.")
        .ThrowAsJavaScriptException();

    return;
  }

  const SherpaOnnxOfflineStream *stream =
      info[0].As<Napi::External<SherpaOnnxOfflineStream>>().Data();

  if (!info[1].IsObject()) {
    Napi::TypeError::New(env, "Argument 1 should be an object")
        .ThrowAsJavaScriptException();

    return;
  }

  Napi::Object obj = info[1].As<Napi::Object>();

  if (!obj.Has("samples")) {
    Napi::TypeError::New(env, "The argument object should have a field samples")
        .ThrowAsJavaScriptException();

    return;
  }

  if (!obj.Get("samples").IsTypedArray()) {
    Napi::TypeError::New(env, "The object['samples'] should be a typed array")
        .ThrowAsJavaScriptException();

    return;
  }

  if (!obj.Has("sampleRate")) {
    Napi::TypeError::New(env,
                         "The argument object should have a field sampleRate")
        .ThrowAsJavaScriptException();

    return;
  }

  if (!obj.Get("sampleRate").IsNumber()) {
    Napi::TypeError::New(env, "The object['samples'] should be a number")
        .ThrowAsJavaScriptException();

    return;
  }

  Napi::Float32Array samples = obj.Get("samples").As<Napi::Float32Array>();
  int32_t sample_rate = obj.Get("sampleRate").As<Napi::Number>().Int32Value();

  SherpaOnnxAcceptWaveformOffline(stream, sample_rate, samples.Data(),
                                  GetFloat32ArrayElementLength(samples));
}

static void OfflineStreamSetOptionWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 3) {
    std::ostringstream os;
    os << "Expect 3 arguments. Given: " << info.Length();
    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();
    return;
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be an offline stream pointer.")
        .ThrowAsJavaScriptException();
    return;
  }

  if (!info[1].IsString() || !info[2].IsString()) {
    Napi::TypeError::New(env, "Arguments 1 and 2 should be strings.")
        .ThrowAsJavaScriptException();
    return;
  }

  const SherpaOnnxOfflineStream *stream =
      info[0].As<Napi::External<SherpaOnnxOfflineStream>>().Data();

  std::string key = info[1].As<Napi::String>().Utf8Value();
  std::string value = info[2].As<Napi::String>().Utf8Value();
  SherpaOnnxOfflineStreamSetOption(stream, key.c_str(), value.c_str());
}

static Napi::String OfflineStreamGetOptionWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 2) {
    std::ostringstream os;
    os << "Expect only 2 arguments. Given: " << info.Length();
    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be an offline stream pointer.")
        .ThrowAsJavaScriptException();

    return {};
  }

  if (!info[1].IsString()) {
    Napi::TypeError::New(env, "Argument 1 should be a string.")
        .ThrowAsJavaScriptException();

    return {};
  }

  const SherpaOnnxOfflineStream *stream =
      info[0].As<Napi::External<SherpaOnnxOfflineStream>>().Data();

  std::string key = info[1].As<Napi::String>().Utf8Value();

  // The returned pointer is owned by the stream and is an empty string if the
  // option has not been set, so copy it into a JS string right away.
  const char *value = SherpaOnnxOfflineStreamGetOption(stream, key.c_str());

  return Napi::String::New(env, value ? value : "");
}

static Napi::Boolean OfflineStreamHasOptionWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 2) {
    std::ostringstream os;
    os << "Expect only 2 arguments. Given: " << info.Length();
    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be an offline stream pointer.")
        .ThrowAsJavaScriptException();

    return {};
  }

  if (!info[1].IsString()) {
    Napi::TypeError::New(env, "Argument 1 should be a string.")
        .ThrowAsJavaScriptException();

    return {};
  }

  const SherpaOnnxOfflineStream *stream =
      info[0].As<Napi::External<SherpaOnnxOfflineStream>>().Data();

  std::string key = info[1].As<Napi::String>().Utf8Value();

  int32_t has_option = SherpaOnnxOfflineStreamHasOption(stream, key.c_str());

  return Napi::Boolean::New(env, has_option);
}

static void OfflineRecognizerSetConfigWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() != 2) {
    std::ostringstream os;
    os << "Expect only 2 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return;
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env,
                         "Argument 0 should be an offline recognizer pointer.")
        .ThrowAsJavaScriptException();

    return;
  }

  if (!info[1].IsObject()) {
    Napi::TypeError::New(env, "Expect an object as the second argument")
        .ThrowAsJavaScriptException();

    return;
  }

  Napi::Object o = info[1].As<Napi::Object>();
  SherpaOnnxOfflineRecognizerConfig c = ParseConfig(o);

  const SherpaOnnxOfflineRecognizer *recognizer =
      info[0].As<Napi::External<SherpaOnnxOfflineRecognizer>>().Data();

  SherpaOnnxOfflineRecognizerSetConfig(recognizer, &c);

  FreeConfig(c);
}

class DecodeOfflineStreamAsyncWorker : public Napi::AsyncWorker {
 public:
  DecodeOfflineStreamAsyncWorker(
      Napi::Env env, Napi::External<SherpaOnnxOfflineRecognizer> recognizer,
      Napi::External<SherpaOnnxOfflineStream> stream,
      Napi::Promise::Deferred deferred)
      : Napi::AsyncWorker(env),
        recognizer_(recognizer.Data()),
        stream_(stream.Data()),
        // Keep the two External handles alive for the whole worker: their
        // finalizers free the native objects, so without these references
        // a garbage collection during Execute() would free them under us.
        // The references are released on the JavaScript thread in OnOK()/
        // OnError().
        recognizer_ref_(Napi::Persistent(recognizer)),
        stream_ref_(Napi::Persistent(stream)),
        deferred_(deferred) {}

  void Execute() override {
    try {
      SherpaOnnxDecodeOfflineStream(recognizer_, stream_);
    } catch (const std::exception &e) {
      SetError(e.what());
    }
  }

  void OnOK() override {
    const char *json = SherpaOnnxGetOfflineStreamResultAsJson(stream_);

    recognizer_ref_.Reset();
    stream_ref_.Reset();

    Napi::String s = Napi::String::New(Env(), json);
    SherpaOnnxDestroyOfflineStreamResultJson(json);
    deferred_.Resolve(s);
  }

  void OnError(const Napi::Error &e) override {
    recognizer_ref_.Reset();
    stream_ref_.Reset();

    deferred_.Reject(e.Value());
  }

 private:
  const SherpaOnnxOfflineRecognizer *recognizer_;
  const SherpaOnnxOfflineStream *stream_;
  Napi::Reference<Napi::External<SherpaOnnxOfflineRecognizer>> recognizer_ref_;
  Napi::Reference<Napi::External<SherpaOnnxOfflineStream>> stream_ref_;
  Napi::Promise::Deferred deferred_;
};

static Napi::Value DecodeOfflineStreamAsyncWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() != 2) {
    std::ostringstream os;
    os << "Expect 2 arguments. Given: " << info.Length();
    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();
    return env.Null();
  }

  if (!info[0].IsExternal() || !info[1].IsExternal()) {
    Napi::TypeError::New(env,
                         "Expected recognizer and stream as external pointers")
        .ThrowAsJavaScriptException();
    return env.Null();
  }

  Napi::External<SherpaOnnxOfflineRecognizer> recognizer =
      info[0].As<Napi::External<SherpaOnnxOfflineRecognizer>>();

  Napi::External<SherpaOnnxOfflineStream> stream =
      info[1].As<Napi::External<SherpaOnnxOfflineStream>>();

  Napi::Promise::Deferred deferred = Napi::Promise::Deferred::New(env);

  // no need to free worker by ourselves
  auto worker =
      new DecodeOfflineStreamAsyncWorker(env, recognizer, stream, deferred);

  worker->Queue();

  return deferred.Promise();
}

static void DecodeOfflineStreamWrapper(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() != 2) {
    std::ostringstream os;
    os << "Expect only 2 arguments. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return;
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env,
                         "Argument 0 should be an offline recognizer pointer.")
        .ThrowAsJavaScriptException();

    return;
  }

  if (!info[1].IsExternal()) {
    Napi::TypeError::New(env, "Argument 1 should be an offline stream pointer.")
        .ThrowAsJavaScriptException();

    return;
  }

  const SherpaOnnxOfflineRecognizer *recognizer =
      info[0].As<Napi::External<SherpaOnnxOfflineRecognizer>>().Data();

  const SherpaOnnxOfflineStream *stream =
      info[1].As<Napi::External<SherpaOnnxOfflineStream>>().Data();

  SherpaOnnxDecodeOfflineStream(recognizer, stream);
}

static Napi::String GetOfflineStreamResultAsJsonWrapper(
    const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() != 1) {
    std::ostringstream os;
    os << "Expect only 1 argument. Given: " << info.Length();

    Napi::TypeError::New(env, os.str()).ThrowAsJavaScriptException();

    return {};
  }

  if (!info[0].IsExternal()) {
    Napi::TypeError::New(env, "Argument 0 should be an online stream pointer.")
        .ThrowAsJavaScriptException();

    return {};
  }

  const SherpaOnnxOfflineStream *stream =
      info[0].As<Napi::External<SherpaOnnxOfflineStream>>().Data();

  const char *json = SherpaOnnxGetOfflineStreamResultAsJson(stream);
  Napi::String s = Napi::String::New(env, json);

  SherpaOnnxDestroyOfflineStreamResultJson(json);

  return s;
}

void InitNonStreamingAsr(Napi::Env env, Napi::Object exports) {
  exports.Set(Napi::String::New(env, "createOfflineRecognizer"),
              Napi::Function::New(env, CreateOfflineRecognizerWrapper));

  exports.Set(Napi::String::New(env, "createOfflineRecognizerAsync"),
              Napi::Function::New(env, CreateOfflineRecognizerAsyncWrapper));

  exports.Set(Napi::String::New(env, "createOfflineStream"),
              Napi::Function::New(env, CreateOfflineStreamWrapper));

  exports.Set(Napi::String::New(env, "acceptWaveformOffline"),
              Napi::Function::New(env, AcceptWaveformOfflineWrapper));

  exports.Set(Napi::String::New(env, "offlineStreamSetOption"),
              Napi::Function::New(env, OfflineStreamSetOptionWrapper));

  exports.Set(Napi::String::New(env, "offlineStreamGetOption"),
              Napi::Function::New(env, OfflineStreamGetOptionWrapper));

  exports.Set(Napi::String::New(env, "offlineStreamHasOption"),
              Napi::Function::New(env, OfflineStreamHasOptionWrapper));

  exports.Set(Napi::String::New(env, "decodeOfflineStream"),
              Napi::Function::New(env, DecodeOfflineStreamWrapper));

  exports.Set(Napi::String::New(env, "decodeOfflineStreamAsync"),
              Napi::Function::New(env, DecodeOfflineStreamAsyncWrapper));

  exports.Set(Napi::String::New(env, "offlineRecognizerSetConfig"),
              Napi::Function::New(env, OfflineRecognizerSetConfigWrapper));

  exports.Set(Napi::String::New(env, "getOfflineStreamResultAsJson"),
              Napi::Function::New(env, GetOfflineStreamResultAsJsonWrapper));
}
