// Copyright 2024 Xiaomi Corporation

package com.k2fsa.sherpa.onnx;

public class OfflineModelConfig {
    private final OfflineTransducerModelConfig transducer;
    private final OfflineParaformerModelConfig paraformer;
    private final OfflineWhisperModelConfig whisper;
    private final OfflineFireRedAsrModelConfig fireRedAsr;
    private final OfflineMoonshineModelConfig moonshine;
    private final OfflineNemoEncDecCtcModelConfig nemo;
    private final OfflineSenseVoiceModelConfig senseVoice;
    private final OfflineDolphinModelConfig dolphin;
    private final OfflineZipformerCtcModelConfig zipformerCtc;
    private final OfflineWenetCtcModelConfig wenetCtc;
    private final OfflineOmnilingualAsrCtcModelConfig omnilingual;
    private final OfflineMedAsrCtcModelConfig medasr;
    private final OfflineFireRedAsrCtcModelConfig fireRedAsrCtc;
    private final OfflineFunAsrNanoModelConfig funasrNano;
    private final OfflineQwen3AsrModelConfig qwen3Asr;
    private final OfflineCanaryModelConfig canary;
    private final OfflineCohereTranscribeModelConfig cohereTranscribe;
    private final OfflineW2vBertCtcModelConfig w2vBertCtc;
    private final KaldiModelConfig kaldi;
    private final String teleSpeech;
    private final String tokens;
    private final String tokensBuf;
    private final int tokensBufSize;
    private final int numThreads;
    private final boolean debug;
    private final String provider;

    private final String modelType;
    private final String modelingUnit;
    private final String bpeVocab;

    private OfflineModelConfig(Builder builder) {
        this.transducer = builder.transducer;
        this.paraformer = builder.paraformer;
        this.whisper = builder.whisper;
        this.fireRedAsr = builder.fireRedAsr;
        this.moonshine = builder.moonshine;
        this.nemo = builder.nemo;
        this.zipformerCtc = builder.zipformerCtc;
        this.canary = builder.canary;
        this.wenetCtc = builder.wenetCtc;
        this.omnilingual = builder.omnilingual;
        this.medasr = builder.medasr;
        this.fireRedAsrCtc = builder.fireRedAsrCtc;
        this.funasrNano = builder.funasrNano;
        this.qwen3Asr = builder.qwen3Asr;
        this.senseVoice = builder.senseVoice;
        this.dolphin = builder.dolphin;
        this.cohereTranscribe = builder.cohereTranscribe;
        this.w2vBertCtc = builder.w2vBertCtc;
        this.kaldi = builder.kaldi;
        this.teleSpeech = builder.teleSpeech;
        this.tokens = builder.tokens;
        this.tokensBuf = builder.tokensBuf;
        this.tokensBufSize = builder.tokensBufSize;
        this.numThreads = builder.numThreads;
        this.debug = builder.debug;
        this.provider = builder.provider;
        this.modelType = builder.modelType;
        this.modelingUnit = builder.modelingUnit;
        this.bpeVocab = builder.bpeVocab;
    }

    public static Builder builder() {
        return new Builder();
    }

    public OfflineParaformerModelConfig getParaformer() {
        return paraformer;
    }

    public OfflineTransducerModelConfig getTransducer() {
        return transducer;
    }

    public OfflineWhisperModelConfig getWhisper() {
        return whisper;
    }

    public OfflineMoonshineModelConfig getMoonshine() {
        return moonshine;
    }

    public OfflineSenseVoiceModelConfig getSenseVoice() {
        return senseVoice;
    }

    public OfflineDolphinModelConfig getDolphin() {
        return dolphin;
    }

    public OfflineNemoEncDecCtcModelConfig getNemo() {
        return nemo;
    }

    public OfflineZipformerCtcModelConfig getZipformerCtc() {
        return zipformerCtc;
    }

    public OfflineWenetCtcModelConfig getWenetCtc() {
        return wenetCtc;
    }

    public OfflineOmnilingualAsrCtcModelConfig getOmnilingual() {
        return omnilingual;
    }

    public OfflineMedAsrCtcModelConfig getMedAsr() {
        return medasr;
    }

    public OfflineFireRedAsrCtcModelConfig getFireRedAsrCtc() {
        return fireRedAsrCtc;
    }

    public OfflineFireRedAsrModelConfig getFireRedAsr() {
        return fireRedAsr;
    }

    public OfflineFunAsrNanoModelConfig getFunAsrNano() {
        return funasrNano;
    }

    public OfflineQwen3AsrModelConfig getQwen3Asr() {
        return qwen3Asr;
    }

    public OfflineCanaryModelConfig getCanary() {
        return canary;
    }

    public OfflineCohereTranscribeModelConfig getCohereTranscribe() {
        return cohereTranscribe;
    }

    public OfflineW2vBertCtcModelConfig getW2vBertCtc() {
        return w2vBertCtc;
    }

    public KaldiModelConfig getKaldi() {
        return kaldi;
    }

    public String getTokens() {
        return tokens;
    }

    public String getTokensBuf() {
        return tokensBuf;
    }

    public int getTokensBufSize() {
        return tokensBufSize;
    }

    public int getNumThreads() {
        return numThreads;
    }

    public boolean getDebug() {
        return debug;
    }

    public String getProvider() {
        return provider;
    }

    public String getModelType() {
        return modelType;
    }

    public String getModelingUnit() {
        return modelingUnit;
    }

    public String getBpeVocab() {
        return bpeVocab;
    }

    public String getTeleSpeech() {
        return teleSpeech;
    }

    public static class Builder {
        private OfflineParaformerModelConfig paraformer = OfflineParaformerModelConfig.builder().build();
        private OfflineTransducerModelConfig transducer = OfflineTransducerModelConfig.builder().build();
        private OfflineWhisperModelConfig whisper = OfflineWhisperModelConfig.builder().build();
        private OfflineFireRedAsrModelConfig fireRedAsr = OfflineFireRedAsrModelConfig.builder().build();
        private OfflineMoonshineModelConfig moonshine = OfflineMoonshineModelConfig.builder().build();
        private OfflineNemoEncDecCtcModelConfig nemo = OfflineNemoEncDecCtcModelConfig.builder().build();
        private OfflineSenseVoiceModelConfig senseVoice = OfflineSenseVoiceModelConfig.builder().build();
        private OfflineDolphinModelConfig dolphin = OfflineDolphinModelConfig.builder().build();
        private OfflineZipformerCtcModelConfig zipformerCtc = OfflineZipformerCtcModelConfig.builder().build();
        private OfflineWenetCtcModelConfig wenetCtc = OfflineWenetCtcModelConfig.builder().build();
        private OfflineOmnilingualAsrCtcModelConfig omnilingual = OfflineOmnilingualAsrCtcModelConfig.builder().build();
        private OfflineMedAsrCtcModelConfig medasr = OfflineMedAsrCtcModelConfig.builder().build();
        private OfflineFireRedAsrCtcModelConfig fireRedAsrCtc = OfflineFireRedAsrCtcModelConfig.builder().build();
        private OfflineFunAsrNanoModelConfig funasrNano = OfflineFunAsrNanoModelConfig.builder().build();
        private OfflineQwen3AsrModelConfig qwen3Asr = OfflineQwen3AsrModelConfig.builder().build();
        private OfflineCanaryModelConfig canary = OfflineCanaryModelConfig.builder().build();
        private OfflineCohereTranscribeModelConfig cohereTranscribe =
                OfflineCohereTranscribeModelConfig.builder().build();
        private OfflineW2vBertCtcModelConfig w2vBertCtc = OfflineW2vBertCtcModelConfig.builder().build();
        private KaldiModelConfig kaldi = KaldiModelConfig.builder().build();
        private String teleSpeech = "";
        private String tokens = "";
        private String tokensBuf = "";
        private int tokensBufSize = 0;
        private int numThreads = 1;
        private boolean debug = true;
        private String provider = "cpu";
        private String modelType = "";
        private String modelingUnit = "cjkchar";
        private String bpeVocab = "";

        public OfflineModelConfig build() {
            return new OfflineModelConfig(this);
        }

        public Builder setTransducer(OfflineTransducerModelConfig transducer) {
            this.transducer = transducer;
            return this;
        }

        public Builder setDolphin(OfflineDolphinModelConfig dolphin) {
            this.dolphin = dolphin;
            return this;
        }

        public Builder setParaformer(OfflineParaformerModelConfig paraformer) {
            this.paraformer = paraformer;
            return this;
        }

        public Builder setNemo(OfflineNemoEncDecCtcModelConfig nemo) {
            this.nemo = nemo;
            return this;
        }

        public Builder setZipformerCtc(OfflineZipformerCtcModelConfig zipformerCtc) {
            this.zipformerCtc = zipformerCtc;
            return this;
        }

        public Builder setWenetCtc(OfflineWenetCtcModelConfig wenetCtc) {
            this.wenetCtc = wenetCtc;
            return this;
        }

        public Builder setOmnilingual(OfflineOmnilingualAsrCtcModelConfig omnilingual) {
            this.omnilingual = omnilingual;
            return this;
        }

        public Builder setMedAsr(OfflineMedAsrCtcModelConfig medasr) {
            this.medasr = medasr;
            return this;
        }

        public Builder setFireRedAsrCtc(OfflineFireRedAsrCtcModelConfig fireRedAsrCtc) {
            this.fireRedAsrCtc = fireRedAsrCtc;
            return this;
        }

        public Builder setFunAsrNano(OfflineFunAsrNanoModelConfig funasrNano) {
            this.funasrNano = funasrNano;
            return this;
        }

        public Builder setQwen3Asr(OfflineQwen3AsrModelConfig qwen3Asr) {
            this.qwen3Asr = qwen3Asr;
            return this;
        }

        public Builder setCanary(OfflineCanaryModelConfig canary) {
            this.canary = canary;
            return this;
        }

        public Builder setCohereTranscribe(OfflineCohereTranscribeModelConfig cohereTranscribe) {
            this.cohereTranscribe = cohereTranscribe;
            return this;
        }

        public Builder setW2vBertCtc(OfflineW2vBertCtcModelConfig w2vBertCtc) {
            this.w2vBertCtc = w2vBertCtc;
            return this;
        }

        public Builder setTeleSpeech(String teleSpeech) {
            this.teleSpeech = teleSpeech;
            return this;
        }

        public Builder setWhisper(OfflineWhisperModelConfig whisper) {
            this.whisper = whisper;
            return this;
        }

        public Builder setFireRedAsr(OfflineFireRedAsrModelConfig fireRedAsr) {
            this.fireRedAsr = fireRedAsr;
            return this;
        }

        public Builder setSenseVoice(OfflineSenseVoiceModelConfig senseVoice) {
            this.senseVoice = senseVoice;
            return this;
        }

        public Builder setMoonshine(OfflineMoonshineModelConfig moonshine) {
            this.moonshine = moonshine;
            return this;
        }

        public Builder setKaldi(KaldiModelConfig kaldi) {
            this.kaldi = kaldi;
            return this;
        }

        public Builder setTokens(String tokens) {
            this.tokens = tokens;
            return this;
        }

        public Builder setTokensBuf(String tokensBuf) {
            this.tokensBuf = tokensBuf;
            return this;
        }

        public Builder setTokensBufSize(int tokensBufSize) {
            this.tokensBufSize = tokensBufSize;
            return this;
        }

        public Builder setNumThreads(int numThreads) {
            this.numThreads = numThreads;
            return this;
        }

        public Builder setDebug(boolean debug) {
            this.debug = debug;
            return this;
        }

        public Builder setProvider(String provider) {
            this.provider = provider;
            return this;
        }

        public Builder setModelType(String modelType) {
            this.modelType = modelType;
            return this;
        }

        public Builder setModelingUnit(String modelingUnit) {
            this.modelingUnit = modelingUnit;
            return this;
        }

        public Builder setBpeVocab(String bpeVocab) {
            this.bpeVocab = bpeVocab;
            return this;
        }
    }
}
