/// Copyright (c)  2025  Xiaomi Corporation (authors: Fangjun Kuang)

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
    public struct OfflineTtsZipVoiceModelConfig
    {
        public OfflineTtsZipVoiceModelConfig()
        {
            Tokens = "";
            Encoder = "";
            Decoder = "";
            Vocoder = "";
            DataDir = "";
            Lexicon = "";

            FeatScale = 0.1F;
            Tshift = 0.5F;
            TargetRms = 0.1F;
            GuidanceScale = 1.0F;
        }
        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Tokens;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Encoder;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Decoder;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Vocoder;

        /// <summary>
        /// Deprecated. Ignored since v2.0.0. Use Lexicon or
        /// OfflineTtsGenerationConfig.PhonemeCodepoints instead.
        /// </summary>
        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string DataDir;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Lexicon;

        public float FeatScale;
        public float Tshift;
        public float TargetRms;
        public float GuidanceScale;
    }
}
