/// Copyright (c)  2025  Xiaomi Corporation (authors: Fangjun Kuang)

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
    public struct OfflineTtsMatchaModelConfig
    {
        public OfflineTtsMatchaModelConfig()
        {
            AcousticModel = "";
            Vocoder = "";
            Lexicon = "";
            Tokens = "";
            DataDir = "";

            NoiseScale = 0.667F;
            LengthScale = 1.0F;

            DictDir = "";
        }
        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string AcousticModel;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Vocoder;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Lexicon;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Tokens;

        /// <summary>
        /// Deprecated. Ignored since v2.0.0. Use Lexicon or
        /// OfflineTtsGenerationConfig.PhonemeCodepoints instead.
        /// </summary>
        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string DataDir;

        public float NoiseScale;
        public float LengthScale;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string DictDir;
    }
}
