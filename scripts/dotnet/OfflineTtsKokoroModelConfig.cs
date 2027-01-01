/// Copyright (c)  2025  Xiaomi Corporation (authors: Fangjun Kuang)

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
    public struct OfflineTtsKokoroModelConfig
    {
        public OfflineTtsKokoroModelConfig()
        {
            Model = "";
            Voices = "";
            Tokens = "";
            DataDir = "";

            LengthScale = 1.0F;

            DictDir = "";
            Lexicon = "";
            Lang = "";
        }
        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Model;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Voices;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Tokens;

        /// <summary>
        /// Deprecated. Ignored since v2.0.0. Use Lexicon or
        /// OfflineTtsGenerationConfig.PhonemeCodepoints instead.
        /// </summary>
        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string DataDir;

        public float LengthScale;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string DictDir;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Lexicon;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Lang;
    }
}
