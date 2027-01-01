/// Copyright (c)  2026  Xiaomi Corporation (authors: Fangjun Kuang)

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
    public struct OfflineTtsPocketModelConfig
    {
        // Default constructor for convenience
        public OfflineTtsPocketModelConfig()
        {
            LmFlow = "";
            LmMain = "";
            Encoder = "";
            Decoder = "";
            TextConditioner = "";
            VocabJson = "";
            TokenScoresJson = "";
            VoiceEmbeddingCacheCapacity = 50;
        }

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string LmFlow;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string LmMain;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Encoder;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Decoder;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string TextConditioner;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string VocabJson;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string TokenScoresJson;

        public int VoiceEmbeddingCacheCapacity;
    }
}

