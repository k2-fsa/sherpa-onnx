/// Copyright (c)  2026  Xiaomi Corporation (authors: Fangjun Kuang)

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
    public struct OfflineTtsSupertonicModelConfig
    {
        public OfflineTtsSupertonicModelConfig()
        {
            DurationPredictor = "";
            TextEncoder = "";
            VectorEstimator = "";
            Vocoder = "";
            TtsJson = "";
            UnicodeIndexer = "";
            VoiceStyle = "";
        }

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string DurationPredictor;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string TextEncoder;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string VectorEstimator;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Vocoder;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string TtsJson;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string UnicodeIndexer;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string VoiceStyle;
    }
}
