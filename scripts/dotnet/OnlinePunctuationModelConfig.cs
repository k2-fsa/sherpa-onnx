/// Copyright (c)  2026  Xiaomi Corporation (authors: Fangjun Kuang)

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
    public struct OnlinePunctuationModelConfig
    {
        public OnlinePunctuationModelConfig()
        {
            CnnBiLstm = "";
            BpeVocab = "";
            NumThreads = 1;
            Debug = 0;
            Provider = "cpu";
        }

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string CnnBiLstm;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string BpeVocab;

        public int NumThreads;

        public int Debug;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Provider;
    }
}
