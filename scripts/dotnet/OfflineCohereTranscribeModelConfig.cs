/// Copyright (c)  2026  Xiaomi Corporation

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
    public struct OfflineCohereTranscribeModelConfig
    {
        public OfflineCohereTranscribeModelConfig()
        {
            Encoder = "";
            Decoder = "";
            Language = "";
            UsePunct = 1;
            UseItn = 1;
        }

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Encoder;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Decoder;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Language;

        public int UsePunct;
        public int UseItn;
    }
}
