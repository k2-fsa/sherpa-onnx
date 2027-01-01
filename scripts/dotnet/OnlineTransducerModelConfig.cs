/// Copyright (c)  2023  Xiaomi Corporation (authors: Fangjun Kuang)
/// Copyright (c)  2023 by manyeyes
/// Copyright (c)  2024.5 by 东风破

using System.Runtime.InteropServices;

namespace SherpaOnnx
{

    [StructLayout(LayoutKind.Sequential)]
    public struct OnlineTransducerModelConfig
    {
        public OnlineTransducerModelConfig()
        {
            Encoder = "";
            Decoder = "";
            Joiner = "";
        }

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Encoder;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Decoder;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Joiner;
    }

}