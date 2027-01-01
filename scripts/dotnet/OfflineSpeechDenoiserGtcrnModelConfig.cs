/// Copyright (c)  2025  Xiaomi Corporation (authors: Fangjun Kuang)

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
    public struct OfflineSpeechDenoiserGtcrnModelConfig
    {
        public OfflineSpeechDenoiserGtcrnModelConfig()
        {
            Model = "";
        }
        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Model;
    }
}
