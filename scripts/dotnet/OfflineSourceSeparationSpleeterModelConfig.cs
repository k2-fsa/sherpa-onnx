/// Copyright (c)  2026  Xiaomi Corporation (authors: Fangjun Kuang)

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
    public struct OfflineSourceSeparationSpleeterModelConfig
    {
        public OfflineSourceSeparationSpleeterModelConfig()
        {
            Vocals = "";
            Accompaniment = "";
        }

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Vocals;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Accompaniment;
    }
}
