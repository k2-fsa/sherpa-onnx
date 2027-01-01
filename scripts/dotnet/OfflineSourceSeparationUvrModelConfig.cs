/// Copyright (c)  2026  Xiaomi Corporation (authors: Fangjun Kuang)

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
    public struct OfflineSourceSeparationUvrModelConfig
    {
        public OfflineSourceSeparationUvrModelConfig()
        {
            Model = "";
        }

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Model;
    }
}
