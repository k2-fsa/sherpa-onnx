/// Copyright (c)  2025  Xiaomi Corporation (authors: Fangjun Kuang)

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
    public struct OnlineNemoCtcModelConfig
    {
        public OnlineNemoCtcModelConfig()
        {
            Model = "";
        }

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Model;
    }
}
