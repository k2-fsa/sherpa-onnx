/// Copyright (c)  2024.5 by 东风破

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
    public struct OfflineCanaryModelConfig
    {
        public OfflineCanaryModelConfig()
        {
            Encoder = "";
            Decoder = "";
            SrcLang = "en";
            TgtLang = "en";
            UsePnc = 1;
        }
        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Encoder;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Decoder;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string SrcLang;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string TgtLang;

        public int UsePnc;
    }
}
