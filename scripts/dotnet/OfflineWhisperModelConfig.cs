/// Copyright (c)  2024.5 by 东风破

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
    public struct OfflineWhisperModelConfig
    {
        public OfflineWhisperModelConfig()
        {
            Encoder = "";
            Decoder = "";
            Language = "";
            Task = "transcribe";
            TailPaddings = -1;
            EnableTokenTimestamps = 0;
            EnableSegmentTimestamps = 0;
        }
        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Encoder;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Decoder;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Language;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Task;

        public int TailPaddings;
        public int EnableTokenTimestamps;
        public int EnableSegmentTimestamps;
    }

}
