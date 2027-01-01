/// Copyright (c)  2025  Xiaomi Corporation (authors: Fangjun Kuang)

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
    public struct HomophoneReplacerConfig
    {
        public HomophoneReplacerConfig()
        {
          DictDir = "";
          Lexicon = "";
          RuleFsts = "";
        }

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string DictDir;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Lexicon;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string RuleFsts;
    }
}
