/// Copyright (c)  2024.5 by 东风破
using System;
using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    public class SpokenLanguageIdentificationResult
    {
        public SpokenLanguageIdentificationResult(IntPtr handle)
        {
            Impl impl = (Impl)Marshal.PtrToStructure(handle, typeof(Impl));

            _lang = NativeUtf8.Read(impl.Lang);
        }

        [StructLayout(LayoutKind.Sequential)]
        struct Impl
        {
            public IntPtr Lang;
        }

        private String _lang;
        public String Lang => _lang;
    }
}
