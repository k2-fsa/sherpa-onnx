/// Copyright (c)  2024  Xiaomi Corporation

using System;
using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    public class KeywordResult
    {
        public KeywordResult(IntPtr handle)
        {
            Impl impl = (Impl)Marshal.PtrToStructure(handle, typeof(Impl));

            _keyword = NativeUtf8.Read(impl.Keyword);
        }

        [StructLayout(LayoutKind.Sequential)]
        struct Impl
        {
            public IntPtr Keyword;
        }

        private String _keyword;
        public String Keyword => _keyword;
    }
}
