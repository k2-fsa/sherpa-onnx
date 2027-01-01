/// Copyright (c)  2023  Xiaomi Corporation (authors: Fangjun Kuang)
/// Copyright (c)  2023 by manyeyes
/// Copyright (c)  2024.5 by 东风破
using System;
using System.Runtime.InteropServices;

namespace SherpaOnnx
{

    public class OnlineRecognizerResult
    {
        public OnlineRecognizerResult(IntPtr handle)
        {
            Impl impl = (Impl)Marshal.PtrToStructure(handle, typeof(Impl));
            _text = NativeUtf8.Read(impl.Text);
            _tokens = NativeUtf8.ReadArray(impl.TokensArr, impl.Count);

            _timestamps = new float[impl.Count];
            if (impl.Timestamps != IntPtr.Zero && impl.Count > 0)
            {
                Marshal.Copy(impl.Timestamps, _timestamps, 0, impl.Count);
            }
        }
        [StructLayout(LayoutKind.Sequential)]
        struct Impl
        {
            public IntPtr Text;
            public IntPtr Tokens;
            public IntPtr TokensArr;
            public IntPtr Timestamps;
            public int Count;
        }

        private String _text;
        public String Text => _text;

        private String[] _tokens;
        public String[] Tokens => _tokens;

        private float[] _timestamps;
        public float[] Timestamps => _timestamps;
    }
}
