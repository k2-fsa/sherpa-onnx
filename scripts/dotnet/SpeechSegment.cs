/// Copyright (c)  2024  Xiaomi Corporation (authors: Fangjun Kuang)
using System;
using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    public class SpeechSegment
    {
        public SpeechSegment(IntPtr handle)
        {
            Impl impl = (Impl)Marshal.PtrToStructure(handle, typeof(Impl));

            _start = impl.Start;

            _samples = new float[impl.Count];
            if (impl.Samples != IntPtr.Zero && impl.Count > 0)
            {
                Marshal.Copy(impl.Samples, _samples, 0, impl.Count);
            }
        }

        public long _start;
        public long Start => _start;

        private float[] _samples;
        public float[] Samples => _samples;

        [StructLayout(LayoutKind.Sequential)]
        struct Impl
        {
            public long Start;
            public IntPtr Samples;
            public int Count;
        }
    }
}
