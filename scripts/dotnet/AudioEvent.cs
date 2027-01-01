/// Copyright (c)  2025  Xiaomi Corporation (authors: Fangjun Kuang)

using System;
using System.Runtime.InteropServices;

namespace SherpaOnnx
{

    public class AudioEvent
    {
        public AudioEvent(IntPtr handle)
        {
            Impl impl = (Impl)Marshal.PtrToStructure(handle, typeof(Impl));

            _name = NativeUtf8.Read(impl.Name);

            _index = impl.Index;
            _prob = impl.Prob;
        }

        [StructLayout(LayoutKind.Sequential)]
        struct Impl
        {
            public IntPtr Name;
            public int Index;
            public float Prob;
        }

        private String _name;
        public String Name => _name;

        private int _index;
        public int Index => _index;

        private float _prob;
        public float Prob => _prob;
    }
}
