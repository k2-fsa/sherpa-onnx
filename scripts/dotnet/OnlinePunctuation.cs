/// Copyright (c)  2026  Xiaomi Corporation (authors: Fangjun Kuang)
using System;
using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    public class OnlinePunctuation : IDisposable
    {
        public OnlinePunctuation(OnlinePunctuationConfig config)
        {
            NativeStringMarshalling.CheckConfigStrings(config);
            IntPtr h = SherpaOnnxCreateOnlinePunctuation(ref config);
            _handle = new HandleRef(this, h);
        }

        public String AddPunct(String text)
        {
            byte[] utf8BytesWithNull = NativeUtf8.Encode(text);

            IntPtr p = SherpaOnnxOnlinePunctuationAddPunct(
                _handle.Handle, utf8BytesWithNull);
            try
            {
                return NativeUtf8.Read(p);
            }
            finally
            {
                SherpaOnnxOnlinePunctuationFreeText(p);
            }
        }

        public void Dispose()
        {
            Cleanup();
            System.GC.SuppressFinalize(this);
        }

        ~OnlinePunctuation()
        {
            Cleanup();
        }

        private void Cleanup()
        {
            SherpaOnnxDestroyOnlinePunctuation(_handle.Handle);
            _handle = new HandleRef(this, IntPtr.Zero);
        }

        private HandleRef _handle;

        [DllImport(Dll.Filename)]
        private static extern IntPtr SherpaOnnxCreateOnlinePunctuation(
            ref OnlinePunctuationConfig config);

        [DllImport(Dll.Filename)]
        private static extern void SherpaOnnxDestroyOnlinePunctuation(
            IntPtr handle);

        [DllImport(Dll.Filename)]
        private static extern IntPtr SherpaOnnxOnlinePunctuationAddPunct(
            IntPtr handle,
            [MarshalAs(UnmanagedType.LPArray, ArraySubType = UnmanagedType.I1)]
            byte[] utf8Text);

        [DllImport(Dll.Filename)]
        private static extern void SherpaOnnxOnlinePunctuationFreeText(
            IntPtr p);
    }
}
