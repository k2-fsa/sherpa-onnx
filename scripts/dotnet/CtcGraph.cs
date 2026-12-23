/// Copyright (c)  2026  Xiaomi Corporation

using System;
using System.Runtime.InteropServices;
using System.Text;

namespace SherpaOnnx
{
    /// Decoding graph for CTC models.
    ///
    /// It is read-only, so many streams can share it. Each stream created with
    /// it keeps the native graph alive, so you can dispose this object
    /// before the streams. See OnlineRecognizer.CreateStream(CtcGraph).
    public class CtcGraph : IDisposable
    {
        /// filename is the path to an H.fst, HL.fst, or HLG.fst. An
        /// ArgumentException is thrown if it cannot be read.
        public CtcGraph(string filename)
        {
            // The native side expects a null-terminated UTF-8 string
            byte[] utf8Filename = Encoding.UTF8.GetBytes(filename + "\0");
            IntPtr h = SherpaOnnxCreateCtcGraph(utf8Filename);
            if (h == IntPtr.Zero)
            {
                throw new ArgumentException("Failed to read the decoding graph '" + filename + "'");
            }

            _handle = new HandleRef(this, h);
        }

        ~CtcGraph()
        {
            Cleanup();
        }

        public void Dispose()
        {
            Cleanup();
            // Prevent the object from being placed on the
            // finalization queue
            System.GC.SuppressFinalize(this);
        }

        private void Cleanup()
        {
            SherpaOnnxDestroyCtcGraph(Handle);

            // Don't permit the handle to be used again.
            _handle = new HandleRef(this, IntPtr.Zero);
        }

        private HandleRef _handle;
        public IntPtr Handle => _handle.Handle;

        [DllImport(Dll.Filename)]
        private static extern IntPtr SherpaOnnxCreateCtcGraph(byte[] filename);

        [DllImport(Dll.Filename)]
        private static extern void SherpaOnnxDestroyCtcGraph(IntPtr handle);
    }
}
