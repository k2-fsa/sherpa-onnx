/// Copyright (c)  2023  Xiaomi Corporation (authors: Fangjun Kuang)
/// Copyright (c)  2023 by manyeyes
/// Copyright (c)  2024.5 by 东风破
using System;
using System.Runtime.InteropServices;

namespace SherpaOnnx
{

    public class OnlineStream : IDisposable
    {
        public OnlineStream(IntPtr p)
        {
            _handle = new HandleRef(this, p);
        }

        public void AcceptWaveform(int sampleRate, float[] samples)
        {
            SherpaOnnxOnlineStreamAcceptWaveform(Handle, sampleRate, samples, samples.Length);
        }

        public void InputFinished()
        {
            SherpaOnnxOnlineStreamInputFinished(Handle);
        }

        public void SetOption(string key, string value)
        {
            SherpaOnnxOnlineStreamSetOption(Handle, key, value);
        }

        public string GetOption(string key)
        {
            IntPtr p = SherpaOnnxOnlineStreamGetOption(Handle, key);
            return Marshal.PtrToStringAnsi(p) ?? "";
        }

        public bool HasOption(string key)
        {
            return SherpaOnnxOnlineStreamHasOption(Handle, key) == 1;
        }

        /// Get the log probs of the last decoded chunk of a streaming CTC
        /// model. Returns one array per output frame, or an empty array if
        /// there are none.
        ///
        /// Call SetOption("return_ctc_log_probs", "1") before decoding. Not
        /// supported with RKNN.
        public float[][] GetCtcLogProbs()
        {
            IntPtr p = SherpaOnnxOnlineStreamGetCtcLogProbs(Handle, out int numFrames, out int vocabSize);

            float[][] ans = new float[numFrames][];
            unsafe
            {
                for (int i = 0; i < numFrames; ++i)
                {
                    // IntPtr.Add() does not support net20
                    IntPtr frame = new IntPtr((float*)p + i * vocabSize);
                    ans[i] = new float[vocabSize];
                    Marshal.Copy(frame, ans[i], 0, vocabSize);
                }
            }

            // The stream owns p, so keep it alive until the copy is done
            GC.KeepAlive(this);
            return ans;
        }

        ~OnlineStream()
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
            SherpaOnnxDestroyOnlineStream(Handle);

            // Don't permit the handle to be used again.
            _handle = new HandleRef(this, IntPtr.Zero);
        }

        private HandleRef _handle;
        public IntPtr Handle => _handle.Handle;

        [DllImport(Dll.Filename)]
        private static extern void SherpaOnnxDestroyOnlineStream(IntPtr handle);

        [DllImport(Dll.Filename)]
        private static extern void SherpaOnnxOnlineStreamAcceptWaveform(IntPtr handle, int sampleRate, float[] samples, int n);

        [DllImport(Dll.Filename)]
        private static extern void SherpaOnnxOnlineStreamInputFinished(IntPtr handle);

        [DllImport(Dll.Filename)]
        private static extern void SherpaOnnxOnlineStreamSetOption(IntPtr handle, [MarshalAs(UnmanagedType.LPStr)] string key, [MarshalAs(UnmanagedType.LPStr)] string value);

        [DllImport(Dll.Filename)]
        private static extern IntPtr SherpaOnnxOnlineStreamGetOption(IntPtr handle, [MarshalAs(UnmanagedType.LPStr)] string key);

        [DllImport(Dll.Filename)]
        private static extern int SherpaOnnxOnlineStreamHasOption(IntPtr handle, [MarshalAs(UnmanagedType.LPStr)] string key);

        [DllImport(Dll.Filename)]
        private static extern IntPtr SherpaOnnxOnlineStreamGetCtcLogProbs(IntPtr handle, out int numFrames, out int vocabSize);
    }

}
