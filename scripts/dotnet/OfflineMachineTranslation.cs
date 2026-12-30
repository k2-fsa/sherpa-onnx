// SPDX-License-Identifier: Apache-2.0

using System;
using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    /// <summary>
    /// Invoked synchronously after decoding each chunk. Progress is in [0, 1].
    /// Return false to stop before the next chunk. The chunk is a managed
    /// snapshot and may be retained. A chunk can reach its token limit without EOS.
    /// Do not call the translator or mutate/dispose its stream from the callback.
    /// </summary>
    public delegate bool OfflineMachineTranslationCallback(
        OfflineTranslationChunkResult chunk, float progress);

    /// <summary>
    /// Reusable offline machine translation engine. Instances and their streams
    /// are not thread-safe; serialize access and dispose streams before the engine.
    /// </summary>
    public class OfflineMachineTranslation : IDisposable
    {
        public OfflineMachineTranslation(OfflineMachineTranslationConfig config)
        {
            // The C API copies the configuration during construction. Pin UTF-8
            // buffers until it returns; LPStr uses the ANSI code page on Windows.
            // Explicit buffers also support the older .NET Framework targets.
            var handles = new GCHandle[6];
            IntPtr h;
            try
            {
                var native = new NativeConfig();
                native.Model.VoxNexus.Encoder = PinUtf8(config.Model.VoxNexus.Encoder, ref handles[0]);
                native.Model.VoxNexus.Decoder = PinUtf8(config.Model.VoxNexus.Decoder, ref handles[1]);
                native.Model.VoxNexus.Tokenizer = PinUtf8(config.Model.VoxNexus.Tokenizer, ref handles[2]);
                native.Model.NumThreads = config.Model.NumThreads;
                native.Model.Provider = PinUtf8(config.Model.Provider, ref handles[3]);
                native.Model.Debug = config.Model.Debug;
                native.SourceLanguage = PinUtf8(config.SourceLanguage, ref handles[4]);
                native.TargetLanguage = PinUtf8(config.TargetLanguage, ref handles[5]);
                native.MaxSourceTokens = config.MaxSourceTokens;
                native.MaxNewTokens = config.MaxNewTokens;
                native.SplitText = config.SplitText;
                h = SherpaOnnxCreateOfflineMachineTranslation(ref native);
            }
            finally
            {
                foreach (var handle in handles)
                {
                    if (handle.IsAllocated)
                    {
                        handle.Free();
                    }
                }
            }
            if (h == IntPtr.Zero)
            {
                throw new ArgumentException(
                    "Failed to create the offline translator. See stderr for details.");
            }
            _handle = new HandleRef(this, h);
        }

        public OfflineTextStream CreateStream()
        {
            CheckAvailable();
            IntPtr p = SherpaOnnxOfflineMachineTranslationCreateStream(_handle);
            if (p == IntPtr.Zero)
            {
                throw new InvalidOperationException("Failed to create a translation stream.");
            }
            lock (_lifetimeSync)
            {
                ++_numStreams;
            }
            return new OfflineTextStream(this, p);
        }

        /// <summary>
        /// Decode the source assigned to stream, optionally reporting each chunk.
        /// Read stream.Result or stream.GetResultAsJson() after the call.
        /// Callback exceptions are reported after returning from the native call.
        /// </summary>
        public void TranslateStream(OfflineTextStream stream,
            OfflineMachineTranslationCallback callback = null)
        {
            CheckAvailable();
            if (stream == null)
            {
                throw new ArgumentNullException("stream");
            }
            if (stream.Owner != this)
            {
                throw new ArgumentException("Stream belongs to a different translator.", "stream");
            }

            HandleRef streamHandle = stream.BeginTranslation();
            _translating = true;
            Exception callbackError = null;
            NativeCallback nativeCallback = null;
            try
            {
                if (callback != null)
                {
                    nativeCallback = delegate(IntPtr chunk, float progress, IntPtr userData)
                    {
                        // Managed exceptions must not unwind through the C ABI.
                        try
                        {
                            return callback(new OfflineTranslationChunkResult(chunk), progress) ? 1 : 0;
                        }
                        catch (Exception e)
                        {
                            callbackError = e;
                            return 0;
                        }
                    };
                }
                SherpaOnnxOfflineMachineTranslationTranslateStream(
                    _handle, streamHandle, nativeCallback, IntPtr.Zero);
            }
            finally
            {
                GC.KeepAlive(nativeCallback);
                _translating = false;
                stream.EndTranslation();
            }
            if (callbackError != null)
            {
                throw new InvalidOperationException("Machine translation callback failed.", callbackError);
            }
        }

        private void CheckAvailable()
        {
            if (_disposed)
            {
                throw new ObjectDisposedException("OfflineMachineTranslation");
            }
            if (_translating)
            {
                throw new InvalidOperationException("A translation is already in progress.");
            }
        }

        internal void ReleaseStream()
        {
            lock (_lifetimeSync)
            {
                --_numStreams;
                ReleaseIfUnused();
            }
        }

        private void ReleaseIfUnused()
        {
            // Native streams must be destroyed before their translator, including
            // when a caller disposes a translator early or relies on finalization.
            if (_disposed && _numStreams == 0 && _handle.Handle != IntPtr.Zero)
            {
                SherpaOnnxDestroyOfflineMachineTranslation(_handle.Handle);
                _handle = new HandleRef(this, IntPtr.Zero);
            }
        }

        public void Dispose()
        {
            if (_translating)
            {
                throw new InvalidOperationException("Cannot dispose the translator during translation.");
            }
            lock (_lifetimeSync)
            {
                _disposed = true;
                ReleaseIfUnused();
            }
            GC.SuppressFinalize(this);
        }

        ~OfflineMachineTranslation()
        {
            lock (_lifetimeSync)
            {
                _disposed = true;
                ReleaseIfUnused();
            }
        }

        // Stream finalizers may release streams while the caller creates or
        // disposes another stream. Protect the native engine's lifetime count.
        private readonly object _lifetimeSync = new object();
        private HandleRef _handle;
        private int _numStreams;
        private bool _disposed;
        private bool _translating;

        private static IntPtr PinUtf8(string value, ref GCHandle handle)
        {
            if (value == null)
            {
                return IntPtr.Zero;
            }
            handle = GCHandle.Alloc(TranslationUtf8.Encode(value), GCHandleType.Pinned);
            return handle.AddrOfPinnedObject();
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct NativeVoxNexusModelConfig
        {
            public IntPtr Encoder;
            public IntPtr Decoder;
            public IntPtr Tokenizer;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct NativeModelConfig
        {
            public NativeVoxNexusModelConfig VoxNexus;
            public int NumThreads;
            public IntPtr Provider;
            public int Debug;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct NativeConfig
        {
            public NativeModelConfig Model;
            public IntPtr SourceLanguage;
            public IntPtr TargetLanguage;
            public int MaxSourceTokens;
            public int MaxNewTokens;
            public int SplitText;
        }

        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        private delegate int NativeCallback(IntPtr chunk, float progress, IntPtr userData);

        [DllImport(Dll.Filename, CallingConvention = CallingConvention.Cdecl)]
        private static extern IntPtr SherpaOnnxCreateOfflineMachineTranslation(
            ref NativeConfig config);

        [DllImport(Dll.Filename, CallingConvention = CallingConvention.Cdecl)]
        private static extern void SherpaOnnxDestroyOfflineMachineTranslation(IntPtr handle);

        [DllImport(Dll.Filename, CallingConvention = CallingConvention.Cdecl)]
        private static extern IntPtr SherpaOnnxOfflineMachineTranslationCreateStream(HandleRef handle);

        [DllImport(Dll.Filename, CallingConvention = CallingConvention.Cdecl)]
        private static extern void SherpaOnnxOfflineMachineTranslationTranslateStream(
            HandleRef handle, HandleRef stream, NativeCallback callback, IntPtr userData);
    }
}
