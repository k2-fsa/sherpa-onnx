/// Copyright (c)  2024.5 by 东风破

using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;

namespace SherpaOnnx
{
    public class OfflineRecognizer : IDisposable
    {
        public OfflineRecognizer(OfflineRecognizerConfig config)
        {
            IntPtr h;
            using (NativeConfig native = new NativeConfig(config))
            {
                h = SherpaOnnxCreateOfflineRecognizer(native.Ptr);
            }
            _handle = new HandleRef(this, h);
        }

        public void SetConfig(OfflineRecognizerConfig config)
        {
            using (NativeConfig native = new NativeConfig(config))
            {
                SherpaOnnxOfflineRecognizerSetConfig(_handle.Handle, native.Ptr);
            }
        }

        public OfflineStream CreateStream()
        {
            IntPtr p = SherpaOnnxCreateOfflineStream(_handle.Handle);
            return new OfflineStream(p);
        }

        public void Decode(OfflineStream stream)
        {
            Decode(_handle.Handle, stream.Handle);
        }

        // The caller should ensure all passed streams are ready for decoding.
        public void Decode(IEnumerable<OfflineStream> streams)
        {
            // TargetFramework=net20 does not support System.Linq
            // IntPtr[] ptrs = streams.Select(s => s.Handle).ToArray();
            List<IntPtr> list = new List<IntPtr>();
            foreach (OfflineStream s in streams)
            {
              list.Add(s.Handle);
            }
            IntPtr[] ptrs = list.ToArray();
            Decode(_handle.Handle, ptrs, ptrs.Length);
        }

        public void Dispose()
        {
            Cleanup();
            // Prevent the object from being placed on the
            // finalization queue
            System.GC.SuppressFinalize(this);
        }

        ~OfflineRecognizer()
        {
            Cleanup();
        }

        private void Cleanup()
        {
            SherpaOnnxDestroyOfflineRecognizer(_handle.Handle);

            // Don't permit the handle to be used again.
            _handle = new HandleRef(this, IntPtr.Zero);
        }

        private HandleRef _handle;

        // Marshals OfflineRecognizerConfig to native memory, sending
        // ModelConfig.TokensBuf as UTF-8 bytes. The LPStr marshaling of the
        // struct would otherwise encode non-ASCII tokens with the system ANSI
        // code page on Windows.
        private sealed class NativeConfig : IDisposable
        {
            private IntPtr _config;
            private IntPtr _tokensBuf;

            public NativeConfig(OfflineRecognizerConfig config)
            {
                string tokensBuf = config.ModelConfig.TokensBuf;
                bool hasTokensBuf = !string.IsNullOrEmpty(tokensBuf);

                OfflineRecognizerConfig managed = config;
                if (hasTokensBuf)
                {
                    // Keep the string marshaler from allocating an ANSI copy.
                    managed.ModelConfig.TokensBuf = null;
                    managed.ModelConfig.TokensBufSize = 0;
                }

                int size = Marshal.SizeOf(typeof(OfflineRecognizerConfig));
                _config = Marshal.AllocHGlobal(size);
                try
                {
                    Marshal.StructureToPtr(managed, _config, false);
                }
                catch
                {
                    Marshal.FreeHGlobal(_config);
                    _config = IntPtr.Zero;
                    throw;
                }

                if (hasTokensBuf)
                {
                    byte[] bytes = Encoding.UTF8.GetBytes(tokensBuf);
                    _tokensBuf = Marshal.AllocHGlobal(bytes.Length + 1);
                    Marshal.Copy(bytes, 0, _tokensBuf, bytes.Length);
                    Marshal.WriteByte(_tokensBuf, bytes.Length, 0);

                    int modelOffset = (int)Marshal.OffsetOf(
                        typeof(OfflineRecognizerConfig), "ModelConfig");
                    int bufOffset = (int)Marshal.OffsetOf(
                        typeof(OfflineModelConfig), "TokensBuf");
                    int sizeOffset = (int)Marshal.OffsetOf(
                        typeof(OfflineModelConfig), "TokensBufSize");
                    Marshal.WriteIntPtr(_config, modelOffset + bufOffset, _tokensBuf);
                    Marshal.WriteInt32(_config, modelOffset + sizeOffset, bytes.Length);
                }
            }

            public IntPtr Ptr
            {
                get { return _config; }
            }

            public void Dispose()
            {
                if (_config != IntPtr.Zero)
                {
                    if (_tokensBuf != IntPtr.Zero)
                    {
                        int modelOffset = (int)Marshal.OffsetOf(
                            typeof(OfflineRecognizerConfig), "ModelConfig");
                        int bufOffset = (int)Marshal.OffsetOf(
                            typeof(OfflineModelConfig), "TokensBuf");
                        Marshal.WriteIntPtr(_config, modelOffset + bufOffset, IntPtr.Zero);
                    }
                    Marshal.DestroyStructure(_config, typeof(OfflineRecognizerConfig));
                    Marshal.FreeHGlobal(_config);
                    _config = IntPtr.Zero;
                }

                if (_tokensBuf != IntPtr.Zero)
                {
                    Marshal.FreeHGlobal(_tokensBuf);
                    _tokensBuf = IntPtr.Zero;
                }
            }
        }

        [DllImport(Dll.Filename)]
        private static extern IntPtr SherpaOnnxCreateOfflineRecognizer(IntPtr config);

        [DllImport(Dll.Filename)]
        private static extern void SherpaOnnxOfflineRecognizerSetConfig(IntPtr handle, IntPtr config);

        [DllImport(Dll.Filename)]
        private static extern void SherpaOnnxDestroyOfflineRecognizer(IntPtr handle);

        [DllImport(Dll.Filename)]
        private static extern IntPtr SherpaOnnxCreateOfflineStream(IntPtr handle);

        [DllImport(Dll.Filename, EntryPoint = "SherpaOnnxDecodeOfflineStream")]
        private static extern void Decode(IntPtr handle, IntPtr stream);

        [DllImport(Dll.Filename, EntryPoint = "SherpaOnnxDecodeMultipleOfflineStreams")]
        private static extern void Decode(IntPtr handle, IntPtr[] streams, int n);
    }

}
