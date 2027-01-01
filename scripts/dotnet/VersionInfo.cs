/// Copyright (c)  2025  Xiaomi Corporation (authors: Fangjun Kuang)
using System;
using System.Runtime.InteropServices;


namespace SherpaOnnx
{
    public class VersionInfo
    {
        public static String Version
        {
          get
          {
            IntPtr p = SherpaOnnxGetVersionStr();

            return NativeUtf8.Read(p);
          }
        }

        public static String GitSha1
        {
          get
          {
            IntPtr p = SherpaOnnxGetGitSha1();

            return NativeUtf8.Read(p);
          }
        }

        public static String GitDate
        {
          get
          {
            IntPtr p = SherpaOnnxGetGitDate();

            return NativeUtf8.Read(p);
          }
        }

        /// <summary>
        /// Return the onnxruntime version string used by the library.
        /// </summary>
        public static String OnnxruntimeVersion
        {
          get
          {
            IntPtr p = SherpaOnnxGetOnnxruntimeVersionStr();

            return NativeUtf8.Read(p);
          }
        }


        [DllImport(Dll.Filename)]
        private static extern IntPtr SherpaOnnxGetVersionStr();

        [DllImport(Dll.Filename)]
        private static extern IntPtr SherpaOnnxGetGitSha1();

        [DllImport(Dll.Filename)]
        private static extern IntPtr SherpaOnnxGetGitDate();

        [DllImport(Dll.Filename)]
        private static extern IntPtr SherpaOnnxGetOnnxruntimeVersionStr();
    }
}
