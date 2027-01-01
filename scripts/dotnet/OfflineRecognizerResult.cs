/// Copyright (c)  2024.5 by 东风破

using System;
using System.Runtime.InteropServices;

namespace SherpaOnnx
{

    public class OfflineRecognizerResult
    {
        public OfflineRecognizerResult(IntPtr handle)
        {
            Impl impl = (Impl)Marshal.PtrToStructure(handle, typeof(Impl));

            _text = NativeUtf8.Read(impl.Text);
            _tokens = NativeUtf8.ReadArray(impl.TokensArr, impl.Count);
            _segmentTexts = NativeUtf8.ReadArray(impl.SegmentTextsArr, impl.SegmentCount);

            // Marshal.Copy transfers these contiguous native float arrays in
            // one operation instead of copying each value in a managed loop.

            if (impl.Timestamps != IntPtr.Zero)
            {
                _timestamps = new float[impl.Count];
                if (impl.Count > 0)
                {
                    Marshal.Copy(impl.Timestamps, _timestamps, 0, impl.Count);
                }
            }

            if (impl.Durations != IntPtr.Zero)
            {
                _durations = new float[impl.Count];
                if (impl.Count > 0)
                {
                    Marshal.Copy(impl.Durations, _durations, 0, impl.Count);
                }
            }
        }

        // This struct mirrors SherpaOnnxOfflineRecognizerResult in c-api.h.
        // Field order and types must match the C layout exactly; a
        // Marshal.PtrToStructure on this struct reads raw memory from the C
        // side, so any deviation silently reads the wrong offsets. Note that
        // Durations sits near the end (after tokens_arr/json/lang/emotion/event),
        // not right after Tokens.
        [StructLayout(LayoutKind.Sequential)]
        struct Impl
        {
            public IntPtr Text;
            public IntPtr Timestamps;
            public int Count;
            public IntPtr Tokens;
            public IntPtr TokensArr;
            public IntPtr Json;
            public IntPtr Lang;
            public IntPtr Emotion;
            public IntPtr Event;
            public IntPtr Durations;
            public IntPtr YsLogProbs;
            public IntPtr SegmentTimestamps;
            public IntPtr SegmentDurations;
            public IntPtr SegmentTexts;
            public IntPtr SegmentTextsArr;
            public int SegmentCount;
        }

        private String _text;
        public String Text => _text;

        private String[] _tokens;
        public String[] Tokens => _tokens;

        private float[] _timestamps;
        public float[] Timestamps => _timestamps;

        private float[] _durations;
        public float[] Durations => _durations;

        private string[] _segmentTexts;

        /// <summary>Text for each recognized segment when segment timestamps are available.</summary>
        public string[] SegmentTexts => _segmentTexts;
    }
}
