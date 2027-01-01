/// Copyright (c)  2024  Xiaomi Corporation (authors: Fangjun Kuang)
using System;
using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    public class VoiceActivityDetector : IDisposable
    {
        public VoiceActivityDetector(VadModelConfig config, float bufferSizeInSeconds)
        {
            NativeStringMarshalling.CheckConfigStrings(config);
            IntPtr h = SherpaOnnxCreateVoiceActivityDetector(ref config, bufferSizeInSeconds);
            _handle = new HandleRef(this, h);
            _defaultStream = CreateStream();
        }

        public int SampleRate => SherpaOnnxVoiceActivityDetectorSampleRate(_handle.Handle);

        // Keep the original detector-level C# shape while implementing it
        // with an owned stream and the non-deprecated per-stream C API.
        public void AcceptWaveform(float[] samples)
        {
            _defaultStream.AcceptWaveform(SampleRate, samples);
            while (IsReady(_defaultStream))
            {
                Process(_defaultStream);
            }
        }

        public bool IsEmpty()
        {
            return IsEmpty(_defaultStream);
        }

        public bool IsSpeechDetected()
        {
            return IsSpeechDetected(_defaultStream);
        }

        public void Pop()
        {
            Pop(_defaultStream);
        }

        public SpeechSegment Front()
        {
            return Front(_defaultStream);
        }

        /// <summary>
        /// Returns a copy of the current speech segment from the default stream,
        /// or null when there are no current speech samples.
        /// </summary>
        public SpeechSegment CurrentSegment()
        {
            return CurrentSegment(_defaultStream);
        }

        public void Clear()
        {
            SherpaOnnxVoiceActivityDetectorClearWithStream(_handle.Handle, _defaultStream.Handle);
        }

        public void Reset()
        {
            SherpaOnnxVoiceActivityDetectorResetWithStream(_handle.Handle, _defaultStream.Handle);
        }

        public void Flush()
        {
            Flush(_defaultStream);
        }

        public OnlineStream CreateStream()
        {
            return new OnlineStream(SherpaOnnxVoiceActivityDetectorCreateStream(_handle.Handle));
        }

        public bool IsReady(OnlineStream stream)
        {
            return SherpaOnnxVoiceActivityDetectorIsReady(_handle.Handle, stream.Handle) == 1;
        }

        public void Process(OnlineStream stream)
        {
            SherpaOnnxVoiceActivityDetectorProcess(_handle.Handle, stream.Handle);
        }

        public bool IsEmpty(OnlineStream stream)
        {
            return SherpaOnnxVoiceActivityDetectorEmptyWithStream(_handle.Handle, stream.Handle) == 1;
        }

        public bool IsSpeechDetected(OnlineStream stream)
        {
            return SherpaOnnxVoiceActivityDetectorDetectedWithStream(_handle.Handle, stream.Handle) == 1;
        }

        public void Pop(OnlineStream stream)
        {
            SherpaOnnxVoiceActivityDetectorPopWithStream(_handle.Handle, stream.Handle);
        }

        public SpeechSegment Front(OnlineStream stream)
        {
            IntPtr p = SherpaOnnxVoiceActivityDetectorFrontWithStream(_handle.Handle, stream.Handle);
            SpeechSegment segment = new SpeechSegment(p);
            SherpaOnnxDestroySpeechSegment(p);
            return segment;
        }

        /// <summary>
        /// Returns a copy of the current speech segment from a stream, or null
        /// when there are no current speech samples.
        /// </summary>
        public SpeechSegment CurrentSegment(OnlineStream stream)
        {
            IntPtr p = SherpaOnnxVoiceActivityDetectorCurrentSegmentWithStream(
                _handle.Handle, stream.Handle);
            if (p == IntPtr.Zero)
            {
                return null;
            }

            SpeechSegment segment = new SpeechSegment(p);
            SherpaOnnxDestroySpeechSegment(p);
            return segment;
        }

        public void Flush(OnlineStream stream)
        {
            SherpaOnnxVoiceActivityDetectorFlushWithStream(_handle.Handle, stream.Handle);
        }

        public void Reset(OnlineStream stream)
        {
            SherpaOnnxVoiceActivityDetectorResetWithStream(_handle.Handle, stream.Handle);
        }

        public void Clear(OnlineStream stream)
        {
            SherpaOnnxVoiceActivityDetectorClearWithStream(_handle.Handle, stream.Handle);
        }

        public void Dispose()
        {
            if (_defaultStream != null)
            {
                _defaultStream.Dispose();
            }
            Cleanup();
            // Prevent the object from being placed on the
            // finalization queue
            System.GC.SuppressFinalize(this);
        }

        ~VoiceActivityDetector()
        {
            if (_defaultStream != null)
            {
                _defaultStream.Dispose();
            }
            Cleanup();
        }

        private void Cleanup()
        {
            SherpaOnnxDestroyVoiceActivityDetector(_handle.Handle);

            // Don't permit the handle to be used again.
            _handle = new HandleRef(this, IntPtr.Zero);
        }

        private HandleRef _handle;
        private OnlineStream _defaultStream;

        [DllImport(Dll.Filename)]
        private static extern IntPtr SherpaOnnxCreateVoiceActivityDetector(ref VadModelConfig config, float bufferSizeInSeconds);

        [DllImport(Dll.Filename)]
        private static extern int SherpaOnnxVoiceActivityDetectorSampleRate(IntPtr handle);

        [DllImport(Dll.Filename)]
        private static extern IntPtr SherpaOnnxVoiceActivityDetectorCreateStream(IntPtr handle);

        [DllImport(Dll.Filename)]
        private static extern int SherpaOnnxVoiceActivityDetectorIsReady(IntPtr handle, IntPtr stream);

        [DllImport(Dll.Filename)]
        private static extern void SherpaOnnxVoiceActivityDetectorProcess(IntPtr handle, IntPtr stream);

        [DllImport(Dll.Filename)]
        private static extern int SherpaOnnxVoiceActivityDetectorEmptyWithStream(IntPtr handle, IntPtr stream);

        [DllImport(Dll.Filename)]
        private static extern int SherpaOnnxVoiceActivityDetectorDetectedWithStream(IntPtr handle, IntPtr stream);

        [DllImport(Dll.Filename)]
        private static extern void SherpaOnnxVoiceActivityDetectorPopWithStream(IntPtr handle, IntPtr stream);

        [DllImport(Dll.Filename)]
        private static extern IntPtr SherpaOnnxVoiceActivityDetectorFrontWithStream(IntPtr handle, IntPtr stream);

        [DllImport(Dll.Filename)]
        private static extern IntPtr SherpaOnnxVoiceActivityDetectorCurrentSegmentWithStream(
            IntPtr handle, IntPtr stream);

        [DllImport(Dll.Filename)]
        private static extern void SherpaOnnxVoiceActivityDetectorFlushWithStream(IntPtr handle, IntPtr stream);

        [DllImport(Dll.Filename)]
        private static extern void SherpaOnnxVoiceActivityDetectorClearWithStream(IntPtr handle, IntPtr stream);

        [DllImport(Dll.Filename)]
        private static extern void SherpaOnnxVoiceActivityDetectorResetWithStream(IntPtr handle, IntPtr stream);

        [DllImport(Dll.Filename)]
        private static extern void SherpaOnnxDestroyVoiceActivityDetector(IntPtr handle);

        [DllImport(Dll.Filename)]
        private static extern void SherpaOnnxDestroySpeechSegment(IntPtr segment);
    }
}
