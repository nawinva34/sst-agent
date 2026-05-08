import asyncio
import os
import time
import numpy as np
from dotenv import load_dotenv

import sys
import ctypes

# เพิ่ม Path ให้ระบบหา libcublas.so.12 และ libcudnn.so เจอ (สำหรับรันบน GPU)
nvidia_base = os.path.join(os.path.dirname(sys.executable), "..", "lib", f"python{sys.version_info.major}.{sys.version_info.minor}", "site-packages", "nvidia")
cublas_lib = os.path.join(nvidia_base, "cublas", "lib", "libcublas.so.12")
cudnn_lib = os.path.join(nvidia_base, "cudnn", "lib", "libcudnn.so.9")

try:
    if os.path.exists(cublas_lib): ctypes.CDLL(cublas_lib)
    if os.path.exists(cudnn_lib): ctypes.CDLL(cudnn_lib)
except Exception as e:
    print(f"Warning: Failed to preload CUDA libraries: {e}")

from livekit import agents, rtc, api
from livekit.agents.stt import STT, SpeechEvent, SpeechEventType, SpeechData
from livekit.agents.utils.audio import merge_frames, AudioBuffer
from livekit.plugins import silero
from faster_whisper import WhisperModel

load_dotenv()

# กำหนดห้องที่ต้องการให้ Agent เข้าไปทำงาน
TARGET_ROOM = "wbh-aebc-aqz"

# โหลดโมเดล Faster-Whisper ตัวท็อป (large-v3) ลง GPU
# ใช้ int8_float16 เพื่อให้รันบนการ์ดจอแรม 4GB ได้และยังแม่นยำสูง
print("Loading Faster-Whisper model ('large-v3') on GPU (int8 optimized)...")
whisper_model = WhisperModel("large-v3", device="cuda", compute_type="int8_float16")
print("Model loaded successfully!")

class LocalWhisperSTT(STT):
    def __init__(self, model: WhisperModel):
        super().__init__(
            capabilities=agents.stt.STTCapabilities(
                streaming=False,
                interim_results=False,
            )
        )
        self._model = model

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        **kwargs,
    ) -> SpeechEvent:
        # รวมเฟรมเสียง (หากเป็น list) 
        if isinstance(buffer, list):
            frame = merge_frames(buffer)
        else:
            frame = buffer

        # Whisper ต้องการเสียงที่ 16kHz หากเสียงเข้ามา 48kHz ต้องทำการแปลง (Resample)
        if frame.sample_rate != 16000:
            resampler = rtc.AudioResampler(
                input_rate=frame.sample_rate, 
                output_rate=16000,
                num_channels=frame.num_channels
            )
            resampled_frames = resampler.push(frame)
            resampled_frames.extend(resampler.flush())
            if not resampled_frames:
                return SpeechEvent(type=SpeechEventType.FINAL_TRANSCRIPT, alternatives=[SpeechData(text="", language="th")])
            frame = merge_frames(resampled_frames)

        # แปลงข้อมูล PCM 16-bit เป็น float32 ให้อยู่ในช่วง [-1.0, 1.0]
        arr = np.frombuffer(frame.data, dtype=np.int16).astype(np.float32) / 32768.0
        
        # ปรับให้เป็น Mono (ช่องเสียงเดียว)
        if frame.num_channels > 1:
            arr = arr.reshape(-1, frame.num_channels).mean(axis=1)
        
        # Whisper model เป็นแบบ sync จึงใช้ run_in_executor เพื่อไม่ให้บล็อก Event Loop
        loop = asyncio.get_event_loop()
        def _transcribe():
            # ปรับแต่งเพื่อความแม่นยำสูงสุด:
            # 1. beam_size=5 ช่วยให้โมเดลคิดรอบคอบขึ้น (ดีกว่า beam_size=1)
            # 2. initial_prompt ช่วยปูบริบทภาษาไทยให้โมเดลไม่หลงทาง
            segments, _ = self._model.transcribe(
                arr, 
                language="th", 
                beam_size=5, 
                initial_prompt="การประชุมนี้เป็นภาษาไทย พูดคุยเกี่ยวกับเทคโนโลยี การพัฒนาซอฟต์แวร์ และการถอดความเสียงแบบเรียลไทม์",
                best_of=5,
                repetition_penalty=1.1
            )
            return " ".join([s.text for s in segments])
        
        text = await loop.run_in_executor(None, _transcribe)
        
        return SpeechEvent(
            type=SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[SpeechData(text=text.strip(), language="th")],
        )

async def main():
    print(f"Connecting directly to room: {TARGET_ROOM}...")
    
    # 1. สร้าง Token สำหรับเข้าห้องด้วยตัวเอง (จำลองตัวเป็น Client คนนึง)
    token = api.AccessToken(os.getenv("LIVEKIT_API_KEY"), os.getenv("LIVEKIT_API_SECRET")) \
        .with_identity("stt-bot") \
        .with_name("STT Bot") \
        .with_grants(api.VideoGrants(room_join=True, room=TARGET_ROOM)) \
        .to_jwt()

    room = rtc.Room()

    @room.on("track_subscribed")
    def on_track_subscribed(track: rtc.Track, publication: rtc.RemoteTrackPublication, participant: rtc.RemoteParticipant):
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            print(f"Subscribed to audio track from: {participant.identity}")
            asyncio.create_task(process_track(track, participant.identity))

    async def process_track(track: rtc.RemoteTrack, participant_identity: str):
        # 1. โหลด Silero VAD สำหรับดักจับว่าผู้ใช้เริ่ม/หยุดพูดตอนไหน
        vad = silero.VAD.load(
            min_speech_duration=0.1,
            min_silence_duration=0.5,
        )
        vad_stream = vad.stream()
        
        # 2. สร้าง Custom STT ของเรา
        local_stt = LocalWhisperSTT(whisper_model)
        
        # 3. ใช้ StreamAdapter ครอบ STT กับ VAD
        stt_adapter = agents.stt.StreamAdapter(stt=local_stt, vad=vad)
        stt_stream = stt_adapter.stream()
        audio_stream = rtc.AudioStream(track)

        async with asyncio.TaskGroup() as tg:
            stt_task = tg.create_task(process_stt_stream(stt_stream, participant_identity))

            async for audio_event in audio_stream:
                stt_stream.push_frame(audio_event.frame)

            stt_stream.end_input()
            await stt_task

    async def process_stt_stream(stream, participant_identity: str):
        try:
            async for event in stream:
                if event.type == SpeechEventType.FINAL_TRANSCRIPT:
                    text = event.alternatives[0].text.strip()
                    if text:
                        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
                        log_msg = f"[{timestamp}] {participant_identity}: {text}"
                        print(log_msg)
                        
                        with open("meeting_transcripts.txt", "a", encoding="utf-8") as f:
                            f.write(log_msg + "\n")
        finally:
            await stream.aclose()

    # 2. เชื่อมต่อเข้าห้อง
    await room.connect(os.getenv("LIVEKIT_URL"), token)
    print(f"✅ Successfully joined room: {TARGET_ROOM}!")

    # ทำให้รันค้างไว้จนกว่าจะกด Ctrl+C
    try:
        await asyncio.Event().wait()
    except asyncio.exceptions.CancelledError:
        pass
    finally:
        await room.disconnect()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nAgent stopped.")
