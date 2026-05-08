import os
import json
import asyncio
import numpy as np
from dotenv import load_dotenv
from livekit import agents, rtc, api
from livekit.agents.stt import STT, SpeechStream, SpeechEvent, SpeechEventType, SpeechData
from livekit.agents.utils.audio import merge_frames, AudioBuffer
from vosk import Model, KaldiRecognizer

load_dotenv()

# 1. โหลดโมเดล Vosk ภาษาไทยจากโฟลเดอร์ท้องถิ่น
print("Loading Vosk Thai model from local 'model' folder...")
try:
    # อ่านโมเดลจากโฟลเดอร์ชื่อ model ในโปรเจกต์
    if not os.path.exists("model"):
        print("Error: 'model' folder not found. Please download and extract the model first.")
        raise FileNotFoundError("model folder missing")
    vosk_model = Model("model")
except Exception as e:
    print(f"Error: {e}")
    raise

print("Vosk Model loaded!")

class VoskSTT(STT):
    def __init__(self, model: Model):
        super().__init__(
            capabilities=agents.stt.STTCapabilities(
                streaming=True,           # Vosk รองรับ Streaming แท้ๆ
                interim_results=True,     # รองรับการแสดงผลระหว่างพูด
            )
        )
        self._model = model

    def _recognize_impl(self, buffer: AudioBuffer, **kwargs):
        # สำหรับโมเดลที่เป็น Streaming เราจะเน้นไปที่การสร้าง Stream แทน
        raise NotImplementedError("VoskSTT only supports streaming")

    def stream(self) -> "VoskSpeechStream":
        return VoskSpeechStream(self._model)

class VoskSpeechStream(SpeechStream):
    def __init__(self, model: Model):
        super().__init__(stt=None) # ส่ง None เพราะเราจัดการเอง
        self._recognizer = KaldiRecognizer(model, 16000)
        self._resampler = rtc.AudioResampler(48000, 16000) # แปลงเสียงเข้า 16k

    async def _run(self):
        # ดึง Audio Frame จาก Queue ที่ส่งเข้ามาทาง push_frame
        async for frame in self._input_ch:
            # 1. Resample เสียงให้เป็น 16kHz
            resampled = self._resampler.push(frame)
            for f in resampled:
                # 2. ส่งเสียงเข้า Vosk Recognizer (ต้องเป็น bytes)
                if self._recognizer.AcceptWaveform(f.data):
                    # จบประโยค (Final Result)
                    res = json.loads(self._recognizer.Result())
                    if res['text']:
                        self._event_ch.send_nowait(SpeechEvent(
                            type=SpeechEventType.FINAL_TRANSCRIPT,
                            alternatives=[SpeechData(text=res['text'], language="th")]
                        ))
                else:
                    # กำลังพูด (Partial/Interim Result)
                    res = json.loads(self._recognizer.PartialResult())
                    if res['partial']:
                        self._event_ch.send_nowait(SpeechEvent(
                            type=SpeechEventType.INTERIM_TRANSCRIPT,
                            alternatives=[SpeechData(text=res['partial'], language="th")]
                        ))

async def main():
    room = rtc.Room()
    
    @room.on("track_subscribed")
    def on_track_subscribed(track: rtc.RemoteTrack, publication: rtc.RemoteTrackPublication, participant: rtc.RemoteParticipant):
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            print(f"Subscribed to Vosk-STT for: {participant.identity}")
            asyncio.create_task(process_track(track))

    async def process_track(track: rtc.RemoteTrack):
        vosk_stt = VoskSTT(vosk_model)
        stt_stream = vosk_stt.stream()
        audio_stream = rtc.AudioStream(track)

        # จัดการผลลัพธ์จาก STT
        async def handle_stt():
            async for event in stt_stream:
                if event.type == SpeechEventType.FINAL_TRANSCRIPT:
                    print(f"[{participant.identity}] FINAL: {event.alternatives[0].text}")
                elif event.type == SpeechEventType.INTERIM_TRANSCRIPT:
                    # พิมพ์แบบไม่ขึ้นบรรทัดใหม่เพื่อให้เห็นฟีลลิ่งการสตรีม
                    print(f"\r[{participant.identity}] SPEAKING: {event.alternatives[0].text}", end="")

        asyncio.create_task(handle_stt())

        # ส่งเสียงเข้า STT
        async for audio_event in audio_stream:
            stt_stream.push_frame(audio_event.frame)
        
        stt_stream.end_input()

    # เชื่อมต่อเข้าห้อง (เปลี่ยนค่าใน .env ให้ถูกต้องด้วย)
    token = api.AccessToken(os.getenv('LIVEKIT_API_KEY'), os.getenv('LIVEKIT_API_SECRET')) \
        .with_grants(api.VideoGrants(room_join=True, room="wbh-aebc-aqz")) \
        .with_identity("Vosk-STT-Agent") \
        .to_jwt()

    await room.connect(os.getenv('LIVEKIT_URL'), token)
    print("✅ Vosk STT Joined room: wbh-aebc-aqz")
    
    # รันไปเรื่อยๆ จนกว่าจะกดปิด
    try:
        while True:
            await asyncio.sleep(1)
    except asyncio.CancelledError:
        await room.disconnect()

if __name__ == "__main__":
    asyncio.run(main())
