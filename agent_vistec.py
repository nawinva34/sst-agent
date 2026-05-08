import os
import asyncio
import torch
import numpy as np
from dotenv import load_dotenv
from livekit import agents, rtc, api
from livekit.agents.stt import STT, SpeechEvent, SpeechEventType, SpeechData
from livekit.agents.utils.audio import merge_frames, AudioBuffer
from livekit.plugins import silero
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

load_dotenv()

# 1. โหลดโมเดล VISTEC (wav2vec2-large-xlsr-53-th)
print("Loading VISTEC Wav2Vec2 model (airesearch/wav2vec2-large-xlsr-53-th)...")
model_name = "airesearch/wav2vec2-large-xlsr-53-th"
processor = Wav2Vec2Processor.from_pretrained(model_name)
model = Wav2Vec2ForCTC.from_pretrained(model_name)

# ย้ายไป GPU ถ้ามี
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print(f"Model loaded on {device}!")

class VistecSTT(STT):
    def __init__(self):
        super().__init__(
            capabilities=agents.stt.STTCapabilities(
                streaming=False,
                interim_results=False,
            )
        )

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        **kwargs,
    ) -> SpeechEvent:
        if isinstance(buffer, list):
            frame = merge_frames(buffer)
        else:
            frame = buffer

        # แปลงเป็น 16kHz
        if frame.sample_rate != 16000:
            resampler = rtc.AudioResampler(frame.sample_rate, 16000)
            resampled_frames = resampler.push(frame)
            resampled_frames.extend(resampler.flush())
            frame = merge_frames(resampled_frames)

        # เตรียมข้อมูลสำหรับ Model
        audio_array = np.frombuffer(frame.data, dtype=np.int16).astype(np.float32) / 32768.0
        if frame.num_channels > 1:
            audio_array = audio_array.reshape(-1, frame.num_channels).mean(axis=1)

        # รันการถอดความ
        loop = asyncio.get_event_loop()
        def _inference():
            inputs = processor(audio_array, sampling_rate=16000, return_tensors="pt", padding=True)
            with torch.no_grad():
                logits = model(inputs.input_values.to(device)).logits
            
            predicted_ids = torch.argmax(logits, dim=-1)
            transcription = processor.batch_decode(predicted_ids)[0]
            return transcription

        text = await loop.run_in_executor(None, _inference)

        return SpeechEvent(
            type=SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[SpeechData(text=text.replace("[PAD]", "").strip(), language="th")],
        )

async def main():
    room = rtc.Room()
    
    @room.on("track_subscribed")
    def on_track_subscribed(track: rtc.RemoteTrack, publication: rtc.RemoteTrackPublication, participant: rtc.RemoteParticipant):
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            print(f"Subscribed to VISTEC-STT for: {participant.identity}")
            asyncio.create_task(process_track(track, participant))

    async def process_track(track: rtc.RemoteTrack, participant: rtc.RemoteParticipant):
        vistec_stt = VistecSTT()
        vad = silero.VAD.load(min_speech_duration=0.1, min_silence_duration=0.5)
        stt_adapter = agents.stt.StreamAdapter(stt=vistec_stt, vad=vad)
        stt_stream = stt_adapter.stream()
        audio_stream = rtc.AudioStream(track)

        # จัดการผลลัพธ์จาก STT
        async def handle_stt():
            async for event in stt_stream:
                if event.type == SpeechEventType.FINAL_TRANSCRIPT:
                    print(f"[{participant.identity}]: {event.alternatives[0].text}")

        asyncio.create_task(handle_stt())

        async for audio_event in audio_stream:
            stt_stream.push_frame(audio_event.frame)
        stt_stream.end_input()

    token = api.AccessToken(os.getenv('LIVEKIT_API_KEY'), os.getenv('LIVEKIT_API_SECRET')) \
        .with_grants(api.VideoGrants(room_join=True, room="wbh-aebc-aqz")) \
        .with_identity("Vistec-Agent") \
        .to_jwt()

    await room.connect(os.getenv('LIVEKIT_URL'), token)
    print("✅ VISTEC STT Joined room: wbh-aebc-aqz")
    
    try:
        while True:
            await asyncio.sleep(1)
    except asyncio.CancelledError:
        await room.disconnect()

if __name__ == "__main__":
    asyncio.run(main())
