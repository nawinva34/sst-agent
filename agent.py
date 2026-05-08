import asyncio
import os
import time
from dotenv import load_dotenv

from livekit import agents, rtc, api
from livekit.agents.stt import SpeechEventType
from livekit.plugins import deepgram, silero

load_dotenv()

TARGET_ROOM = "wbh-aebc-aqz"

# Keep strong references to background tasks to prevent premature GC
_background_tasks: set[asyncio.Task] = set()


async def main():
    print(f"Connecting directly to room: {TARGET_ROOM}...")

    token = (
        api.AccessToken(os.getenv("LIVEKIT_API_KEY"), os.getenv("LIVEKIT_API_SECRET"))
        .with_identity("stt-bot")
        .with_name("STT Bot")
        .with_grants(api.VideoGrants(room_join=True, room=TARGET_ROOM))
        .to_jwt()
    )

    room = rtc.Room()

    @room.on("track_subscribed")
    def on_track_subscribed(
        track: rtc.Track,
        publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ):
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            print(f"Subscribed to audio track from: {participant.identity}")
            task = asyncio.create_task(process_track(track, participant.identity))
            _background_tasks.add(task)
            task.add_done_callback(_background_tasks.discard)

    async def process_track(track: rtc.RemoteTrack, participant_identity: str):
        vad = silero.VAD.load(
            min_speech_duration=0.1,
            min_silence_duration=0.5,
        )

        # Deepgram streaming STT — supports Thai (th-TH) and English (en-US)
        stt = deepgram.STT(
            model="nova-3",
            language="multi",
            api_key=os.getenv("DEEPGRAM_API_KEY"),
        )

        stt_adapter = agents.stt.StreamAdapter(stt=stt, vad=vad)
        stt_stream = stt_adapter.stream()
        audio_stream = rtc.AudioStream(track)

        async def feed_audio():
            async for audio_event in audio_stream:
                stt_stream.push_frame(audio_event.frame)
            stt_stream.end_input()

        async with asyncio.TaskGroup() as tg:
            tg.create_task(process_stt_stream(stt_stream, participant_identity))
            tg.create_task(feed_audio())

    async def process_stt_stream(stream, participant_identity: str):
        try:
            async for event in stream:
                if event.type == SpeechEventType.FINAL_TRANSCRIPT:
                    text = event.alternatives[0].text.strip()
                    if text:
                        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
                        log_msg = f"[{timestamp}] {participant_identity}: {text}"
                        print(log_msg)
                        await asyncio.to_thread(_append_transcript, log_msg)
        finally:
            await stream.aclose()

    await room.connect(os.getenv("LIVEKIT_URL"), token)
    print(f"Successfully joined room: {TARGET_ROOM}!")

    try:
        await asyncio.Event().wait()
    except asyncio.exceptions.CancelledError:
        pass
    finally:
        await room.disconnect()


def _append_transcript(log_msg: str) -> None:
    with open("meeting_transcripts.txt", "a", encoding="utf-8") as f:
        f.write(log_msg + "\n")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nAgent stopped.")
