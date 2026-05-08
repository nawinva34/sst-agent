# Local STT Agent (Faster-Whisper + LiveKit) 🎙️🤖

เอเจนท์สำหรับถอดความเสียง (Speech-to-Text) แบบ Real-time โดยรันบนเครื่องตัวเอง (Local) 100% ไม่เสียค่า API และใช้พลังประมวลผลจาก NVIDIA GPU เพื่อความรวดเร็ว

## ฟีเจอร์หลัก
- **Local Execution:** รัน Faster-Whisper บน GPU (CUDA) ไม่ต้องส่งเสียงออกไปคลาวด์ข้างนอก
- **Multi-language Support:** รองรับการตรวจจับภาษาไทยและอังกฤษอัตโนมัติ (Auto-detect TH/EN)
- **VAD Integration:** ใช้ Silero VAD ในการตรวจจับเสียงพูดเพื่อความแม่นยำและประหยัดทรัพยากร
- **Direct Connection:** เชื่อมต่อเข้าห้อง LiveKit โดยตรงโดยไม่ผ่าน Worker Framework (ตั้งค่าห้องล่วงหน้าได้)
- **Auto-Fix CUDA:** มีระบบ Pre-load CUDA libraries อัตโนมัติ ป้องกันปัญหา `libcublas` ไม่พบ

## การติดตั้ง (Installation)

### 1. เตรียม Environment
แนะนำให้ใช้ [uv](https://github.com/astral-sh/uv) เพื่อความรวดเร็วในการจัดการ Package:

```bash
# ติดตั้ง dependencies
uv pip install -r requirements.txt
```

### 2. ตั้งค่า Environment Variables
สร้างไฟล์ `.env` โดยก๊อปปี้จากตัวอย่าง:

```bash
cp .env.example .env
```

แก้ไขข้อมูลใน `.env` ให้ถูกต้อง:
- `LIVEKIT_URL`: URL ของ LiveKit Server (เช่น ws://localhost:7880)
- `LIVEKIT_API_KEY`: API Key ของคุณ
- `LIVEKIT_API_SECRET`: API Secret ของคุณ

### 3. ปรับแต่งห้อง (Optional)
แก้ไขห้องที่ต้องการให้ Agent เข้าไปในไฟล์ `agent.py`:
```python
TARGET_ROOM = "ชื่อห้องของคุณ"
```

## การใช้งาน (Usage)

รันเอเจนท์ด้วยคำสั่ง:

```bash
uv run python agent.py
```

เมื่อรันครั้งแรก ระบบจะทำการดาวน์โหลดโมเดล Whisper (ขนาดประมาณ 1.5GB สำหรับรุ่น `medium`) มาเก็บไว้ในเครื่องอัตโนมัติ

## การปรับแต่งความแม่นยำและ VRAM
คุณสามารถเปลี่ยนขนาดโมเดลใน `agent.py` ได้ตามความเหมาะสมของ GPU:
- `"small"`: เร็ว, กินแรมการ์ดจอน้อย (~2GB)
- `"medium"`: แม่นยำสูง (แนะนำสำหรับภาษาไทย), กินแรมการ์ดจอ (~5GB)
- `"large-v3"`: แม่นยำที่สุด, กินแรมการ์ดจอ (~10GB หรือ ~4GB ถ้าใช้ int8)

## ลิขสิทธิ์
โปรเจกต์นี้สร้างขึ้นเพื่อใช้งานร่วมกับ LiveKit และ Faster-Whisper ภายใต้ MIT License
