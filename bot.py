"""
Ingliz tilidagi videoni o'zbekchaga dublyaj qiluvchi Telegram bot.

Jarayon:
  video -> ffmpeg (audio) -> ElevenLabs Scribe (matn + vaqt)
        -> Claude (o'zbekcha tarjima) -> ElevenLabs TTS (o'zbekcha ovoz)
        -> ffmpeg (ovozni videoga qo'shish)
"""
import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import requests
from anthropic import Anthropic
from dotenv import load_dotenv
from pydub import AudioSegment
from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

load_dotenv()

TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
ELEVEN_KEY = os.environ["ELEVENLABS_API_KEY"]
ANTHROPIC_KEY = os.environ["ANTHROPIC_API_KEY"]
VOICE_ID = os.environ["ELEVENLABS_VOICE_ID"]  # o'zbekcha ovoz uchun tanlangan voice_id
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-6")
TTS_MODEL = os.getenv("TTS_MODEL", "eleven_v3")  # o'zbek tilini qo'llaydigan model
ALLOWED_IDS = {int(x) for x in os.getenv("ALLOWED_USER_IDS", "").split(",") if x.strip()}
MAX_SPEEDUP = 1.45  # ovozni eng ko'pi bilan shuncha tezlashtiramiz
KEEP_ORIGINAL_VOLUME_DB = -22  # asl ovozni juda past qilib qoldiramiz (None = butunlay o'chirish)

# Telegram Bot API serveri lokal bo'lsa (2 GB gacha fayl) .env da LOCAL_API_URL ni bering
LOCAL_API_URL = os.getenv("LOCAL_API_URL")

claude = Anthropic(api_key=ANTHROPIC_KEY)
log = logging.getLogger("dubbot")
logging.basicConfig(level=logging.INFO)

EL_HEADERS = {"xi-api-key": ELEVEN_KEY}


# ---------- yordamchi: ffmpeg ----------
def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def extract_audio(video: Path, out_mp3: Path) -> None:
    run(["ffmpeg", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
         "-b:a", "64k", str(out_mp3)])


def change_speed(src: Path, dst: Path, factor: float) -> None:
    run(["ffmpeg", "-y", "-i", str(src), "-filter:a", f"atempo={factor:.3f}", str(dst)])


# ---------- 1) Transkripsiya ----------
def transcribe(audio: Path) -> list[dict]:
    """ElevenLabs Scribe -> [{start, end, text}] gaplar ro'yxati."""
    with open(audio, "rb") as f:
        r = requests.post(
            "https://api.elevenlabs.io/v1/speech-to-text",
            headers=EL_HEADERS,
            data={"model_id": "scribe_v1", "language_code": "eng",
                  "timestamps_granularity": "word"},
            files={"file": f},
            timeout=1800,
        )
    r.raise_for_status()
    words = [w for w in r.json().get("words", []) if w.get("type") == "word"]

    segments, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        dur = cur[-1]["end"] - cur[0]["start"]
        gap = (nxt["start"] - w["end"]) if nxt else 99
        ends_sentence = bool(re.search(r"[.!?]$", w["text"]))
        if nxt is None or gap > 0.9 or (ends_sentence and dur > 2.5) or dur > 14:
            segments.append({
                "start": cur[0]["start"],
                "end": cur[-1]["end"],
                "text": " ".join(x["text"] for x in cur).strip(),
            })
            cur = []
    return segments


# ---------- 2) Tarjima ----------
def translate(segments: list[dict]) -> list[str]:
    out: list[str] = []
    for i in range(0, len(segments), 40):
        batch = segments[i:i + 40]
        payload = [
            {"id": k, "seconds": round(s["end"] - s["start"], 1), "text": s["text"]}
            for k, s in enumerate(batch)
        ]
        prompt = (
            "Quyidagi inglizcha qismlarni tabiiy, ravon o'zbek tiliga (lotin yozuvi) tarjima qil. "
            "Bu videoni ovozlashtirish uchun: o'zbekcha gap inglizchadan uzunroq bo'ladi, "
            "shuning uchun har bir qismni 'seconds' ichiga sig'adigan darajada qisqa va ixcham yoz, "
            "lekin ma'noni yo'qotma. Faqat JSON massiv qaytar: "
            '[{"id":0,"uz":"..."}, ...]. Boshqa hech narsa yozma.\n\n'
            + json.dumps(payload, ensure_ascii=False)
        )
        resp = claude.messages.create(
            model=CLAUDE_MODEL, max_tokens=8000,
            messages=[{"role": "user", "content": prompt}],
        )
        text = resp.content[0].text.strip()
        text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
        data = {d["id"]: d["uz"] for d in json.loads(text)}
        out += [data.get(k, batch[k]["text"]) for k in range(len(batch))]
    return out


# ---------- 3) Ovoz yaratish ----------
def tts(text: str, dst: Path) -> None:
    r = requests.post(
        f"https://api.elevenlabs.io/v1/text-to-speech/{VOICE_ID}",
        headers={**EL_HEADERS, "Content-Type": "application/json"},
        params={"output_format": "mp3_44100_128"},
        json={"text": text, "model_id": TTS_MODEL, "language_code": "uz"},
        timeout=300,
    )
    r.raise_for_status()
    dst.write_bytes(r.content)


# ---------- 4) Yig'ish ----------
def build_dub_track(segments, uz_texts, total_ms, workdir: Path) -> Path:
    track = AudioSegment.silent(duration=total_ms)
    for i, (seg, uz) in enumerate(zip(segments, uz_texts)):
        if not uz.strip():
            continue
        raw = workdir / f"s{i}.mp3"
        tts(uz, raw)
        clip_path = raw
        slot = (seg["end"] - seg["start"]) * 1000
        clip = AudioSegment.from_file(raw)
        if len(clip) > slot * 1.03:
            factor = min(len(clip) / slot, MAX_SPEEDUP)
            fast = workdir / f"s{i}_fast.mp3"
            change_speed(raw, fast, factor)
            clip_path = fast
            clip = AudioSegment.from_file(fast)
        track = track.overlay(clip, position=int(seg["start"] * 1000))
    out = workdir / "dub.wav"
    track.export(out, format="wav")
    return out


def merge(video: Path, dub: Path, out: Path) -> None:
    if KEEP_ORIGINAL_VOLUME_DB is None:
        run(["ffmpeg", "-y", "-i", str(video), "-i", str(dub), "-map", "0:v", "-map", "1:a",
             "-c:v", "copy", "-c:a", "aac", "-shortest", str(out)])
    else:
        flt = (f"[0:a]volume={KEEP_ORIGINAL_VOLUME_DB}dB[a0];"
               "[a0][1:a]amix=inputs=2:duration=first:normalize=0[a]")
        run(["ffmpeg", "-y", "-i", str(video), "-i", str(dub), "-filter_complex", flt,
             "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", str(out)])


def process_video(video: Path, workdir: Path, progress) -> Path:
    progress("Audio ajratilmoqda...")
    audio = workdir / "audio.mp3"
    extract_audio(video, audio)
    total_ms = len(AudioSegment.from_file(audio))

    progress("Inglizcha nutq matnga aylantirilmoqda...")
    segments = transcribe(audio)
    if not segments:
        raise RuntimeError("Videoda nutq topilmadi.")

    progress(f"{len(segments)} ta gap tarjima qilinmoqda...")
    uz = translate(segments)

    progress("O'zbekcha ovoz yaratilmoqda (bu eng uzoq bosqich)...")
    dub = build_dub_track(segments, uz, total_ms, workdir)

    progress("Video yig'ilmoqda...")
    out = workdir / "dubbed.mp4"
    merge(video, dub, out)
    return out


# ---------- Telegram ----------
def allowed(update: Update) -> bool:
    return not ALLOWED_IDS or update.effective_user.id in ALLOWED_IDS


async def start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Salom! Menga inglizcha video yuboring (fayl yoki YouTube havolasi), "
        "men uni o'zbek tiliga dublyaj qilib beraman."
    )


async def handle(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        await update.message.reply_text("Sizga ruxsat berilmagan.")
        return

    msg = update.message
    workdir = Path(tempfile.mkdtemp(prefix="dub_"))
    loop = asyncio.get_running_loop()
    status = await msg.reply_text("Qabul qildim, boshlayapman...")

    def progress(text: str):
        asyncio.run_coroutine_threadsafe(status.edit_text(text), loop)

    try:
        video = workdir / "input.mp4"
        file_obj = msg.video or msg.document
        if file_obj:
            tg_file = await file_obj.get_file()  # standart API: 20 MB gacha
            await tg_file.download_to_drive(video)
        elif msg.text and msg.text.startswith("http"):
            await asyncio.to_thread(
                run, ["yt-dlp", "-f", "mp4/best", "-o", str(video), msg.text.strip()]
            )
        else:
            await status.edit_text("Video yoki havola yuboring.")
            return

        result = await asyncio.to_thread(process_video, video, workdir, progress)

        size_mb = result.stat().st_size / 1024 / 1024
        limit = 2000 if LOCAL_API_URL else 50
        if size_mb > limit:
            await status.edit_text(
                f"Video tayyor, lekin {size_mb:.0f} MB — Telegram limitidan katta. "
                "Lokal Bot API serverini yoqing yoki faylni boshqa yo'l bilan oling."
            )
            return
        with open(result, "rb") as f:
            await msg.reply_video(f, caption="Tayyor!", read_timeout=600, write_timeout=600)
        await status.delete()
    except Exception as e:
        log.exception("xato")
        await status.edit_text(f"Xatolik: {e}")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def main():
    builder = ApplicationBuilder().token(TELEGRAM_TOKEN)
    if LOCAL_API_URL:
        builder = builder.base_url(f"{LOCAL_API_URL}/bot").base_file_url(f"{LOCAL_API_URL}/file/bot").local_mode(True)
    app = builder.concurrent_updates(True).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.VIDEO | filters.Document.VIDEO | filters.TEXT & ~filters.COMMAND, handle))
    app.run_polling()


if __name__ == "__main__":
    main()
