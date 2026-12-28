# O'rnatish: pip install aiogram pillow
# Ishga tushirishdan oldin BOT_TOKEN, ADMIN_ID, CHANNEL_ID muhit o'zgaruvchilarini kiriting.
import asyncio
import os
import sqlite3
from io import BytesIO

from aiogram import Bot, Dispatcher, F
from aiogram.types import BufferedInputFile, Message
from PIL import Image, ImageDraw, ImageFont

TOKEN = os.environ["BOT_TOKEN"]
ADMIN_ID = int(os.environ["ADMIN_ID"])
CHANNEL_ID = int(os.environ["CHANNEL_ID"])  # o'zingizning kanalingiz

db = sqlite3.connect("anime.db")
db.execute("CREATE TABLE IF NOT EXISTS video "
           "(nom TEXT, qism INTEGER, file_id TEXT, PRIMARY KEY (nom, qism))")
dp = Dispatcher()


def saqlash(message: Message) -> str:
    # Izoh formati: Anime nomi | 5
    try:
        nom, qism = (message.caption or "").split("|")
        nom, qism = nom.strip().lower(), int(qism.strip())
    except ValueError:
        return "Izohni shunday yozing: Anime nomi | 5"
    media = message.video or message.document
    with db:
        db.execute("INSERT OR REPLACE INTO video VALUES (?, ?, ?)",
                   (nom, qism, media.file_id))
    return f"Saqlandi: {nom}, {qism}-qism"


navbat = {}
db.execute("CREATE TABLE IF NOT EXISTS rasm "
           "(nom TEXT, qism INTEGER, file_id TEXT, PRIMARY KEY (nom, qism))")


def rasm_chiz(nom, qism):
    img = Image.new("RGB", (1280, 720), (25, 20, 50))
    d = ImageDraw.Draw(img)
    for matn, y in ((nom.title(), 300), (f"{qism}-qism", 430)):
        d.text((640, y), matn, font=ImageFont.load_default(size=80),
               fill="white", anchor="mm")
    buf = BytesIO()
    img.save(buf, "PNG")
    return BufferedInputFile(buf.getvalue(), "rasm.png")


# Guruhda jim turadi (bu funksiya boshqalaridan oldin turishi kerak)
@dp.message(F.chat.type.in_({"group", "supergroup"}))
async def guruh(message: Message):
    print(message.chat.title, message.text or message.caption or "[media]")
    if (message.from_user and message.from_user.id == ADMIN_ID
            and (message.video or message.document)):
        print(saqlash(message))


# Misol: jarvis Naruto | 1
@dp.message(F.from_user.id == ADMIN_ID, F.text.lower().startswith("jarvis "))
async def boshla(message: Message):
    try:
        nom, qism = message.text[7:].split("|")
        navbat.update(nom=nom.strip().lower(), qism=int(qism))
    except ValueError:
        await message.answer("Shunday yozing: jarvis Anime nomi | 1")
        return
    await message.answer("Videolarni tartib bilan yuboring. Tugagach: tugat")


@dp.message(F.from_user.id == ADMIN_ID, F.text.lower() == "tugat")
async def tugat(message: Message):
    navbat.clear()
    await message.answer("Tugadi.")


@dp.message(F.from_user.id == ADMIN_ID, F.video | F.document,
            lambda m: bool(navbat))
async def ketma_ket(message: Message):
    nom, qism = navbat["nom"], navbat["qism"]
    navbat["qism"] += 1
    media = message.video or message.document
    rasm = await message.answer_photo(rasm_chiz(nom, qism),
                                      caption=f"Saqlandi: {nom}, {qism}-qism")
    with db:
        db.execute("INSERT OR REPLACE INTO video VALUES (?, ?, ?)",
                   (nom, qism, media.file_id))
        db.execute("INSERT OR REPLACE INTO rasm VALUES (?, ?, ?)",
                   (nom, qism, rasm.photo[-1].file_id))


# Kanalga video joylansa, bot o'zi bazaga qo'shadi (bot kanalda admin bo'lsin)
@dp.channel_post(F.chat.id == CHANNEL_ID, F.video | F.document)
async def kanaldan(message: Message):
    natija = saqlash(message)
    await message.bot.send_message(ADMIN_ID, natija)


# Admin botga to'g'ridan-to'g'ri video yuborsa ham bo'ladi
@dp.message(F.from_user.id == ADMIN_ID, F.video | F.document)
async def admindan(message: Message):
    await message.answer(saqlash(message))


@dp.message(F.text == "/start")
async def start(message: Message):
    await message.answer("Anime nomini yozing, masalan: nom yoki nom | 3")


@dp.message(F.text)
async def qidirish(message: Message):
    nom, _, qism = message.text.partition("|")
    nom, qism = nom.strip().lower(), qism.strip()

    if qism.isdigit():
        qator = db.execute("SELECT file_id FROM video WHERE nom=? AND qism=?",
                           (nom, int(qism))).fetchone()
        if not qator:
            await message.answer("Bu qism topilmadi.")
            return
        r = db.execute("SELECT file_id FROM rasm WHERE nom=? AND qism=?",
                       (nom, int(qism))).fetchone()
        if r:
            await message.answer_photo(r[0])
        try:
            await message.answer_video(qator[0])
        except Exception:
            # fayl hujjat sifatida yuklangan bo'lsa
            await message.answer_document(qator[0])
        return

    qismlar = db.execute("SELECT qism FROM video WHERE nom=? ORDER BY qism",
                         (nom,)).fetchall()
    if qismlar:
        royxat = ", ".join(str(q[0]) for q in qismlar)
        await message.answer(f"Mavjud qismlar: {royxat}\nYozing: {nom} | raqam")
    else:
        await message.answer("Bunday anime topilmadi.")


async def main():
    await dp.start_polling(Bot(TOKEN), handle_as_tasks=False)


if __name__ == "__main__":
    asyncio.run(main())
