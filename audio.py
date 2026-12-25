import os
import pyttsx3
from pydub import AudioSegment

engine = pyttsx3.init()
voices = engine.getProperty("voices")

ja_voice_id = None
for i, v in enumerate(voices):
    is_ja = (
        "日本語" in v.name
        or "ja-jp" in v.id.lower()
        or "ja_jp" in v.id.lower()
        or "ja" in str(v.languages).lower()
    )
    if is_ja:
        print(i, v.name, v.id, v.languages)
        if ja_voice_id is None:
            ja_voice_id = v.id

if ja_voice_id is not None:
    engine.setProperty("voice", ja_voice_id)

engine.setProperty("rate", 150)
engine.setProperty("volume", 0.9)

phrases = {
    "start": "じゃんけん、ぽん！",
    "aiko": "あいこでしょ！",
    "win": "あなたの勝ち！",
    "lose": "あなたの負け！",
}

# 1. AIFFファイルを1つずつ保存
for name, text in phrases.items():
    aiff_path = f"{name}.aiff"
    engine.save_to_file(text, aiff_path)
    engine.runAndWait()

# 2. WAVに変換し、元のAIFFファイルを削除
for name in phrases:
    aiff_path = f"{name}.aiff"
    wav_path = f"{name}.wav"

    if os.path.exists(aiff_path):
        sound = AudioSegment.from_file(aiff_path, format="aiff")
        sound.export(wav_path, format="wav")
        os.remove(aiff_path)
