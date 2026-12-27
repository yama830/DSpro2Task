import os
import pyttsx3
from pydub import AudioSegment

# 保存先のaudioフォルダを指定（無ければ作成）
audio_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audio")
os.makedirs(audio_dir, exist_ok=True)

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

# 1. AIFFファイルをすべてキューに登録し、まとめて1回runAndWait()で保存
for name, text in phrases.items():
    aiff_path = os.path.join(audio_dir, f"{name}.aiff")
    engine.save_to_file(text, aiff_path)
engine.runAndWait()

# 2. WAVに変換し、元のAIFFファイルを削除
for name in phrases:
    aiff_path = os.path.join(audio_dir, f"{name}.aiff")
    wav_path = os.path.join(audio_dir, f"{name}.wav")

    if os.path.exists(aiff_path):
        sound = AudioSegment.from_file(aiff_path, format="aiff")
        sound.export(wav_path, format="wav")
        os.remove(aiff_path)
        print(f"生成完了: {wav_path} ({os.path.getsize(wav_path)} bytes)")
