import cv2  # 画像の色空間変換やぼかし処理に使うOpenCVライブラリ
import numpy as np  # OpenCVとPillow間で画像配列を変換するためのライブラリ
from PIL import Image, ImageDraw, ImageFont  # 日本語テキストやカラー絵文字を描画するためのPillowライブラリ

# macOS用の日本語フォント（大・中・小）とカラー絵文字フォントを読み込む
jp_font_lg = ImageFont.truetype("/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc", 48)  # タイトル用の大きい日本語フォント
jp_font_md = ImageFont.truetype("/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc", 28)  # 見出し・結果用の中サイズ日本語フォント
jp_font_sm = ImageFont.truetype("/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc", 22)  # 説明・操作ガイド用の小さい日本語フォント
emoji_font_lg = ImageFont.truetype("/System/Library/Fonts/Apple Color Emoji.ttc", 96)  # 相手・自分の手を表示する絵文字フォント
emoji_font_md = ImageFont.truetype("/System/Library/Fonts/Apple Color Emoji.ttc", 64)  # スタート画面の装飾用絵文字フォント


def draw_centered_text(draw, center_x, y, text, font, fill=(255, 255, 255, 255), embedded_color=False):  # 指定したX座標を中心にテキストや絵文字を描画する関数
    bbox = draw.textbbox((0, 0), text, font=font)  # テキストの描画範囲 (左, 上, 右, 下) を取得
    text_w = bbox[2] - bbox[0]  # テキストの横幅を計算
    x = int(center_x - text_w / 2) - bbox[0]  # 中央揃えになるX座標を計算
    if embedded_color:  # カラー絵文字の場合
        draw.text((x, y), text, font=font, embedded_color=True)  # フォント内蔵の色で描画
    else:  # 通常テキストの場合
        draw.text((x, y), text, font=font, fill=fill)  # 指定色で描画


def draw_start_screen(frame):  # 起動時に表示するスタート画面を描画する関数
    h, w, _ = frame.shape  # フレームの高さと幅を取得
    blurred = cv2.GaussianBlur(frame, (31, 31), 0)  # 背景のカメラ映像をぼかして見やすくする
    pil_img = Image.fromarray(cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB)).convert("RGBA")  # OpenCV(BGR)をPillow(RGBA)に変換
    overlay = Image.new("RGBA", pil_img.size, (10, 15, 28, 175))  # 画面全体を暗くする半透明オーバーレイを作成
    draw = ImageDraw.Draw(overlay)  # オーバーレイ用の描画オブジェクトを作成

    center_x = w // 2  # 画面中央のX座標
    card_w = min(640, w - 40)  # 中央カードの幅（画面幅に収まるよう調整）
    card_h = min(440, h - 40)  # 中央カードの高さ
    x0 = center_x - card_w // 2  # カード左端のX座標
    y0 = h // 2 - card_h // 2  # カード上端のY座標

    # スタート画面のメインカードを描画
    draw.rounded_rectangle(
        (x0, y0, x0 + card_w, y0 + card_h),  # カードの矩形範囲
        radius=24,  # 角の丸み
        fill=(20, 28, 45, 225),  # 濃い半透明ネイビーの背景
        outline=(110, 195, 255, 240),  # 水色の枠線
        width=3,  # 枠線の太さ
    )

    # タイトルと絵文字を描画
    draw_centered_text(draw, center_x, y0 + 34, "じゃんけんカメラ", jp_font_lg, (255, 255, 255, 255))  # タイトル
    draw_centered_text(draw, center_x, y0 + 106, "✊   ✌️   ✋", emoji_font_md, embedded_color=True)  # 3つの手の絵文字

    # ルール説明を描画
    draw_centered_text(draw, center_x, y0 + 196, "カメラに手をかざしてコンピュータと対戦！", jp_font_sm, (220, 230, 245, 255))  # 説明1
    draw_centered_text(draw, center_x, y0 + 232, "あいこのときは勝負が決まるまで続きます", jp_font_sm, (220, 230, 245, 255))  # 説明2

    # スタートボタン風の案内枠を描画
    btn_w, btn_h = min(440, card_w - 60), 64  # ボタン枠の幅と高さ
    bx0 = center_x - btn_w // 2  # ボタン左端のX座標
    by0 = y0 + 292  # ボタン上端のY座標
    draw.rounded_rectangle(
        (bx0, by0, bx0 + btn_w, by0 + btn_h),  # ボタンの矩形範囲
        radius=16,  # 角の丸み
        fill=(45, 145, 240, 235),  # 明るい青色のボタン背景
        outline=(170, 225, 255, 255),  # 明るい枠線
        width=2,  # 枠線の太さ
    )
    draw_centered_text(draw, center_x, by0 + 16, "Enter / Space でスタート！", jp_font_md, (255, 255, 255, 255))  # ボタン内テキスト

    # 下部に終了キーの案内を描画
    draw_centered_text(draw, center_x, y0 + card_h - 46, "[Q] 終了", jp_font_sm, (180, 195, 215, 255))  # 終了キー案内

    composed = Image.alpha_composite(pil_img, overlay).convert("RGB")  # 背景とスタート画面を合成してRGBに変換
    return cv2.cvtColor(np.array(composed), cv2.COLOR_RGB2BGR)  # OpenCV用のBGR配列に戻して返す


def draw_janken_ui(frame, state, player_hand, cpu_hand, result_text, score):  # 対戦画面のUI（相手の手や結果）をフレームに描画する関数
    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")  # OpenCV(BGR)画像をPillow(RGBA)画像に変換
    overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))  # 半透明パネルを描くための透明レイヤーを作成
    draw = ImageDraw.Draw(overlay)  # レイヤー用の描画オブジェクトを作成

    draw.rounded_rectangle((15, 15, 490, 270), radius=16, fill=(20, 20, 30, 190))  # 左上に半透明の背景パネルを描画
    score_str = f"勝ち:{score['win']}  負け:{score['lose']}  あいこ:{score['draw']}"  # スコア文字列を作成
    draw.text((30, 28), score_str, font=jp_font_md, fill=(255, 255, 255, 255))  # パネル上部にスコアを描画

    draw.text((30, 72), "相手の手:", font=jp_font_md, fill=(220, 220, 220, 255))  # 「相手の手:」ラベルを描画
    if cpu_hand:  # 相手の手が決まっている（またはカウントダウン中の）場合
        draw.text((175, 65), cpu_hand, font=emoji_font_lg, embedded_color=True)  # 相手の手（✋・✊・✌️）をカラー絵文字で描画

    if player_hand:  # 自分の手が決まっている場合
        draw.text((300, 65), player_hand, font=emoji_font_lg, embedded_color=True)  # 自分の手も並べて描画

    draw.text((30, 180), result_text, font=jp_font_md, fill=(255, 230, 90, 255))  # 掛け声や勝敗メッセージを描画
    draw.text((30, 226), "[Space]開始 [R]リセット [Esc]タイトル [Q]終了", font=jp_font_sm, fill=(180, 220, 255, 255))  # 操作ガイドを描画

    composed = Image.alpha_composite(pil_img, overlay).convert("RGB")  # カメラ映像とUIレイヤーを合成してRGBに変換
    return cv2.cvtColor(np.array(composed), cv2.COLOR_RGB2BGR)  # OpenCV用のBGR配列に戻して返す
