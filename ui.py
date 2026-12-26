import cv2  # 画像の色空間変換やリサイズに使うOpenCVライブラリ
import numpy as np  # OpenCVとPillow間で画像配列を変換するためのライブラリ
from PIL import Image, ImageDraw, ImageFont  # 日本語テキストやカラー絵文字を描画するためのPillowライブラリ

# フォントのパス定義
JP_FONT_PATH = "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc"  # macOS用の日本語フォント
EMOJI_FONT_PATH = "/System/Library/Fonts/Apple Color Emoji.ttc"  # macOS用のカラー絵文字フォント

# 対戦画面UI用のフォントを読み込む
jp_font_lg = ImageFont.truetype(JP_FONT_PATH, 40)  # 勝敗結果・掛け声用の大きい日本語フォント
jp_font_md = ImageFont.truetype(JP_FONT_PATH, 28)  # 見出し・スコア用の中サイズ日本語フォント
jp_font_sm = ImageFont.truetype(JP_FONT_PATH, 20)  # 操作ガイド用の小さい日本語フォント
emoji_font_xl = ImageFont.truetype(EMOJI_FONT_PATH, 160)  # 相手の手を大きく表示する絵文字フォント
emoji_font_sm = ImageFont.truetype(EMOJI_FONT_PATH, 48)  # 待機中や自分の手バッジ用の小サイズ絵文字フォント

# スタート画面用（2倍解像度で描いて縮小し、角丸や文字をくっきりさせるための2倍サイズフォント）
jp_font_start_lg = ImageFont.truetype(JP_FONT_PATH, 104)  # タイトル用（縮小後 52px 相当）
jp_font_start_md = ImageFont.truetype(JP_FONT_PATH, 60)  # ボタン用（縮小後 30px 相当）
jp_font_start_sm = ImageFont.truetype(JP_FONT_PATH, 46)  # 説明・ガイド用（縮小後 23px 相当）
emoji_font_start = ImageFont.truetype(EMOJI_FONT_PATH, 160)  # 絵文字用（縮小後 80px 相当）


# 円形カメラ用のアンチエイリアス済みマスク（起動時に1回だけ生成して高速化）
CAM_DIAMETER = 460  # 円形カメラの直径（ピクセル）
_mask_2x = Image.new("L", (CAM_DIAMETER * 2, CAM_DIAMETER * 2), 0)  # 2倍解像度の黒マスク画像を作成
ImageDraw.Draw(_mask_2x).ellipse((0, 0, CAM_DIAMETER * 2 - 1, CAM_DIAMETER * 2 - 1), fill=255)  # 内側に白い真円を描画
CIRCLE_MASK = _mask_2x.resize((CAM_DIAMETER, CAM_DIAMETER), Image.Resampling.LANCZOS)  # 滑らかに縮小して円形マスク完成


def draw_centered_text(draw, center_x, y, text, font, fill=(255, 255, 255, 255), embedded_color=False):  # 指定したX座標を中心にテキストや絵文字を描画する関数
    bbox = draw.textbbox((0, 0), text, font=font)  # テキストの描画範囲 (左, 上, 右, 下) を取得
    text_w = bbox[2] - bbox[0]  # テキストの横幅を計算
    x = int(center_x - text_w / 2) - bbox[0]  # 中央揃えになるX座標を計算
    if embedded_color:  # カラー絵文字の場合
        draw.text((x, y), text, font=font, embedded_color=True)  # フォント内蔵の色で描画
    else:  # 通常テキストの場合
        draw.text((x, y), text, font=font, fill=fill)  # 指定色で描画


def draw_centered_in_box(draw, center_x, y0, box_h, text, font, fill=(255, 255, 255, 255), embedded_color=False):  # 指定した縦範囲(y0〜y0+box_h)の上下中央かつ横中央に描画する関数
    bbox = draw.textbbox((0, 0), text, font=font)  # テキストの描画範囲を取得
    text_h = bbox[3] - bbox[1]  # テキストの高さを計算
    y = y0 + int((box_h - text_h) / 2) - bbox[1]  # 上下中央になるY座標を計算
    draw_centered_text(draw, center_x, y, text, font, fill=fill, embedded_color=embedded_color)  # 横中央で描画


def fit_camera_half(frame, target_w, target_h):  # カメラ映像を縦横比を保ったまま左半分サイズに中央トリミング＆リサイズする関数
    fh, fw, _ = frame.shape  # 元フレームの高さと幅を取得
    target_ratio = target_w / target_h  # 目標の縦横比を計算
    frame_ratio = fw / fh  # 元フレームの縦横比を計算

    if frame_ratio > target_ratio:  # 横長すぎる場合は左右を均等にトリミング
        new_w = int(fh * target_ratio)  # 切り出す幅を計算
        x0 = (fw - new_w) // 2  # 左端の開始位置
        cropped = frame[:, x0 : x0 + new_w]  # 中央部分を切り出し
    else:  # 縦長すぎる場合は上下を均等にトリミング
        new_h = int(fw / target_ratio)  # 切り出す高さを計算
        y0 = (fh - new_h) // 2  # 上端の開始位置
        cropped = frame[y0 : y0 + new_h, :]  # 中央部分を切り出し

    return cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_LINEAR)  # 目標サイズにリサイズして返す


def draw_start_screen(width=1280, height=720):  # カメラOFF状態で起動時に表示する高画質スタート画面を生成する関数
    # 2倍解像度（スーパーサンプリング）で描画してからLANCZOS縮小することで、角丸や文字のジャギーを無くす
    scale = 2  # スーパーサンプリング倍率
    w, h = width * scale, height * scale  # 内部描画用の2倍サイズ
    pil_img = Image.new("RGBA", (w, h), (255, 224, 70, 255))  # カメラを使わない黄色の背景画像を作成
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))  # カードや文字を描くための透明レイヤーを作成
    draw = ImageDraw.Draw(overlay)  # オーバーレイ用の描画オブジェクトを作成

    center_x = w // 2  # 画面中央のX座標
    card_w = min(760 * scale, w - 80 * scale)  # 中央カードの幅
    card_h = min(500 * scale, h - 80 * scale)  # 中央カードの高さ
    x0 = center_x - card_w // 2  # カード左端のX座標
    y0 = h // 2 - card_h // 2  # カード上端のY座標

    # スタート画面のメインカードを描画
    draw.rounded_rectangle(
        (x0, y0, x0 + card_w, y0 + card_h),  # カードの矩形範囲
        radius=28 * scale,  # 角の丸み
        fill=(255, 255, 255, 255),  # 白いカード背景
    )

    # タイトルと絵文字をバランスよく配置して描画
    draw_centered_text(draw, center_x, y0 + 58 * scale, "じゃんけん", jp_font_start_lg, (30, 35, 50, 255))  # タイトル（白背景に映える濃い色）
    draw_centered_text(draw, center_x, y0 + 162 * scale, "✊ ✌️ ✋", emoji_font_start, embedded_color=True)  # 3つの手の絵文字

    # スタートボタン風の案内枠を描画
    btn_w, btn_h = min(500 * scale, card_w - 80 * scale), 76 * scale  # ボタン枠の幅と高さ
    bx0 = center_x - btn_w // 2  # ボタン左端のX座標
    by0 = y0 + 302 * scale  # ボタン上端のY座標
    draw.rounded_rectangle(
        (bx0, by0, bx0 + btn_w, by0 + btn_h),  # ボタンの矩形範囲
        radius=18 * scale,  # 角の丸み
        fill=(45, 145, 240, 240),  # 明るい青色のボタン背景
    )
    btn_text = "Enter / Space でスタート"  # ボタン内テキスト
    btn_bbox = draw.textbbox((0, 0), btn_text, font=jp_font_start_md)  # 縦方向の中央揃え用に文字範囲を取得
    btn_text_y = by0 + int((btn_h - (btn_bbox[3] - btn_bbox[1])) / 2) - btn_bbox[1]  # ボタン内で上下中央になるY座標を計算
    draw_centered_text(draw, center_x, btn_text_y, btn_text, jp_font_start_md, (255, 255, 255, 255))  # ボタン内テキスト

    # 下部に終了キーの案内を描画
    draw_centered_text(draw, center_x, y0 + 418 * scale, "Qで終了", jp_font_start_sm, (130, 145, 165, 255))  # 終了キー案内

    # 合成してからLANCZOSフィルタで目標解像度（1280x720）へ滑らかに縮小
    composed = Image.alpha_composite(pil_img, overlay).convert("RGB")  # 背景とスタート画面を合成してRGBに変換
    composed = composed.resize((width, height), Image.Resampling.LANCZOS)  # 高品質フィルタで縮小してアンチエイリアス適用
    return cv2.cvtColor(np.array(composed), cv2.COLOR_RGB2BGR)  # OpenCV用のBGR配列に戻して返す


def draw_janken_ui(frame, state, player_hand, cpu_hand, result_text, score, width=1280, height=720):  # 左半分に相手領域、右半分に丸いカメラを表示する対戦画面を描画する関数
    half_w = width // 2  # 画面の半分の幅（640px）

    # 1. 全体のキャンバスを作成し、右半分に円形トリミングしたカメラ映像を配置
    canvas = Image.new("RGBA", (width, height), (20, 26, 40, 255))  # 全体の背景キャンバスを作成
    cam_sq = fit_camera_half(frame, CAM_DIAMETER, CAM_DIAMETER)  # カメラ映像を正方形に中央トリミング＆リサイズ
    cam_pil = Image.fromarray(cv2.cvtColor(cam_sq, cv2.COLOR_BGR2RGB)).convert("RGBA")  # Pillow画像に変換
    right_cx = half_w + half_w // 2  # 右半分の中央X座標（960px）
    cam_cy = 370  # 円形カメラの中心Y座標
    cam_x0 = right_cx - CAM_DIAMETER // 2  # 円形カメラの左端X座標
    cam_y0 = cam_cy - CAM_DIAMETER // 2  # 円形カメラの上端Y座標
    canvas.paste(cam_pil, (cam_x0, cam_y0), CIRCLE_MASK)  # 円形マスクを使って丸く切り抜いて貼り付け

    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))  # UI要素を描くための透明レイヤーを作成
    draw = ImageDraw.Draw(overlay)  # 描画オブジェクトを作成

    # 2. 左半分（相手領域）の描画
    left_cx = half_w // 2  # 左半分の中央X座標（320px）
    draw.rectangle((0, 0, half_w, 56), fill=(12, 16, 28, 255))  # 左上部のヘッダー帯を描画
    score_str = f"勝ち: {score['win']}   負け: {score['lose']}   あいこ: {score['draw']}"  # スコア文字列を作成
    draw_centered_in_box(draw, left_cx, 0, 56, score_str, jp_font_md, (255, 255, 255, 255))  # 左上部に上下中央でスコアを描画

    draw_centered_text(draw, left_cx, 108, "相手の手", jp_font_md, (200, 215, 235, 255))  # 「相手の手」見出しを描画

    # 相手の手を表示する中央カード
    card_w, card_h = 340, 260  # 相手の手カードのサイズ
    cx0 = left_cx - card_w // 2  # カード左端
    cy0 = 166  # カード上端

    draw.rounded_rectangle(
        (cx0, cy0, cx0 + card_w, cy0 + card_h),  # カードの矩形範囲
        radius=24,  # 角の丸み
        fill=(30, 38, 58, 255),  # カード背景色
        width=4,  # 枠線の太さ
    )

    if cpu_hand:  # 相手の手が決まっている（またはカウントダウン中の）場合
        draw_centered_in_box(draw, left_cx, cy0, card_h, cpu_hand, emoji_font_xl, embedded_color=True)  # 相手の手（✋・✊・✌️）をカード中央に大きく描画
    else:  # 待機中の場合
        draw_centered_in_box(draw, left_cx, cy0, card_h, "✊ ✌️ ✋", emoji_font_sm, embedded_color=True)  # 待機用の3つの絵文字をカード中央に描画

    # 勝敗・掛け声メッセージの色を決定して描画
    result_color = (255, 255, 255, 255)  # デフォルトは白
    if "勝ち" in result_text:  # 勝ちのときは明るい緑
        result_color = (80, 235, 130, 255)
    elif "負け" in result_text:  # 負けのときは明るい赤
        result_color = (255, 110, 110, 255)
    elif state in ("COUNTDOWN", "DRAW_WAIT") or "あいこ" in result_text:  # 掛け声中・あいこは黄色
        result_color = (255, 224, 70, 255)

    draw_centered_in_box(draw, left_cx, cy0 + card_h + 24, 120, result_text, jp_font_lg, result_color)  # 掛け声や勝敗結果をカード下に中央配置で表示

    # 左下部に操作ガイドを描画
    draw.rectangle((0, height - 56, half_w, height), fill=(12, 16, 28, 255))  # 下部ガイド帯を描画
    guide_text = "[Space] 開始   [R] リセット   [Esc] タイトル   [Q] 終了"  # 操作説明文字列
    draw_centered_in_box(draw, left_cx, height - 56, 56, guide_text, jp_font_sm, (180, 215, 255, 255))  # 操作ガイドを上下・左右中央で描画

    # 中央の仕切り線を描画
    draw.line((half_w, 0, half_w, height), fill=(255, 210, 70, 220), width=4)  # 相手領域とカメラ領域の境界線

    # 3. 右半分（丸いカメラ側）のヘッダーと枠線
    draw.rectangle((half_w, 0, width, 56), fill=(12, 16, 28, 255))  # 右上部のヘッダー帯を描画
    draw_centered_in_box(draw, right_cx, 0, 56, "あなた", jp_font_md, (255, 255, 255, 255))  # 右側の見出しを上下中央で描画
    draw.ellipse(  # 丸いカメラの周囲に枠線を描画
        (cam_x0, cam_y0, cam_x0 + CAM_DIAMETER, cam_y0 + CAM_DIAMETER),  # 円の外接矩形
        width=5,  # 枠線の太さ
    )

    # カメラ下部に今の自分の手の絵文字をリアルタイム表示
    badge_y0, badge_h = height - 92, 72  # バッジの上端Y座標と高さ
    draw.rounded_rectangle(  # バッジ背景を描画
        (right_cx - 135, badge_y0, right_cx + 135, badge_y0 + badge_h),
        radius=16,
        fill=(12, 16, 28, 235),
    )
    if player_hand:  # 現在の手が認識できている場合は「今の手:」と絵文字をセットで上下・左右中央に配置
        label = "今の手:"  # ラベル文字列
        l_bbox = draw.textbbox((0, 0), label, font=jp_font_md)  # ラベルの描画範囲
        e_bbox = draw.textbbox((0, 0), player_hand, font=emoji_font_sm)  # 絵文字の描画範囲
        l_w, l_h = l_bbox[2] - l_bbox[0], l_bbox[3] - l_bbox[1]  # ラベルの幅と高さ
        e_w, e_h = e_bbox[2] - e_bbox[0], e_bbox[3] - e_bbox[1]  # 絵文字の幅と高さ
        gap = 14  # ラベルと絵文字の間隔
        start_x = right_cx - (l_w + gap + e_w) // 2  # 全体を左右中央にする開始X座標
        l_y = badge_y0 + int((badge_h - l_h) / 2) - l_bbox[1]  # ラベルの上下中央Y座標
        e_y = badge_y0 + int((badge_h - e_h) / 2) - e_bbox[1]  # 絵文字の上下中央Y座標
        draw.text((start_x - l_bbox[0], l_y), label, font=jp_font_md, fill=(220, 220, 220, 255))  # ラベルを描画
        draw.text((start_x + l_w + gap - e_bbox[0], e_y), player_hand, font=emoji_font_sm, embedded_color=True)  # 絵文字を描画
    else:  # 手が認識できていない場合
        draw_centered_in_box(draw, right_cx, badge_y0, badge_h, "今の手: ---", jp_font_md, (150, 160, 180, 255))  # 未検出表示を上下・左右中央で描画

    composed = Image.alpha_composite(canvas, overlay).convert("RGB")  # キャンバスとUIレイヤーを合成してRGBに変換
    return cv2.cvtColor(np.array(composed), cv2.COLOR_RGB2BGR)  # OpenCV用のBGR配列に戻して返す
