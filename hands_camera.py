import os  # 音声ファイルのパス作成と存在確認に使う標準ライブラリ
import random  # 相手の手をランダムに選ぶための標準ライブラリ
import subprocess  # カメラを止めずにバックグラウンドで音声再生するための標準ライブラリ
import time  # タイムスタンプ生成やカウントダウン計測に使う標準ライブラリ

import cv2  # カメラ映像の取得・描画・ウィンドウ表示を行うOpenCVライブラリ
import mediapipe as mp  # 手の骨格検出・ジェスチャー認識を行うMediaPipeライブラリ
from huggingface_hub import hf_hub_download  # Hugging Faceからモデルをダウンロードする関数
from mediapipe.tasks.python import BaseOptions, vision  # MediaPipe Tasks APIの設定とVisionモジュール
from ui import draw_janken_ui, draw_start_screen  # スタート画面とじゃんけんUIを描画する自作モジュール

# MediaPipeのジェスチャー名 -> じゃんけんの手（絵文字）への対応表
GESTURE_TO_HAND = {
    "Closed_Fist": "✊",  # 握りこぶし -> グー
    "Victory": "✌️",  # ピースサイン -> チョキ
    "Open_Palm": "✋",  # 開いた手のひら -> パー
}
HANDS = ["✊", "✌️", "✋"]  # 相手（CPU）が出す手の候補リスト

# 音声ファイル（audioフォルダ内）のパス設定
AUDIO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audio")  # このスクリプトと同じ階層にあるaudioフォルダのパス
AUDIO_FILES = {  # イベント名とWAVファイル名の対応表
    "start": os.path.join(AUDIO_DIR, "start.wav"),  # じゃんけん開始時の音声
    "aiko": os.path.join(AUDIO_DIR, "aiko.wav"),  # あいこのときの音声
    "win": os.path.join(AUDIO_DIR, "win.wav"),  # 自分が勝ちのときの音声
    "lose": os.path.join(AUDIO_DIR, "lose.wav"),  # 自分が負けのときの音声
}


def play_sound(name):  # 指定したイベントのWAV音声を非同期（映像を止めずに）で再生する関数
    path = AUDIO_FILES.get(name)  # イベント名に対応するファイルパスを取得
    if path and os.path.exists(path):  # ファイルが存在する場合のみ再生
        subprocess.Popen(["afplay", path])  # macOS標準のafplayコマンドを別プロセスで起動して再生


def judge_janken(player_hand, cpu_hand):  # プレイヤーと相手の手から勝敗を判定する関数
    if player_hand == cpu_hand:  # 同じ手ならあいこ
        return "draw"  # あいこを返す
    if (player_hand, cpu_hand) in {("✊", "✌️"), ("✌️", "✋"), ("✋", "✊")}:  # プレイヤーの勝ちパターンに一致するか判定
        return "win"  # 勝ちを返す
    return "lose"  # それ以外は負けを返す


# gesture_recognizer.taskをhuggingfaceからダウンロードする
model_path = hf_hub_download(
    repo_id="litert-community/MediaPipe-GestureRecognizer",  # モデルのリポジトリID
    filename="gesture_recognizer.task",  # ダウンロードするモデルファイル名
)

# 描画用のユーティリティとスタイルを取得
drawing_utils = vision.drawing_utils  # 手の骨格を描画するユーティリティ
drawing_styles = vision.drawing_styles  # デフォルトの描画スタイル
HAND_CONNECTIONS = vision.HandLandmarksConnections.HAND_CONNECTIONS  # 手の21関節の接続定義

# GestureRecognizerの設定
options = vision.GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path=model_path),  # モデルのパスを指定
    running_mode=vision.RunningMode.VIDEO,  # 動画ストリーム用のVIDEOモードを指定
    num_hands=2,  # 最大2本の手を検出する設定
)

# じゃんけんの状態管理用変数
state = "START"  # ゲーム状態（"START": スタート画面, "IDLE": 待機, "COUNTDOWN": 掛け声中, "DRAW_WAIT": あいこ後の自動再戦待ち, "RESULT": 結果表示）
countdown_start = 0.0  # カウントダウン開始時刻（秒）
draw_wait_start = 0.0  # あいこ表示を開始した時刻（秒）
is_aiko = False  # あいこからの再戦中かどうかのフラグ
fixed_player_hand = None  # 勝負で確定したプレイヤーの手
cpu_hand = None  # 相手（CPU）の出した手
result_text = "Spaceキーでスタート"  # 画面に表示する案内・結果メッセージ
score = {"win": 0, "lose": 0, "draw": 0}  # 勝ち・負け・あいこの累計スコア

with vision.GestureRecognizer.create_from_options(options) as recognizer:  # ジェスチャー認識器を作成して開始
    cap = None  # スタート画面中はカメラをOFFにするためNoneで初期化
    last_timestamp_ms = 0  # 直前フレームのタイムスタンプ（ミリ秒）
    start_screen_img = draw_start_screen()  # スタート画面の画像をあらかじめ生成しておく

    while True:  # 終了キーが押されるまでループを回す
        # スタート画面表示中の処理（カメラはOFFのまま）
        if state == "START":  # スタート画面の場合
            if cap is not None:  # カメラが開いていれば閉じてOFFにする
                cap.release()  # カメラデバイスを解放
                cap = None  # カメラ変数をNoneに戻す
            cv2.imshow("Mediapipe gesture and hand landmarks", start_screen_img)  # スタート画面をウィンドウに表示
            key = cv2.waitKey(30) & 0xFF  # 30ミリ秒キー入力を待機
            if key == ord("q"):  # Qキーで終了
                break
            elif key in (13, ord(" ")):  # Enterキー(13)またはSpaceキーでカメラをONにしてゲーム画面へ移行
                cap = cv2.VideoCapture(0)  # ここで初めてデフォルトカメラ（0番）を開く
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)  # カメラ解像度の幅をHD(1280)に設定
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)  # カメラ解像度の高さをHD(720)に設定
                if not cap.isOpened():  # カメラを開けなかった場合は終了
                    break
                state = "IDLE"  # 待機画面（カメラ対戦画面）へ切り替え
            continue  # スタート画面中はカメラ読み込み・推論をスキップして次のループへ

        rat, frame = cap.read()  # カメラから1フレーム取得する

        if not rat:  # 読み込みに失敗したらループ終了
            break

        # BGR -> RGBに変換して Mediapipe用のImageを作成
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # OpenCV(BGR)をMediaPipe用(RGB)に変換
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)  # MediaPipe Imageを作成

        # 単調増加するタイムスタンプ（ミリ秒）を生成
        timestamp_ms = int(time.monotonic() * 1000)  # 現在時刻をミリ秒に変換
        if timestamp_ms <= last_timestamp_ms:  # 前回以下になった場合は1ミリ秒進める
            timestamp_ms = last_timestamp_ms + 1
        last_timestamp_ms = timestamp_ms  # 今回のタイムスタンプを保存

        # ジェスチャーと骨格を推論
        result = recognizer.recognize_for_video(mp_image, timestamp_ms)  # フレームから手の骨格とジェスチャーを推論

        current_hand = None  # このフレームで認識されたプレイヤーのじゃんけんの手を初期化

        # 検出された手ごとに骨格とラベルを描画する
        if result.hand_landmarks:  # 手が検出された場合
            # カメラフレームの高さ（height）と幅（width）を取得
            h, w, _ = frame.shape  # フレームの高さと幅を取得

            for i, landmarks in enumerate(result.hand_landmarks):  # 検出された各手について処理
                # 手の21点の骨格と接続線を描画
                drawing_utils.draw_landmarks(
                    image=frame,  # 描画先フレーム
                    landmark_list=landmarks,  # 21関節の座標リスト
                    connections=HAND_CONNECTIONS,  # 関節の接続線
                    landmark_drawing_spec=drawing_styles.get_default_hand_landmarks_style(),  # 点のスタイル
                    connection_drawing_spec=drawing_styles.get_default_hand_connections_style(),  # 線のスタイル
                )

                # ジェスチャー名と各スコアを取得
                gesture_text = ""  # 表示するジェスチャー文字列を初期化
                if result.gestures and i < len(result.gestures) and result.gestures[i]:  # ジェスチャー結果がある場合
                    top_gesture = result.gestures[i][0]  # 最も信頼度の高いジェスチャーを取得
                    gesture_text = f"{top_gesture.category_name} ({top_gesture.score: .2f})"  # ジェスチャー名とスコアを整形

                    # じゃんけんの手（✊・✌️・✋）に該当し、スコアが0.5以上なら採用
                    if (
                        current_hand is None  # まだこのフレームの手が決まっておらず
                        and top_gesture.category_name in GESTURE_TO_HAND  # グー・チョキ・パーのいずれかで
                        and top_gesture.score >= 0.5  # 信頼度が0.5以上なら
                    ):
                        current_hand = GESTURE_TO_HAND[top_gesture.category_name]  # 現在の手として保存

                # 手首（0番）の少し上にテキストを表示（元のコード）
                wrist = landmarks[0]  # 手首ランドマークを取得
                x, y = int(wrist.x * w), int(wrist.y * h) - 15  # ピクセル座標に変換して少し上にずらす

                cv2.putText(  # ジェスチャー名とスコアをOpenCVで描画
                    frame,  # 描画先フレーム
                    gesture_text,  # 描画する文字列
                    (max(10, x - 50), max(30, y)),  # 画面外に出ないように調整した座標
                    cv2.FONT_HERSHEY_SIMPLEX,  # フォント種類
                    0.8,  # フォントサイズ
                    (0, 255, 0),  # 文字色（緑）
                    2,  # 線の太さ
                    cv2.LINE_AA,  # アンチエイリアス設定
                )

        # じゃんけんのカウントダウンと勝敗判定
        if state == "COUNTDOWN":  # カウントダウン中の場合
            elapsed = time.monotonic() - countdown_start  # 開始からの経過時間（秒）を計算
            cpu_hand = HANDS[int(elapsed * 10) % len(HANDS)]  # 0.1秒ごとに相手の手（✊・✌️・✋）を切り替え表示

            if is_aiko:  # あいこからの連続勝負の場合
                if elapsed < 1.0:  # 1.0秒未満
                    result_text = "あいこで..."  # あいこ掛け声1
                else:  # 1.0秒以降
                    result_text = "しょ！"  # あいこ掛け声2
                judge_time = 1.2  # 判定開始タイミング（秒）
            else:  # 通常のじゃんけんの場合
                if elapsed < 0.8:  # 0.8秒未満
                    result_text = "じゃん..."  # 掛け声1
                elif elapsed < 1.6:  # 0.8秒〜1.6秒未満
                    result_text = "けん..."  # 掛け声2
                else:  # 1.6秒以降
                    result_text = "ぽん！"  # 掛け声3
                judge_time = 1.8  # 判定開始タイミング（秒）

            if elapsed >= judge_time:  # 判定タイミングに到達したら勝敗を判定
                if current_hand is not None:  # プレイヤーの手が認識できている場合
                    fixed_player_hand = current_hand  # プレイヤーの手を確定
                    cpu_hand = random.choice(HANDS)  # 相手の手を✋・✊・✌️からランダム決定
                    outcome = judge_janken(fixed_player_hand, cpu_hand)  # 勝敗を判定
                    score[outcome] += 1  # スコアを更新
                    if outcome == "draw":  # あいこの場合は勝負が決まるまで自動で続行
                        play_sound("aiko")  # あいこ時の音声（aiko.wav）を再生
                        result_text = "あいこ！もう一回！"  # あいこメッセージを設定
                        is_aiko = True  # 次は「あいこで...しょ！」にする
                        draw_wait_start = time.monotonic()  # あいこ表示の開始時刻を記録
                        state = "DRAW_WAIT"  # 少し待ってから自動でカウントダウンへ戻す状態へ移行
                    else:  # 勝ち・負けが決まった場合
                        play_sound(outcome)  # 勝ちならwin.wav、負けならlose.wavを再生
                        result_text = {"win": "あなたの勝ち！", "lose": "あなたの負け..."}[outcome]  # 勝敗メッセージを設定
                        is_aiko = False  # あいこフラグをリセット
                        state = "RESULT"  # 結果表示状態へ移行
                elif elapsed >= judge_time + 1.0:  # 猶予時間（+1.0秒）を過ぎても手が認識できなかった場合
                    fixed_player_hand = None  # プレイヤーの手をクリア
                    cpu_hand = None  # 相手の手をクリア
                    is_aiko = False  # あいこフラグをリセット
                    result_text = "手が認識できませんでした"  # エラーメッセージを設定
                    state = "IDLE"  # 待機状態へ戻す

        elif state == "DRAW_WAIT":  # あいこ結果を一瞬見せてから自動で「あいこでしょ！」に入る状態
            if time.monotonic() - draw_wait_start >= 1.0:  # 1.0秒表示したら自動で次のカウントダウンへ
                state = "COUNTDOWN"  # カウントダウン状態へ移行
                countdown_start = time.monotonic()  # カウントダウン開始時刻を更新
                fixed_player_hand = None  # 前回のプレイヤーの手をリセット

        # じゃんけんのUI（相手の手の✋・✊・✌️や、カメラ下の今の自分の手）をフレームに重ねて描画
        frame = draw_janken_ui(frame, state, current_hand, cpu_hand, result_text, score)

        cv2.imshow("Mediapipe gesture and hand landmarks", frame)  # ウィンドウにフレームを表示
        key = cv2.waitKey(1) & 0xFF  # 1ミリ秒キー入力を待機
        if key == ord("q"):  # Qキーで終了
            break
        elif key == ord(" ") and state not in ("COUNTDOWN", "DRAW_WAIT"):  # 対戦中以外にSpaceキーでじゃんけん開始
            play_sound("start")  # じゃんけん開始時の音声（start.wav）を再生
            state = "COUNTDOWN"  # カウントダウン状態へ移行
            countdown_start = time.monotonic()  # 開始時刻を記録
            is_aiko = False  # 新規勝負なのであいこフラグをリセット
            fixed_player_hand = None  # 前回のプレイヤーの手をリセット
        elif key == 27:  # Escキー(27)でカメラをOFFにしてスタート画面へ戻る
            if cap is not None:  # カメラが開いていれば解放
                cap.release()  # カメラデバイスを解放してOFFにする
                cap = None  # カメラ変数をNoneに戻す
            state = "START"  # スタート画面へ移行
            is_aiko = False  # あいこフラグをリセット
            fixed_player_hand = None  # プレイヤーの手をクリア
            cpu_hand = None  # 相手の手をクリア
            result_text = "Spaceキーでスタート！"  # メッセージを初期状態に戻す
        elif key == ord("r"):  # Rキーでスコアと状態をリセット
            score = {"win": 0, "lose": 0, "draw": 0}  # スコアを0に戻す
            state = "IDLE"  # 待機状態に戻す
            is_aiko = False  # あいこフラグをリセット
            fixed_player_hand = None  # プレイヤーの手をクリア
            cpu_hand = None  # 相手の手をクリア
            result_text = "Spaceキーでスタート！"  # メッセージを初期状態に戻す

if cap is not None:  # 終了時にカメラが開いていれば解放
    cap.release()  # カメラを解放
cv2.destroyAllWindows()  # 開いたウィンドウをすべて閉じる
