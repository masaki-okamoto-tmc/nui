# nuinui9_v2.py
# nuinui9_v1 からの変更点：SSML処理を削除
#   SSMLタグが分割ロジックをブロックしてストリーミングパイプラインが機能しなかったため除去
#
# nuinui9_v1.py
# nuinui8_v1 からの変更点：GCP TTS をストリーミング方式に変更（call_bedrock_and_speak）
#   - texttospeech_v1beta1.StreamingSynthesize を使用
#   - Bedrockのセグメントを単一gRPCストリームに流し続ける → 初音までの遅延を短縮
#   - ストリーミングレスポンスはWAVヘッダーなしのraw PCM → wave解析不要
#   - speak_sync / enqueue_speech / calibrate は非ストリーミングのまま（短文のため）
#
# nuinui7_v1.py
# nuinui6 系からのアーキテクチャ刷新
#
#   【変更内容】
#     会話バッファ・無音監視の廃止によるシンプル化
#
#     旧アーキテクチャ:
#       ユーザー発話 → バッファ蓄積 → 無音1.5秒 → 判断 → 応答
#
#     新アーキテクチャ（3ケースのみ）:
#       1. カットイン時       → call_bedrock_and_speak（判断スキップ）
#       2. AI発話終了直後     → call_bedrock_and_speak（判断スキップ）
#       3. それ以外           → judge_and_speak を即時実行（無音待ちなし）
#
#     廃止したもの:
#       - conversation_buffer / buffer_lock / add_to_buffer / BUFFER_MAX
#       - silence_monitor / SILENCE_THRESHOLD / last_utterance_time
#       - 先行判定システム（_pre_judgment_*）
#
#   【変更内容】
#     SYSTEM_PROMPT に「必ず2〜3文以内で簡潔に答えてください」を追加
#     検証結果: セグメント数 12→3、総再生時間 55s→13s、初回発話 2.38s→1.55s
#
# （以下は v7 時点のコメント）
# v6 からの変更点：SSML対応（案B: ClaudeにSSMLフラグメントを出力させる）
#
#   【変更内容】
#     1. SYSTEM_PROMPT に SSML 出力指示を追加
#        Claude が <break>、<prosody>、<emphasis>、<phoneme> を文脈に応じて付与する
#        <speak> タグ不要のフラグメント形式で出力させる
#     2. _is_in_tag() 追加：未閉じSSMLタグ途中での文節分割を防ぐ
#     3. call_bedrock_and_speak の polly_worker：TextType='ssml' + <speak> 自動ラップ
#     4. enqueue_speech、speak_sync、calibrate の Polly 呼び出しも ssml に統一
#
# （以下は v6 時点のコメント）
# v5 からの変更点：ERLE・VAD BLOCKログを削除（AEC/カットイン開発フェーズ終了）
#
#   【問題】
#     v2 の動的 VAD 閾値は AI 発話中・非発話中に関わらず常に適用される。
#     高音量時は閾値が高くなるため、AI 非発話中のユーザー音声もブロックされる。
#
#   【変更内容】
#     duplex_callback で ai_speaking に応じて閾値を切り替える。
#       AI 発話中:     VAD_THRESHOLD（動的・高閾値）→ 残留エコーをブロック
#       AI 非発話中:   VAD_THRESHOLD_IDLE = 0.001（固定・低閾値）→ ユーザー音声を通す
#
# （以下は v2 時点のコメント）
#
# （以下は v12 時点のコメント）
# v11 からの変更点：シングル DuplexStream アーキテクチャ
#
#   【根本的な問題】
#     v11 では playback_worker(DuplexStream) と send_audio(InputStream) が
#     別々のストリームで動作しているため、update_ref() と cancel() が非同期 →
#     AEC の参照信号がずれてエコーキャンセルが機能しない。
#
#   【修正内容】
#     1. cancel() の else バグ修正:
#        `self._ring_read = self._ring_write` を削除。
#        参照不足時は ref=ゼロのまま ring_read を動かさない（cl04 方式）。
#
#     2. _play_pcm バッファ追加:
#        playback_worker が PCM データを _play_pcm に積み、
#        DuplexStream コールバックがフレームごとに消費する。
#
#     3. playback_worker をシンプル化:
#        内部 DuplexStream を廃止。_play_pcm に積んでドレイン待ち。
#
#     4. send_audio を単一 DuplexStream に変更:
#        sd.InputStream → sd.Stream（DuplexStream）。
#        同一コールバック内で再生・update_ref・cancel を実行 → 同期保証。
#
#     5. do_cutin() 修正:
#        sd.stop() を削除。_play_pcm をクリア。
#
# （以下は v11 時点のコメント）
# v10 からの変更点：
#   カットイン後の AEC リセット方式を変更
#   変更箇所：
#     SpeexAECCanceller.reset(): フィルタ係数（_aec）を破棄しないソフトリセットに変更
#     → リングバッファのみクリアし、収束済みフィルタを保持する
#     → カットインのたびに再収束（約10秒）が必要だった問題を解消
#
# （以下は v7 時点のコメント）
# v6 からの変更点：
#   EchoCanceller（独自相関キャンセラー）を
#   SpeexAECCanceller（SpeexDSP, ERLE 25dB 実証済み）に置き換え
#   変更箇所：
#     1. SpeexAEC / SpeexAECCanceller クラス追加（旧 EchoCanceller を削除）
#     2. playback_worker: echo_canceller.update_ref() → aec_canceller.push_ref()
#     3. audio_callback:  echo_canceller.cancel()     → aec_canceller.cancel()
#     4. main: echo_canceller.calibrate() 削除（不要）
#   その他は v6 と完全に同一

import asyncio
import subprocess
import sounddevice as sd
import numpy as np
import boto3
import json
import threading
import queue
import os
import io
import wave
import time
from google.cloud import texttospeech_v1beta1 as texttospeech
import scipy.signal
import ctypes
import ctypes.util
import usb.core
import usb.util
from collections import deque, Counter
from tuning import Tuning
from resemblyzer import VoiceEncoder, preprocess_wav
from amazon_transcribe.client import TranscribeStreamingClient
from amazon_transcribe.auth import StaticCredentialResolver
from amazon_transcribe.handlers import TranscriptResultStreamHandler
from amazon_transcribe.model import TranscriptEvent

# ---- 設定 ----
RESPEAKER_INDEX      = 0
SAMPLE_RATE          = 16000
CHANNELS             = 6
CHUNK_SIZE           = 1024
REGION               = "ap-northeast-1"
AWS_PROFILE          = os.environ.get("AWS_PROFILE", "toro")
MODEL_ID             = "apac.anthropic.claude-3-5-sonnet-20241022-v2:0"
VOICE_ID             = "ja-JP-Chirp3-HD-Vindemiatrix"
SENTENCE_ENDINGS     = ("。", "、", "？", "！", "?", "!", "\n")
VOLUME               = 3.0
MIN_CHARS            = 15
CUTIN_MIN_CHARS      = 10
CUTIN_RESUME_DELAY   = 0.4
ECHO_MATCH_THRESHOLD = 0.2
SPEAKER_WARMUP_MS    = 0 #100

# ---- Resemblyzer設定 ----
RESEMBLE_THRESHOLD    = 0.68
RESEMBLE_HALF_SEC     = SAMPLE_RATE // 2
RESEMBLE_WINDOW_SECS  = 3
RESEMBLE_MIN_CHUNKS   = 3
RESEMBLE_REF_TEXTS    = [
    "五島列島へようこそ。美しい海と豊かな自然をお楽しみください。",
    "今日のおすすめは五島うどんです。もちもちした食感が特徴です。",
    "教会巡りはいかがですか。世界遺産にも登録されています。",
    "五島牛は柔らかくて美味しいですよ。ぜひ味わってみてください。",
    "新上五島町には美しい教会がたくさんあります。",
]

# ---- カットイン設定 ----
CUTIN_CONSEC_COUNT   = 2
USER_VOICE_THRESHOLD = 0.005

# ---- AI発話後即答設定 ----
AI_RESPONSE_WINDOW        = 1.5
WAIT_FOR_TEXT_TIMEOUT     = 5.0
IMMEDIATE_RESPONSE_SILENCE = 0.6   # 即答モード: この秒数無音が続いたら発話終了と判断して応答

# ---- SpeexDSP AEC 設定 ----
AEC_FRAME_SIZE    = CHUNK_SIZE               # 1024 samples = 64 ms
AEC_FILTER_LENGTH = SAMPLE_RATE // 2        # 8000 samples = 500 ms
AEC_WARMUP_FRAMES = 15                       # 収束待ち（≈ 1.0 秒）
AEC_REF_RING_SEC  = 2                        # 参照リングバッファ長（秒）
VAD_THRESHOLD     = 0.002                    # VADゲート閾値（RMS）: キャリブレーションで動的上書き
                                             # AI発話中のみ適用。デフォルト: 残留エコー ~0.001 / ユーザー音声 ~0.003+
VAD_THRESHOLD_IDLE = 0.001                  # AI非発話中の固定低閾値（ユーザー音声を通す）

# ---- カットイン・エコー設定 ----
CUTIN_THRESHOLD      = 0.7
CALIB_DURATION       = 1.0
MAX_DELAY_SAMPLES    = 8000

# ---- 直接呼びかけキーワード ----
DIRECT_CALL_KEYWORDS = ["ぬい", "ぬいちゃん", "脱い", "縫い", "抜い", "塗い"]

# ---- 点呼設定（起動時にターミナルで入力） ----
# 名前は起動時に入力する。デフォルトはフォールバック用。
DEFAULT_NAMES = ["岡本さん", "小笠原さん", "山口さん", "じゅんさん"]
SEAT_LABELS   = ["運転席", "助手席", "後部右", "後部左"]

# 座席→名前マッピング（点呼で確定）
speaker_names: dict = {}   # {"運転席": "岡本さん", ...}

SEAT_RESPONSES = {
    "運転席": "運転手さんばいね。安全運転で、よう頼んどくばい。",
    "助手席": "助手席ん人ばいね。よろしゅう頼んどくけん。",
    "後部右": "右後ろん席ん人ばいね。よろしゅう頼んどくけん。",
    "後部左": "左後ろの席ん人ばいね。よろしゅう頼んどくけん。",
    "不明":   "よろしゅう頼んどくけん。",
}

# ---- 誤認識修正辞書 ----
REPLACE_DICT = {
    "脱い":       "ぬい",
    "縫い":       "ぬい",
    "めいちゃん":       "ぬい",
    "あご出し":   "あご出汁",
    "あご山車":   "あご出汁",
    "五頭":       "五島",
    "誤答":       "五島",
    "語頭":       "五島",
    "五棟":       "五島",
    "強盗":       "五島",
    "ごうとう":       "五島",
    "後頭":       "五島",
    "後藤":       "五島",
    "五藤":       "五島",
    "五東":       "五島",
    "五刀":       "五島",
    "ご豆":       "五島",
    "後島":       "五島",
    "五峠":       "五島",
    "五頭牛":     "五島牛",
    "闘牛":       "島牛",
    "後頭牛":     "五島牛",
    "後藤牛":     "五島牛",
    "五藤牛":     "五島牛",
    "五東牛":     "五島牛",
    "五刀牛":     "五島牛",
    "ご豆牛":     "五島牛",
    "五頭うどん": "五島うどん",
    "後頭うどん": "五島うどん",
    "後藤うどん": "五島うどん",
    "後島うどん": "五島うどん",
    "五東うどん": "五島うどん",
    "後藤列島":   "五島列島",
    "五頭列島":   "五島列島",
    "後島列島":   "五島列島",
    "新上後島":   "新上五島",
    "新神戸島":   "新上五島",
    "新上五頭":   "新上五島",
    "新上後藤":   "新上五島",
    "頭が島":     "頭ヶ島",
    "頭ケ島":     "頭ヶ島",
    "青砂が浦":   "青砂ヶ浦",
    "青砂ケ浦":   "青砂ヶ浦",
}

def fix_recognition(text):
    for wrong, correct in REPLACE_DICT.items():
        text = text.replace(wrong, correct)
    return text

def _gcp_synthesize_pcm(tts_client, text: str) -> np.ndarray:
    """GCP TTS プレーンテキスト → float32 numpy配列（WAVヘッダーを除去）"""
    synthesis_input = texttospeech.SynthesisInput(text=text)
    voice = texttospeech.VoiceSelectionParams(language_code="ja-JP", name=VOICE_ID)
    audio_config = texttospeech.AudioConfig(
        audio_encoding=texttospeech.AudioEncoding.LINEAR16,
        sample_rate_hertz=SAMPLE_RATE,
    )
    response = tts_client.synthesize_speech(
        input=synthesis_input, voice=voice, audio_config=audio_config
    )
    with wave.open(io.BytesIO(response.audio_content)) as wf:
        pcm = wf.readframes(wf.getnframes())
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0

_GCP_STREAM_RATE  = 24000                    # GCPストリーミングのデフォルト出力レート
_RESAMPLE_UP      = 2                        # 24000→16000 = 2/3
_RESAMPLE_DOWN    = 3
_MIN_BUF_SAMPLES  = int(0.2 * SAMPLE_RATE)  # 再生開始前の最小バッファ（200ms）

def _flush_pre_buf(pre_buf):
    """再生開始前バッファを一括リサンプリングして play_queue に投入する（warmup付き）。"""
    if not pre_buf:
        return
    combined  = np.concatenate(pre_buf)
    resampled = scipy.signal.resample_poly(combined, _RESAMPLE_UP, _RESAMPLE_DOWN).astype(np.float32)
    resampled = np.clip(resampled * VOLUME, -1.0, 1.0)
    play_queue.put((add_warmup_noise(np.ascontiguousarray(resampled)), False))

# ---- システムプロンプト ----
SYSTEM_PROMPT = """あなたは五島列島の観光案内AI「ぬい」です。
五島弁で親しみやすく、簡潔に日本語の会話文で答えてください。
番号付きリストや箇条書きは使わず、自然な話し言葉で答えてください。
必ず2〜3文以内で簡潔に答えてください。
車内の全員の会話を把握した上で各話者に適切に応答してください。
AIとしての自己紹介を求められたら「ぬい」または「ぬいちゃん」と名乗ってください。

マークダウン記法（*、**、#など）は使わないでください。
XMLタグやSSMLタグ（<break>、<prosody>など）は一切使わないでください。"""

JUDGE_PROMPT = """あなたは五島列島の観光案内AI「ぬい」です。
車内の会話を聞いて、自分が介入すべきかどうかを判断してください。

【介入すべき場合】
- 「ぬい」「ぬいちゃん」など直接話しかけられた
- 「〜はどこ？」「〜を教えて」など情報を求めている
- 「〜に行きたい」「〜が食べたい」など具体的な希望・要望
- 困っている・迷っている様子があり自分が助けになれる

【介入すべきでない場合】
- 乗客同士が会話・雑談しているだけで情報を求めていない
- 「〜したいなあ」「〜だよね」など感想や独り言
- 完全に個人的な話で観光と無関係
- すでに解決済みで追加情報不要

判断に迷ったら介入しないでください。
介入すべきなら yes、すべきでないなら no の1語だけを出力してください。
他の文字・記号・改行は一切出力しないでください。"""

# ---- 話者角度定義 ----
SPEAKER_ZONES = [
    ("後部右",  271,  22),
    ("運転席",   23,  92),
    ("助手席",   93, 180),
    ("後部左",  181, 270),
]

def get_speaker_from_angle(angle):
    for name, low, high in SPEAKER_ZONES:
        if low <= high:
            if low <= angle <= high:
                return name
        else:
            if angle >= low or angle <= high:
                return name
    return "不明"

# ---- 会話履歴管理 ----
MAX_HISTORY  = 20
HISTORY_DIR  = "history"
HISTORY_FILE      = os.path.join(HISTORY_DIR, "shared.json")
CALIBRATION_FILE  = os.path.join(HISTORY_DIR, "calibration.npz")
os.makedirs(HISTORY_DIR, exist_ok=True)

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_history(history):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

conversation_history = load_history()

def add_history(role, content):
    conversation_history.append({"role": role, "content": content})
    while len(conversation_history) > MAX_HISTORY * 2:
        conversation_history.pop(0)
        conversation_history.pop(0)
    save_history(conversation_history)

# ---- AIエコー照合 ----
last_ai_response      = ""
last_ai_response_lock = threading.Lock()

def update_last_ai_response(text):
    global last_ai_response
    with last_ai_response_lock:
        last_ai_response = text

def _normalize_echo(text: str) -> str:
    """
    エコー照合用テキスト正規化。
    Transcribeは漢字で返し、Polly音声はひらがなで発話するため
    表記ゆれをひらがなに統一して照合精度を上げる。

    変換ルール:
      - 全角→半角（英数字・記号）
      - カタカナ→ひらがな
      - 頻出漢字→ひらがな（固定辞書）
      - 句読点・記号を除去
    """
    import unicodedata

    # 全角英数・記号 → 半角
    text = unicodedata.normalize("NFKC", text)

    # カタカナ → ひらがな
    result = []
    for ch in text:
        cp = ord(ch)
        if 0x30A1 <= cp <= 0x30F6:   # ァ〜ヶ
            result.append(chr(cp - 0x60))
        else:
            result.append(ch)
    text = "".join(result)

    # 頻出漢字 → ひらがな（Pollyが読む代表的な表記）
    KANJI_MAP = {
        "私":     "わたし",
        "僕":     "ぼく",
        "俺":     "おれ",
        "皆":     "みんな",
        "皆さん": "みなさん",
        "今日":   "きょう",
        "明日":   "あした",
        "五島":   "ごとう",
        "列島":   "れっとう",
        "観光":   "かんこう",
        "案内":   "あんない",
        "初":     "はじ",
        "教":     "おし",
        "何":     "なに",
        "声":     "こえ",
        "気":     "き",
        "島":     "しま",
        "海":     "うみ",
        "人":     "ひと",
        "話":     "はなし",
    }
    # 長いキーから順に適用（部分一致の誤置換を防ぐ）
    for kanji, hira in sorted(KANJI_MAP.items(), key=lambda x: -len(x[0])):
        text = text.replace(kanji, hira)

    # 句読点・空白・記号を除去
    text = "".join(ch for ch in text if ch not in "。、！？!?「」『』・ ")

    return text


def is_ai_echo(recognized_text, ai_text, threshold=ECHO_MATCH_THRESHOLD):
    if not ai_text or not recognized_text:
        return False

    # 正規化してから照合（表記ゆれを吸収）
    rec_norm = _normalize_echo(recognized_text)
    ai_norm  = _normalize_echo(ai_text)

    chunk_size   = 4
    match_count  = 0
    total_chunks = 0
    for i in range(0, len(rec_norm) - chunk_size + 1, 2):
        chunk = rec_norm[i:i+chunk_size]
        total_chunks += 1
        if chunk in ai_norm:
            match_count += 1
    if total_chunks == 0:
        return False
    return (match_count / total_chunks) >= threshold

# ---- スピーカー起動ノイズバースト ----
def add_warmup_noise(audio):
    n_samples = int(SAMPLE_RATE * SPEAKER_WARMUP_MS / 1000)
    if n_samples <= 0:
        return np.ascontiguousarray(audio.copy())
    noise        = np.ones(n_samples, dtype=np.float32)
    fade_samples = min(int(SAMPLE_RATE * 0.01), n_samples // 2)
    if fade_samples > 0:
        noise[:fade_samples]  = np.linspace(0, 1, fade_samples)
        noise[-fade_samples:] = np.linspace(1, 0, fade_samples)
    result = np.concatenate([noise, audio])
    return np.ascontiguousarray(result.copy())

# ============================================================
# SpeexDSP AEC（v7 新規追加・EchoCanceller を完全置き換え）
# ============================================================

def _load_speexdsp() -> ctypes.CDLL:
    name = ctypes.util.find_library("speexdsp")
    if name:
        return ctypes.CDLL(name)
    for path in [
        "/opt/homebrew/lib/libspeexdsp.dylib",
        "/usr/local/lib/libspeexdsp.dylib",
        "/usr/lib/libspeexdsp.so.1",
    ]:
        try:
            return ctypes.CDLL(path)
        except OSError:
            pass
    raise RuntimeError(
        "libspeexdsp が見つかりません。brew install speexdsp を実行してください。"
    )


class _SpeexAEC:
    """SpeexDSP Echo Canceller の低レベルラッパー（内部用）"""

    def __init__(self, frame_size: int, filter_length: int, sample_rate: int):
        lib = _load_speexdsp()

        self._new         = lib.speex_echo_state_init
        self._new.restype = ctypes.c_void_p

        self._destroy            = lib.speex_echo_state_destroy
        self._destroy.argtypes   = [ctypes.c_void_p]

        self._process            = lib.speex_echo_cancellation
        self._process.argtypes   = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int16),
            ctypes.POINTER(ctypes.c_int16),
            ctypes.POINTER(ctypes.c_int16),
        ]

        self._ctl                = lib.speex_echo_ctl
        self._ctl.argtypes       = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]

        self.frame_size = frame_size
        self._state     = self._new(ctypes.c_int(frame_size),
                                    ctypes.c_int(filter_length))
        if not self._state:
            raise RuntimeError("speex_echo_state_init failed")

        sr = ctypes.c_int(sample_rate)
        self._ctl(self._state, 24, ctypes.byref(sr))  # SPEEX_ECHO_SET_SAMPLING_RATE

    def process(self, mic: np.ndarray, ref: np.ndarray) -> np.ndarray:
        mic_i16 = (mic * 32767).clip(-32768, 32767).astype(np.int16)
        ref_i16 = (ref * 32767).clip(-32768, 32767).astype(np.int16)
        out_i16 = np.zeros(self.frame_size, dtype=np.int16)
        self._process(
            self._state,
            mic_i16.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            ref_i16.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            out_i16.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        )
        return (out_i16 / 32767.0).astype(np.float32)

    def __del__(self):
        if hasattr(self, "_state") and self._state:
            self._destroy(self._state)


class SpeexAECCanceller:
    """
    v6 の EchoCanceller と同一インターフェース。

    変更点：
      calibrate()  → 不要（何もしない）
      update_ref() → push_ref()  に改名（playback_worker で呼ぶ）
      cancel()     → SpeexDSP でエコー除去した float32 を返す

    内部動作：
      push_ref() で再生音をリングバッファに積む
      cancel()   でマイクフレームと同長の参照を取り出し SpeexDSP へ
    """

    def __init__(self):
        self._aec  = _SpeexAEC(AEC_FRAME_SIZE, AEC_FILTER_LENGTH, SAMPLE_RATE)
        self._ring = np.zeros(
            AEC_REF_RING_SEC * SAMPLE_RATE, dtype=np.float32
        )
        self._ring_write = 0      # 次に書く位置
        self._ring_read  = 0      # 次に読む位置
        self._lock       = threading.Lock()
        self._frame_count = 0     # 収束待ちカウンタ
        self.calibrated   = True  # v6 互換フラグ（常に True）

    # --------------------------------------------------
    # v6 互換: calibrate（何もしない）
    # --------------------------------------------------
    def calibrate(self):
        print("✅ SpeexDSP AEC 初期化完了（キャリブレーション不要）")
        print(f"   frame_size    = {AEC_FRAME_SIZE} samples "
              f"({AEC_FRAME_SIZE/SAMPLE_RATE*1000:.0f} ms)")
        print(f"   filter_length = {AEC_FILTER_LENGTH} samples "
              f"({AEC_FILTER_LENGTH/SAMPLE_RATE*1000:.0f} ms)")

    # --------------------------------------------------
    # 再生音を参照リングバッファに積む（playback_worker から呼ぶ）
    # v6 の update_ref() と同一シグネチャ
    # --------------------------------------------------
    def update_ref(self, play_audio: np.ndarray):
        with self._lock:
            n    = len(play_audio)
            size = len(self._ring)
            for i in range(n):
                self._ring[self._ring_write % size] = play_audio[i]
                self._ring_write += 1

    # --------------------------------------------------
    # マイク音声（1フレーム）のエコーを除去して返す
    # v6 の cancel() と同一シグネチャ
    # --------------------------------------------------
    def cancel(self, mic_audio: np.ndarray) -> np.ndarray:
        n    = len(mic_audio)
        size = len(self._ring)

        with self._lock:
            # 参照フレームをリングから取り出す
            ref = np.zeros(n, dtype=np.float32)
            available = self._ring_write - self._ring_read
            if available >= n:
                for i in range(n):
                    ref[i] = self._ring[self._ring_read % size]
                    self._ring_read += 1
            # else: 参照不足 → ref=ゼロのまま（ring_read は動かさない）

        # SpeexDSP はフレームサイズ固定なのでパディング
        if n < AEC_FRAME_SIZE:
            pad_mic = np.zeros(AEC_FRAME_SIZE, dtype=np.float32)
            pad_ref = np.zeros(AEC_FRAME_SIZE, dtype=np.float32)
            pad_mic[:n] = mic_audio
            pad_ref[:n] = ref
            result = self._aec.process(pad_mic, pad_ref)
            return result[:n]
        elif n == AEC_FRAME_SIZE:
            result = self._aec.process(mic_audio, ref)
        else:
            # n > AEC_FRAME_SIZE（CHUNK_SIZE と一致している前提）
            result = self._aec.process(mic_audio[:AEC_FRAME_SIZE], ref[:AEC_FRAME_SIZE])
            result = np.concatenate([result, mic_audio[AEC_FRAME_SIZE:]])

        # 収束待ち中はゼロを返す（Transcribe に雑音を送らない）
        self._frame_count += 1
        if self._frame_count <= AEC_WARMUP_FRAMES:
            return np.zeros_like(result)

        return result

    def reset(self):
        """ソフトリセット：リングバッファのみクリア。フィルタ係数は保持する。
        カットイン後に呼ぶ。収束済みのフィルタを破棄しないことで再収束待ちを防ぐ。"""
        with self._lock:
            self._ring[:]    = 0.0
            self._ring_write = 0
            self._ring_read  = 0
            # _aec（フィルタ係数）はそのまま保持


# ---- Resemblyzer ----
class ResemblyzerDetector:
    def __init__(self):
        self.encoder   = VoiceEncoder()
        self.ref_emb   = None
        self.threshold = RESEMBLE_THRESHOLD
        self.buffer    = deque(maxlen=RESEMBLE_WINDOW_SECS * 2)
        self.sims      = deque(maxlen=RESEMBLE_WINDOW_SECS * 2)
        self.lock      = threading.Lock()

    def _get_embedding(self, audio):
        if len(audio) < SAMPLE_RATE * 0.3:
            return None
        try:
            wav = preprocess_wav(audio, source_sr=SAMPLE_RATE)
            if len(wav) < SAMPLE_RATE * 0.3:
                return None
            return self.encoder.embed_utterance(wav)
        except Exception:
            return None

    def _cosine_similarity(self, a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def _record_while_playing(self, audio):
        """v2: DuplexStream + AEC で再生・録音を同期実行。(raw, aec) を返す。"""
        recorded_raw = []
        recorded_aec = []
        play_pos = [0]
        done     = [False]

        def callback(indata, outdata, frames, time_info, status):
            # 再生
            pos = play_pos[0]
            end = min(pos + frames, len(audio))
            n   = end - pos
            outdata.fill(0)
            if n > 0:
                chunk = audio[pos:end]
                if n < frames:
                    chunk = np.pad(chunk, (0, frames - n))
                outdata[:, 0] = chunk
                if outdata.shape[1] > 1:
                    outdata[:, 1] = chunk
                aec_canceller.update_ref(chunk)
                play_pos[0] = end
            else:
                aec_canceller.update_ref(np.zeros(frames, dtype=np.float32))
                done[0] = True
            # 録音 + AEC
            mono      = indata[:, 1].copy()
            cancelled = aec_canceller.cancel(mono)
            recorded_raw.append(mono)
            recorded_aec.append(cancelled)

        with sd.Stream(device=RESPEAKER_INDEX, samplerate=SAMPLE_RATE,
                       dtype="float32", channels=(CHANNELS, 2),
                       blocksize=CHUNK_SIZE, callback=callback):
            while not done[0]:
                time.sleep(0.02)
            time.sleep(0.1)

        raw = np.concatenate(recorded_raw) if recorded_raw else np.zeros(SAMPLE_RATE, dtype=np.float32)
        aec = np.concatenate(recorded_aec) if recorded_aec else np.zeros(SAMPLE_RATE, dtype=np.float32)
        return raw, aec

    def calibrate(self, tts_client):
        global CUTIN_THRESHOLD, VAD_THRESHOLD
        print("\n🔧 Resemblyzer キャリブレーション開始...")
        ref_embeddings = []
        ai_sims        = []
        cutin_vols     = []
        aec_residuals  = []   # v2: AEC残留RMS（収束後 texts 3-5 で測定）

        for i, text in enumerate(RESEMBLE_REF_TEXTS):
            audio = _gcp_synthesize_pcm(tts_client, text)
            audio = np.clip(audio * VOLUME, -1.0, 1.0)
            audio = np.ascontiguousarray(audio.copy())

            recorded, aec_out = self._record_while_playing(audio)  # v2: (raw, aec)
            vol     = float(np.abs(recorded).mean())
            aec_rms = float(np.sqrt(np.mean(aec_out ** 2)))
            cutin_vols.append(vol)

            # texts 1-2 は AEC 未収束のため除外、texts 3-5 のみ使用
            if i >= 2:
                aec_residuals.append(aec_rms)

            # ERLE 表示
            raw_rms = float(np.sqrt(np.mean(recorded ** 2)))
            if raw_rms > 0 and aec_rms > 0:
                erle = 10 * np.log10(raw_rms ** 2 / aec_rms ** 2)
                erle_str = f"{erle:.1f}dB"
            else:
                erle_str = "N/A"

            emb = self._get_embedding(recorded)
            if emb is not None:
                ref_embeddings.append(emb)
                print(f"  リファレンス{i+1} ✅  回り込み:{vol:.4f}  AEC残留:{aec_rms:.4f}  ERLE:{erle_str}")
            else:
                print(f"  リファレンス{i+1} ⚠️  回り込み:{vol:.4f}  AEC残留:{aec_rms:.4f}  ERLE:{erle_str}")
            time.sleep(0.3)

        if not ref_embeddings:
            print("⚠️ リファレンス作成失敗 → デフォルト値で動作")
            return

        with self.lock:
            self.ref_emb = np.mean(ref_embeddings, axis=0)

        for emb in ref_embeddings:
            sim = self._cosine_similarity(self.ref_emb, emb)
            ai_sims.append(sim)

        ai_sim_avg     = np.mean(ai_sims)
        auto_threshold = ai_sim_avg * 0.75
        with self.lock:
            self.threshold = auto_threshold

        cutin_vol_max   = max(cutin_vols)
        CUTIN_THRESHOLD = cutin_vol_max * 1.5

        # v5: 動的 VAD 閾値 — AEC残留RMS の中央値（median）から算出
        # max は外れ値（AEC未収束フレームなど）の影響を受けやすいため median を使用
        if aec_residuals:
            median_aec_residual = float(np.median(aec_residuals))
            VAD_THRESHOLD       = max(median_aec_residual * 2.0, 0.001)
        else:
            # フォールバック: 回り込み平均音量から算出（v1方式）
            avg_echo_rms        = float(np.mean(cutin_vols))
            median_aec_residual = None
            VAD_THRESHOLD       = max(avg_echo_rms * 0.15, 0.001)

        print(f"\n✅ Resemblyzer キャリブレーション完了")
        print(f"   AI音声平均類似度:  {ai_sim_avg:.4f}")
        print(f"   自動しきい値:      {auto_threshold:.4f}")
        print(f"   CUTIN_THRESHOLD:   {CUTIN_THRESHOLD:.4f}")
        if median_aec_residual is not None:
            print(f"   AEC残留中央値(3-5):{median_aec_residual:.4f}")
        print(f"   動的VAD閾値:       {VAD_THRESHOLD:.4f}")
        if VAD_THRESHOLD > 0.015:
            print(f"   ⚠️  VAD閾値が高めです（{VAD_THRESHOLD:.4f} > 0.015）"
                  f" → カットイン検出が難しくなる可能性があります。音量を下げることを検討してください。")

    def update(self, audio_chunk):
        with self.lock:
            if self.ref_emb is None:
                return None
            self.buffer.append(audio_chunk.copy())
            if len(self.buffer) < RESEMBLE_MIN_CHUNKS:
                return None
            cumulative = np.concatenate(list(self.buffer))
            ref_emb    = self.ref_emb.copy()
            threshold  = self.threshold

        emb = self._get_embedding(cumulative)
        if emb is None:
            return None

        sim = self._cosine_similarity(ref_emb, emb)
        with self.lock:
            self.sims.append(sim)
            recent_avg = np.mean(list(self.sims)[-3:])

        return recent_avg > threshold

    def reset(self):
        with self.lock:
            self.buffer.clear()
            self.sims.clear()

    def load_from_file(self, path):
        """保存済みキャリブレーション結果を読み込む。成功すればTrue。"""
        global CUTIN_THRESHOLD, VAD_THRESHOLD
        if not os.path.exists(path):
            return False
        try:
            data = np.load(path)
            with self.lock:
                self.ref_emb   = data["ref_emb"].astype(np.float32)
                self.threshold = float(data["threshold"])
            CUTIN_THRESHOLD = float(data["cutin_threshold"])
            VAD_THRESHOLD   = float(data["vad_threshold"])
            print(f"✅ キャリブレーション読込: {path}")
            print(f"   自動しきい値:     {self.threshold:.4f}")
            print(f"   CUTIN_THRESHOLD:  {CUTIN_THRESHOLD:.4f}")
            print(f"   VAD_THRESHOLD:    {VAD_THRESHOLD:.4f}")
            return True
        except Exception as e:
            print(f"⚠️ キャリブレーション読込失敗: {e}")
            return False

    def save_to_file(self, path):
        """キャリブレーション結果を保存する。"""
        with self.lock:
            if self.ref_emb is None:
                return
            ref_emb   = self.ref_emb.copy()
            threshold = float(self.threshold)
        try:
            np.savez(
                path,
                ref_emb=ref_emb,
                threshold=threshold,
                cutin_threshold=float(CUTIN_THRESHOLD),
                vad_threshold=float(VAD_THRESHOLD),
            )
            print(f"💾 キャリブレーション保存: {path}")
        except Exception as e:
            print(f"⚠️ キャリブレーション保存失敗: {e}")

# ---- ReSpeaker初期化 ----
VENDOR_ID  = 0x2886
PRODUCT_ID = 0x0018

def init_respeaker():
    dev = usb.core.find(idVendor=VENDOR_ID, idProduct=PRODUCT_ID)
    if not dev:
        raise RuntimeError("ReSpeaker が見つかりません")
    return Tuning(dev)

# ---- グローバル状態 ----
# v7: echo_canceller → aec_canceller（SpeexDSP）
aec_canceller        = SpeexAECCanceller()
resemblyzer_detector = ResemblyzerDetector()
play_queue           = queue.Queue()

# v12: playback_worker → DuplexStream コールバック間でのPCM共有バッファ
import collections as _collections
_play_pcm      = _collections.deque()   # deque of np.ndarray（float32）
_play_pcm_pos  = [0]                    # 先頭チャンクの読み取り位置
_play_pcm_lock = threading.Lock()

def _playback_enqueue(audio: np.ndarray):
    """合成済み音声を PCM バッファに積む（playback_worker から呼ぶ）"""
    with _play_pcm_lock:
        _play_pcm.append(audio)

def _get_play_frame(frames: int) -> np.ndarray:
    """PCM バッファから frames サンプル取り出す（DuplexStream コールバックから呼ぶ）"""
    out = np.zeros(frames, dtype=np.float32)
    remaining = frames
    out_pos   = 0
    with _play_pcm_lock:
        while remaining > 0 and _play_pcm:
            chunk = _play_pcm[0]
            pos   = _play_pcm_pos[0]
            n     = min(remaining, len(chunk) - pos)
            out[out_pos:out_pos + n] = chunk[pos:pos + n]
            out_pos   += n
            remaining -= n
            _play_pcm_pos[0] = pos + n
            if _play_pcm_pos[0] >= len(chunk):
                _play_pcm.popleft()
                _play_pcm_pos[0] = 0
    return out
ai_speaking            = False
ai_speaking_start_time = 0.0   # AI発話開始時刻（カットイン抑制に使用）
ai_speaking_ended_time = 0.0
just_cutin           = False
cutin_in_progress    = False
wait_for_user_text        = False
wait_for_user_text_time   = 0.0
_last_speech_time         = 0.0   # 最後のtranscript（partial/final）到着時刻
_pending_immediate_text   = None  # (text, speaker): 即答モードで発話終了待ち中のテキスト
_main_loop                = None  # asyncio ループ（resemblyzer_monitor から応答発火に使用）
resemble_buffer      = []
resemble_buffer_lock = threading.Lock()

# ---- GCP TTS クライアント（サービスアカウント認証・起動時に1回だけ作成し使い回す） ----
_tts_client = texttospeech.TextToSpeechClient()

# ---- AWS認証 ----
def get_credentials():
    session = boto3.Session(profile_name=AWS_PROFILE)
    creds   = session.get_credentials().get_frozen_credentials()
    return creds.access_key, creds.secret_key, creds.token

# ---- 再生スレッド ----
def playback_worker():
    """
    v12: DuplexStream は send_audio() が単一で保持する。
    playback_worker は PCM バッファに積んでドレイン待ちするだけ。
    実際の再生・update_ref・AEC は send_audio の DuplexStream コールバックが行う。
    """
    global ai_speaking, ai_speaking_start_time, ai_speaking_ended_time
    while True:
        item = play_queue.get()
        if item is None:
            continue
        audio, is_last = item

        if audio is None:
            # 終了マーカー: 全セグメント再生完了を待って ai_speaking を解除
            while True:
                with _play_pcm_lock:
                    if not _play_pcm:
                        break
                time.sleep(0.02)
            time.sleep(0.05)  # 最終フレームの再生完了待ち
            ai_speaking            = False
            ai_speaking_ended_time = time.time()
            resemblyzer_detector.reset()
            continue

        if not ai_speaking:
            ai_speaking_start_time = time.time()
        ai_speaking = True
        resemblyzer_detector.reset()

        # PCM バッファに積む（DuplexStream コールバックがフレームごとに消費）
        _playback_enqueue(audio)

        # enqueue_speech パス（judge_and_speak など）は is_last=True で直接終了を通知
        # call_bedrock_and_speak パスは (None, True) マーカーで終了するためここはスキップ
        if is_last and play_queue.empty():
            while True:
                with _play_pcm_lock:
                    if not _play_pcm:
                        break
                time.sleep(0.02)
            time.sleep(0.05)
            ai_speaking            = False
            ai_speaking_ended_time = time.time()
            resemblyzer_detector.reset()

# ---- カットイン処理 ----
def do_cutin():
    global ai_speaking, just_cutin, cutin_in_progress
    if not ai_speaking:
        return
    if cutin_in_progress:
        return
    cutin_in_progress = True
    print("\n✂️ カットイン検出！再生を停止します")
    while not play_queue.empty():
        try:
            play_queue.get_nowait()
        except queue.Empty:
            break
    # v12: DuplexStream は常時起動のため sd.stop() は不要。PCM バッファのみクリア。
    with _play_pcm_lock:
        _play_pcm.clear()
        _play_pcm_pos[0] = 0
    time.sleep(CUTIN_RESUME_DELAY)
    ai_speaking       = False
    just_cutin        = True
    cutin_in_progress = False
    resemblyzer_detector.reset()
    # v7: カットイン後 SpeexAEC もリセット
    aec_canceller.reset()
    print("🎤 カットイン後の録音再開")

# ---- GCP TTSで音声合成してキューに積む ----
def enqueue_speech(text, tts_client, is_last=False):
    if not text.strip():
        return
    audio = _gcp_synthesize_pcm(tts_client, text)
    audio = np.clip(audio * VOLUME, -1.0, 1.0)
    audio = np.ascontiguousarray(audio.copy())
    audio = add_warmup_noise(audio)
    play_queue.put((audio, is_last))

# ---- GCP TTSで直接再生（点呼用・同期） ----
def speak_sync(text, tts_client):
    if not text.strip():
        return
    audio = _gcp_synthesize_pcm(tts_client, text)
    audio = np.clip(audio * VOLUME, -1.0, 1.0)
    audio = np.ascontiguousarray(audio.copy())
    audio = add_warmup_noise(audio)
    audio = np.ascontiguousarray(audio.copy())

    # playback_worker と同じ DuplexStream 方式で再生しながら push_ref
    play_pos = [0]
    done     = [False]

    def callback(indata, outdata, frames, time_info, status):
        outdata.fill(0)
        pos = play_pos[0]
        end = min(pos + frames, len(audio))
        n   = end - pos
        if n > 0:
            chunk = audio[pos:end]
            if n < frames:
                chunk = np.pad(chunk, (0, frames - n))
            outdata[:, 0] = chunk
            if outdata.shape[1] > 1:
                outdata[:, 1] = chunk
            aec_canceller.update_ref(chunk)
            play_pos[0] = end
        else:
            aec_canceller.update_ref(np.zeros(frames, dtype=np.float32))
            done[0] = True
        # AEC事前学習：再生と同時にマイク音声も処理してフィルタを収束させる
        # 出力は捨てる（通常モード開始前の学習が目的）
        aec_canceller.cancel(indata[:, 1].copy())

    with sd.Stream(device=RESPEAKER_INDEX, samplerate=SAMPLE_RATE,
                   dtype="float32", channels=(CHANNELS, 2),
                   blocksize=CHUNK_SIZE, callback=callback):
        while not done[0]:
            time.sleep(0.02)
        time.sleep(0.1)

    update_last_ai_response(text)

# ---- Bedrockストリーミング → GCP TTSストリーミングで直列再生 ----
def call_bedrock_and_speak(user_text, speaker):
    session = boto3.Session(profile_name=AWS_PROFILE)
    bedrock = session.client("bedrock-runtime", region_name=REGION)

    labeled_text = f"[{speaker}] {user_text}"
    add_history("user", labeled_text)

    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 512,
        "system": SYSTEM_PROMPT,
        "messages": conversation_history
    })

    print(f"\n🤖 ぬい: ", end="", flush=True)

    response = bedrock.invoke_model_with_response_stream(
        modelId=MODEL_ID, body=body
    )

    full_tokens = []

    def bedrock_to_gcp():
        """Bedrock ストリーミング出力を GCP テキスト入力リクエストに変換するジェネレーター。
        Queue を介さず Bedrock → GCP を直接パイプすることで:
          - gRPC の Exception iterating requests! を回避
          - セグメント境界なく1ストリームで全文を合成（音声の連続性を確保）
        """
        # 設定リクエスト（最初に1回だけ）
        yield texttospeech.StreamingSynthesizeRequest(
            streaming_config=texttospeech.StreamingSynthesizeConfig(
                voice=texttospeech.VoiceSelectionParams(language_code="ja-JP", name=VOICE_ID),
            )
        )

        # Bedrock トークンを蓄積しながら適切な粒度でテキストリクエストを送信
        buf        = ""
        first_sent = False
        for event in response["body"]:
            chunk = json.loads(event["chunk"]["bytes"])
            if chunk["type"] != "content_block_delta":
                continue
            token = chunk["delta"]["text"]
            print(token, end="", flush=True)
            full_tokens.append(token)
            buf += token

            should_send = False
            if not first_sent and len(buf) >= MIN_CHARS:
                should_send = True
            elif first_sent and buf.endswith(SENTENCE_ENDINGS):
                should_send = True

            if should_send and buf.strip():
                yield texttospeech.StreamingSynthesizeRequest(
                    input=texttospeech.StreamingSynthesisInput(text=buf.strip())
                )
                buf        = ""
                first_sent = True

        # 残りのバッファ
        if buf.strip():
            yield texttospeech.StreamingSynthesizeRequest(
                input=texttospeech.StreamingSynthesisInput(text=buf.strip())
            )

    # GCP ストリーミング TTS: Bedrock→GCP 直接パイプで音声を受信しながら再生
    gcp_client = texttospeech.TextToSpeechClient()
    pre_buf    = []
    pre_len    = 0
    started    = False

    for r in gcp_client.streaming_synthesize(bedrock_to_gcp()):
        if not r.audio_content:
            continue
        pcm = np.frombuffer(r.audio_content, dtype=np.int16).astype(np.float32) / 32768.0

        if not started:
            pre_buf.append(pcm)
            pre_len += int(len(pcm) * _RESAMPLE_UP / _RESAMPLE_DOWN)
            if pre_len >= _MIN_BUF_SAMPLES:
                _flush_pre_buf(pre_buf)
                pre_buf = []
                started = True
        else:
            resampled = scipy.signal.resample_poly(pcm, _RESAMPLE_UP, _RESAMPLE_DOWN).astype(np.float32)
            resampled = np.clip(resampled * VOLUME, -1.0, 1.0)
            play_queue.put((np.ascontiguousarray(resampled), False))

    # バッファが最小に達しないまま終了した場合（応答が短いとき）
    if not started:
        _flush_pre_buf(pre_buf)

    # 終了マーカーを投入（play_queue が空でも確実に届く）
    play_queue.put((None, True))

    full_response = "".join(full_tokens).strip()
    add_history("assistant", full_response)
    update_last_ai_response(full_response)
    print()

# ---- LLM判定：介入すべきか（B案: yes/no のみ → 本文は call_bedrock_and_speak）----
def judge_and_speak(user_text, speaker):
    """final transcript 到着時に即時呼び出す。
    B案: 判定は yes/no のみを短い Bedrock 呼び出しで取得し、
    yes なら本文生成はストリーミング経路 (call_bedrock_and_speak) に委譲する。
    """
    if ai_speaking:
        return

    t_entry = time.time()   # 判定開始時刻（新発話到着チェック用）
    session = boto3.Session(profile_name=AWS_PROFILE)
    bedrock = session.client("bedrock-runtime", region_name=REGION)

    history_text = "\n".join([
        f"{'ぬい' if m['role'] == 'assistant' else '乗員'}: {m['content']}"
        for m in conversation_history[-10:]
    ])
    judge_input = f"""【これまでの会話の流れ】
{history_text}

【直近の発言（判定対象）】
{speaker}: {user_text}"""

    print(f"\n🔍 判定中... [{speaker}]: {user_text}")

    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 4,
        "system": JUDGE_PROMPT,
        "messages": [{"role": "user", "content": judge_input}]
    })
    try:
        response    = bedrock.invoke_model(modelId=MODEL_ID, body=body)
        result_text = json.loads(response["body"].read())["content"][0]["text"]
        decision    = result_text.strip().lower()
        print(f"📊 判定: {decision!r}")
    except Exception as e:
        print(f"判定エラー: {e}")
        return

    should_respond = decision.startswith("yes")
    if not should_respond:
        print("🔇 介入しない")
        return

    # 判定中に誰かが話していたら中止
    if _last_speech_time > t_entry:
        print("🔇 判定中に新発話を検出 → 中止")
        return

    # AI発話中に割り込まれた場合も中止
    if ai_speaking:
        print("🔇 判定完了時にAI発話中 → 中止")
        return

    print(f"💡 介入決定 → 本文生成（streaming）")
    # 本文生成・TTSはストリーミング経路に委譲（call_bedrock_and_speak が add_history する）
    call_bedrock_and_speak(user_text, speaker)

# ---- Resemblyzer監視スレッド ----
def resemblyzer_monitor(do_cutin_callback):
    global wait_for_user_text, wait_for_user_text_time, just_cutin, _pending_immediate_text
    accumulated       = np.array([], dtype=np.float32)
    cutin_cooldown    = [False]
    cutin_consec      = [0]

    while True:
        time.sleep(0.05)

        if not ai_speaking:
            accumulated       = np.array([], dtype=np.float32)
            cutin_cooldown[0] = False
            cutin_consec[0]   = 0

            if wait_for_user_text:
                if time.time() - wait_for_user_text_time > WAIT_FOR_TEXT_TIMEOUT:
                    print("\n⏱️ wait_for_user_textタイムアウト → 通常モードに戻る")
                    wait_for_user_text      = False
                    _pending_immediate_text = None

                # 即答モードB: _pending_immediate_text があり、
                # 最後の transcript から IMMEDIATE_RESPONSE_SILENCE 秒経過 → 発話終了とみなして応答
                if (_pending_immediate_text is not None
                        and _last_speech_time > 0
                        and time.time() - _last_speech_time >= IMMEDIATE_RESPONSE_SILENCE):
                    text, spk = _pending_immediate_text
                    _pending_immediate_text = None
                    wait_for_user_text      = False
                    print(f"\n⚡ AI発話後即答（発話終了検知）: [{spk}]: {text}")
                    if _main_loop is not None:
                        _main_loop.call_soon_threadsafe(
                            lambda t=text, s=spk: _main_loop.run_in_executor(
                                None, call_bedrock_and_speak, t, s
                            )
                        )

            with resemble_buffer_lock:
                if not resemble_buffer:
                    continue
                samples         = np.concatenate(resemble_buffer)
                resemble_buffer.clear()

            elapsed_since_ai = time.time() - ai_speaking_ended_time
            if (elapsed_since_ai < AI_RESPONSE_WINDOW
                    and ai_speaking_ended_time > 0
                    and not wait_for_user_text
                    and not just_cutin):
                vol = float(np.abs(samples).mean())
                if vol > USER_VOICE_THRESHOLD:
                    print(f"\n⚡ AI発話終了{elapsed_since_ai:.1f}秒後のユーザー発話検出 → 即答待機")
                    wait_for_user_text      = True
                    wait_for_user_text_time = time.time()
            continue

        with resemble_buffer_lock:
            if not resemble_buffer:
                continue
            samples         = np.concatenate(resemble_buffer)
            resemble_buffer.clear()

        accumulated = np.concatenate([accumulated, samples])

        if len(accumulated) >= RESEMBLE_HALF_SEC:
            chunk       = accumulated[:RESEMBLE_HALF_SEC]
            accumulated = accumulated[RESEMBLE_HALF_SEC:]

            is_ai = resemblyzer_detector.update(chunk)
            if is_ai is not None:
                print(f"  [Resemblyzer] is_ai={is_ai} ", end="\r")

            if is_ai is False and not cutin_cooldown[0]:
                vol = float(np.abs(chunk).mean())
                if vol > USER_VOICE_THRESHOLD:
                    cutin_consec[0] += 1
                    if cutin_consec[0] >= CUTIN_CONSEC_COUNT:
                        print(f"\n🎙️ Resemblyzer: カットイン確定（{cutin_consec[0]}回連続）")
                        cutin_cooldown[0] = True
                        cutin_consec[0]   = 0
                        threading.Thread(target=do_cutin_callback, daemon=True).start()
            else:
                cutin_consec[0] = 0
            if is_ai is True:
                cutin_consec[0] = 0

# ---- 直接呼びかけ判定 ----
def is_direct_call(text):
    return any(kw in text for kw in DIRECT_CALL_KEYWORDS)

# ---- メイン ----
async def main():
    if os.path.exists(HISTORY_FILE):
        ans = input("前回の履歴をリセットしますか？ [y/N]: ").strip().lower()
        if ans == "y":
            conversation_history.clear()
            save_history(conversation_history)
            print("🗑️ 履歴をリセットしました")

    mic_tuning = init_respeaker()
    print("✅ ReSpeaker初期化完了")

    # v7: echo_canceller.calibrate() → aec_canceller.calibrate()
    aec_canceller.calibrate()

    # 前回のキャリブレーション結果を引き継ぐか確認
    reuse_calib = False
    if os.path.exists(CALIBRATION_FILE):
        ans = input("前回のキャリブレーション結果を引き継ぎますか？ [Y/n]: ").strip().lower()
        reuse_calib = ans != "n"

    if reuse_calib and resemblyzer_detector.load_from_file(CALIBRATION_FILE):
        print("⏭️ Resemblyzer キャリブレーションをスキップしました")
    else:
        resemblyzer_detector.calibrate(_tts_client)
        resemblyzer_detector.save_to_file(CALIBRATION_FILE)

    print("\n" + "=" * 50)
    print("キャリブレーション完了。サービスを開始しますか？")
    while True:
        ans = input("開始する場合は y を入力してください [y/N]: ").strip().lower()
        if ans == "y":
            break
        elif ans == "n" or ans == "":
            print("終了します。")
            return

    # ---- 参加者名の入力 ----
    print("\n📝 参加者の名前を入力してください（Enterでデフォルト名）:")
    input_names = []
    for i, seat in enumerate(SEAT_LABELS):
        name = input(f"  {seat}の人の名前 [{DEFAULT_NAMES[i]}]: ").strip()
        if not name:
            name = DEFAULT_NAMES[i]
        input_names.append(name)
    print(f"  登録名: {', '.join(input_names)}")

    do_roll_call = input("点呼を実施しますか？ [Y/n]: ").strip().lower() != "n"

    if do_roll_call:
        first_name = input_names[0]
        greeting = (
            "おはようござんす。きょうはよう頼んどくばい。"
            "わしは新上五島ガイドのぬいちゅうもんばい。"
            "今日いっちにち、どうぞよろしゅう頼んどくけん。"
            f"ほいじゃあ、さっそく点呼ばとらせてもろうてよかね？。名前をよばれたら、はいここですここにいますと返事ばしてくれい。では最初に{first_name}"
        )
        print(f"\n🤖 ぬい（開始挨拶）: {greeting}")
        speak_sync(greeting, _tts_client)

        print("\n📋 点呼シーケンス開始")

        print(f"  👂 {first_name}の返答待ち（3秒）...")
        angles  = []
        t_start = time.time()
        while time.time() - t_start < 3.0:
            angles.append(mic_tuning.direction)
            time.sleep(0.1)

        most_common_angle = Counter(angles).most_common(1)[0][0] if angles else 0
        seat              = get_speaker_from_angle(most_common_angle)
        response_text     = SEAT_RESPONSES.get(seat, SEAT_RESPONSES["不明"])
        speaker_names[seat] = first_name
        print(f"  📍 検出角度: {most_common_angle}° → 座席: {seat} → {first_name}")
        speak_sync(response_text, _tts_client)
        add_history("assistant", f"[点呼] {first_name}: 返答あり → {seat}")
        add_history("assistant", response_text)
        time.sleep(0.5)

        for name in input_names[1:]:
            call_text = f"では{name}"
            print(f"\n📢 呼び出し: {call_text}")
            speak_sync(call_text, _tts_client)

            print(f"  👂 {name}の返答待ち（3秒）...")
            angles  = []
            t_start = time.time()
            while time.time() - t_start < 3.0:
                angles.append(mic_tuning.direction)
                time.sleep(0.1)

            most_common_angle = Counter(angles).most_common(1)[0][0] if angles else 0
            seat              = get_speaker_from_angle(most_common_angle)
            response_text     = SEAT_RESPONSES.get(seat, SEAT_RESPONSES["不明"])
            speaker_names[seat] = name
            print(f"  📍 検出角度: {most_common_angle}° → 座席: {seat} → {name}")
            speak_sync(response_text, _tts_client)
            add_history("assistant", f"[点呼] {name}: 返答あり → {seat}")
            add_history("assistant", response_text)
            time.sleep(0.5)

        closing = "ほいじゃあ、今日いっちにち五島観光ば楽しもうでな。"
        print(f"\n🎉 点呼終了: {closing}")
        speak_sync(closing, _tts_client)
        add_history("assistant", closing)
    else:
        for i, seat in enumerate(SEAT_LABELS):
            speaker_names[seat] = input_names[i]
        greeting = (
            "おはようござんす。きょうはよう頼んどくばい。"
            "わしは新上五島ガイドのぬいちゅうもんばい。"
            "今日いっちにち、どうぞよろしゅう頼んどくけん。"
        )
        print(f"\n🤖 ぬい（開始挨拶）: {greeting}")
        speak_sync(greeting, _tts_client)
        print("⏭️ 点呼スキップ")

    threading.Thread(target=playback_worker, daemon=True).start()
    threading.Thread(
        target=resemblyzer_monitor,
        args=(do_cutin,),
        daemon=True
    ).start()

    loop = asyncio.get_event_loop()
    global _main_loop
    _main_loop = loop

    access_key, secret_key, token = get_credentials()

    client = TranscribeStreamingClient(
        region=REGION,
        credential_resolver=StaticCredentialResolver(
            access_key_id=access_key,
            secret_access_key=secret_key,
            session_token=token,
        )
    )
    stream = await client.start_stream_transcription(
        language_code="ja-JP",
        media_sample_rate_hz=SAMPLE_RATE,
        media_encoding="pcm",
        vocabulary_name="goto-tourism-table",
    )

    audio_queue = asyncio.Queue()

    # セッション開始時刻（send_audio内で設定、MyHandlerから参照）
    _session_start_time = [0.0]

    def duplex_callback(indata, outdata, frames, time_info, status):
        """
        v12: 単一 DuplexStream コールバック。
        再生（_play_pcm から取得）・update_ref・AEC cancel を同一タイミングで実行。
        """
        # ---- 再生 ----
        play_chunk = _get_play_frame(frames)
        outdata.fill(0)
        outdata[:, 0] = play_chunk
        if outdata.shape[1] > 1:
            outdata[:, 1] = play_chunk
        aec_canceller.update_ref(play_chunk)

        # ---- 録音 + AEC ----
        # v12: 常時 cancel() を適用。
        # ai_speaking=False のとき update_ref は zeros → AEC はユーザー音声を抑制しない。
        # ai_speaking=False になった直後の残響テールも除去できる。
        mono = indata[:, 1].copy()   # ch1 = 生マイク
        with resemble_buffer_lock:
            resemble_buffer.append(mono.copy())
        cancelled = aec_canceller.cancel(mono)
        # VAD ゲート: AI発話中は動的高閾値（残留エコーブロック）、非発話中は固定低閾値（ユーザー音声を通す）
        active_threshold = VAD_THRESHOLD if ai_speaking else VAD_THRESHOLD_IDLE
        rms_out = float(np.sqrt(np.mean(cancelled ** 2)))
        if rms_out < active_threshold:
            pcm = np.zeros(len(cancelled), dtype=np.int16).tobytes()
        else:
            pcm = (cancelled * 32767).astype(np.int16).tobytes()
        loop.call_soon_threadsafe(audio_queue.put_nowait, pcm)

    async def send_audio():
        with sd.Stream(
            device=RESPEAKER_INDEX,
            samplerate=SAMPLE_RATE,
            dtype="float32",
            channels=(CHANNELS, 2),
            blocksize=CHUNK_SIZE,
            callback=duplex_callback,
        ):
            print("\n🎤 通常モード開始（Ctrl+C で終了）")
            print(f"💬 直接呼びかけ：{' / '.join(DIRECT_CALL_KEYWORDS)}")
            print("✂️ AI発話中に話しかけるとカットインできます")
            _session_start_time[0] = time.time()
            while True:
                chunk = await audio_queue.get()
                await stream.input_stream.send_audio_event(audio_chunk=chunk)

    class MyHandler(TranscriptResultStreamHandler):
        async def handle_transcript_event(self, event: TranscriptEvent):
            global just_cutin, wait_for_user_text, wait_for_user_text_time, _last_speech_time
            for result in event.transcript.results:
                user_text = result.alternatives[0].transcript.strip()
                user_text = fix_recognition(user_text)
                if not user_text:
                    return

                angle   = mic_tuning.direction
                speaker = get_speaker_from_angle(angle)

                # セッション開始直後2秒は残響・環境音による誤認識を無視
                if (time.time() - _session_start_time[0]) < 2.0:
                    print(f"\n🔕 セッション開始直後・無視: {user_text}")
                    return

                # AEC収束クールダウン: AI発話開始から3.5秒以内はカットイン抑制
                _cutin_cooldown = (
                    ai_speaking
                    and (time.time() - ai_speaking_start_time) < 3.5
                )

                if result.is_partial:
                    _last_speech_time = time.time()
                    if ai_speaking and len(user_text) >= 4:
                        if _cutin_cooldown:
                            print(f"\n🔕 AEC収束中・カットイン抑制(partial): {user_text}")
                            return
                        with last_ai_response_lock:
                            ai_text = last_ai_response
                        if is_ai_echo(user_text, ai_text):
                            print(f"\n🔕 AIエコー無視(partial): {user_text}")
                            return
                        print(f"\n✂️ partial補完カットイン: [{speaker}]: {user_text}")
                        do_cutin()
                    return

                # transcript 到着を記録（judge_and_speak の中断判定用）
                _last_speech_time = time.time()

                if ai_speaking:
                    if _cutin_cooldown:
                        print(f"\n🔕 AEC収束中・カットイン抑制: {user_text}")
                        return
                    # 確定カットインも4文字以上を要求（短い誤認識を排除）
                    if len(user_text) < 4:
                        print(f"\n🔕 AIエコー無視(短文): {user_text}")
                        return
                    with last_ai_response_lock:
                        ai_text = last_ai_response
                    if is_ai_echo(user_text, ai_text):
                        print(f"\n🔕 AIエコー無視: {user_text}")
                        return
                    print(f"\n✂️ カットイン確定テキスト: [{speaker}]: {user_text}")
                    do_cutin()
                    await loop.run_in_executor(
                        None, call_bedrock_and_speak, user_text, speaker
                    )
                    return

                if just_cutin:
                    just_cutin = False
                    print(f"\n⚡ カットイン後即答: [{speaker}]: {user_text}")
                    await loop.run_in_executor(
                        None, call_bedrock_and_speak, user_text, speaker
                    )
                    return

                if wait_for_user_text:
                    # 即答モード: 発話終了を検知してから応答（B方式）
                    # transcript を蓄積し、IMMEDIATE_RESPONSE_SILENCE 秒無音が続いたら
                    # resemblyzer_monitor が応答を発火する
                    global _pending_immediate_text
                    _pending_immediate_text = (user_text, speaker)
                    print(f"\n⏳ 即答待機中（発話継続監視）: [{speaker}]: {user_text}")
                    return

                print(f"\n👤 [{speaker} {angle}°]: {user_text}")

                if is_direct_call(user_text):
                    print("📣 直接呼びかけを検出")
                    await loop.run_in_executor(
                        None, call_bedrock_and_speak, user_text, speaker
                    )
                    return

                await loop.run_in_executor(
                    None, judge_and_speak, user_text, speaker
                )

    await asyncio.gather(
        send_audio(),
        MyHandler(stream.output_stream).handle_events(),
    )

def ensure_aws_sso_login(profile: str):
    """SSOトークンの有効性を確認し、期限切れなら aws sso login を実行する。"""
    try:
        subprocess.run(
            ["aws", "sts", "get-caller-identity", "--profile", profile],
            check=True, capture_output=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        print(f"🔑 AWS SSO ログインが必要です（profile={profile}）...")
        subprocess.run(["aws", "sso", "login", "--profile", profile], check=True)


if __name__ == "__main__":
    ensure_aws_sso_login(AWS_PROFILE)
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n終了しました")
