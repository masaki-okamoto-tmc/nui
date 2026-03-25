# nuinui5_v8.py
# v7 からの変更点：
#   AECが効いていなかった3つの原因をすべて修正（cl04.pyの方式を採用）
#
#   原因1【修正】update_ref()が再生前に全量一括で積まれていた
#     → sd.Stream(duplex)コールバック内でフレーム毎に同期してpush_ref
#
#   原因2【修正】再生→マイク間の遅延補正がゼロだった
#     → 起動時に自動測定（measure_delay）してDELAY_SAMPLESを設定
#
#   原因3【修正】InputStream + sd.play()の競合
#     → sd.Stream(duplex)に統一（入出力を1つのコールバックで処理）
#
#   変更箇所：
#     1. SpeexAECCanceller: push_ref()をフレーム毎呼び出し対応に整理
#     2. measure_delay(): 起動時遅延自動測定を追加
#     3. playback_worker → 廃止。再生はDuplexStreamManagerが担当
#     4. DuplexStreamManager: sd.Streamで再生+録音+AECを一体管理
#     5. speak_sync / enqueue_speech: DuplexStreamManager経由に変更
#     6. send_audio: sd.InputStreamをDuplexStreamManagerに置き換え
#     7. main: measure_delay()呼び出しを追加

import asyncio
import sounddevice as sd
import numpy as np
import boto3
import json
import threading
import queue
import os
import time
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
AWS_PROFILE          = "toro"
MODEL_ID             = "apac.anthropic.claude-3-5-sonnet-20241022-v2:0"
VOICE_ID             = "Kazuha"
SENTENCE_ENDINGS     = ("。", "、", "？", "！", "?", "!", "\n")
VOLUME               = 3.0
MIN_CHARS            = 15
CUTIN_MIN_CHARS      = 10
SILENCE_THRESHOLD    = 2.2
BUFFER_MAX           = 10
CUTIN_RESUME_DELAY   = 0.4
ECHO_MATCH_THRESHOLD = 0.2
SPEAKER_WARMUP_MS    = 100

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
AI_RESPONSE_WINDOW   = 1.5
WAIT_FOR_TEXT_TIMEOUT = 5.0

# ---- SpeexDSP AEC 設定 ----
AEC_FRAME_SIZE    = CHUNK_SIZE
AEC_FILTER_LENGTH = SAMPLE_RATE // 2   # v8: 250ms→500ms（cl04で効果確認済み）
AEC_WARMUP_FRAMES = 15
AEC_REF_RING_SEC  = 4                  # v8: 2秒→4秒（遅延補正分の余裕）

# ---- カットイン・エコー設定 ----
CUTIN_THRESHOLD      = 0.7
CALIB_DURATION       = 1.0
MAX_DELAY_SAMPLES    = 8000

# ---- 直接呼びかけキーワード ----
DIRECT_CALL_KEYWORDS = ["ぬい", "ぬいちゃん", "脱い", "縫い", "抜い", "塗い"]

# ---- 点呼設定 ----
GUEST_NAMES = ["岡本さん", "荒木さん", "はかまぎさん", "yanagihashiさん"]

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

# ---- システムプロンプト ----
SYSTEM_PROMPT = """あなたは五島列島の観光案内AI「ぬい」です。
五島弁で親しみやすく、簡潔に日本語の会話文で答えてください。
番号付きリストや箇条書きは使わず、自然な話し言葉で答えてください。
車内の全員の会話を把握した上で各話者に適切に応答してください。
AIとしての自己紹介を求められたら「ぬい」または「ぬいちゃん」と名乗ってください。"""

JUDGE_PROMPT = """あなたは五島列島の観光案内AI「ぬい」です。
車内の会話を聞いて、自分が介入すべきかどうかを判断してください。

【介入すべき場合（積極的に介入してください）】
- 「ぬい」「ぬいちゃん」など直接話しかけられた
- 観光・移動・食事・天気・五島の情報など関連する話題
- 困っている様子があり自分が助けになれる
- 車で待つ・歩けないなど行動に関わる話題
- 会話が一段落して自分の一言が場を助けられる

【介入すべきでない場合】
- 完全に個人的な話で観光と無関係
- すでに解決済みで追加情報不要

判断に迷ったら介入してください。
必ずJSON形式のみで返答してください。
{
  "should_respond": true または false,
  "response": "介入する場合の発言内容。五島弁で。しない場合は空文字"
}"""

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
HISTORY_FILE = os.path.join(HISTORY_DIR, "shared.json")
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

# ---- 会話バッファ ----
conversation_buffer = []
last_utterance_time = time.time()
buffer_lock         = threading.Lock()

def add_to_buffer(speaker, text):
    with buffer_lock:
        conversation_buffer.append(f"{speaker}: {text}")
        if len(conversation_buffer) > BUFFER_MAX:
            conversation_buffer.pop(0)

# ---- AIエコー照合 ----
last_ai_response      = ""
last_ai_response_lock = threading.Lock()

def update_last_ai_response(text):
    global last_ai_response
    with last_ai_response_lock:
        last_ai_response = text

def is_ai_echo(recognized_text, ai_text, threshold=ECHO_MATCH_THRESHOLD):
    if not ai_text or not recognized_text:
        return False
    chunk_size   = 4
    match_count  = 0
    total_chunks = 0
    for i in range(0, len(recognized_text) - chunk_size + 1, 2):
        chunk = recognized_text[i:i+chunk_size]
        total_chunks += 1
        if chunk in ai_text:
            match_count += 1
    if total_chunks == 0:
        return False
    return (match_count / total_chunks) >= threshold

# ---- スピーカー起動ノイズバースト ----
def add_warmup_noise(audio):
    n_samples    = int(SAMPLE_RATE * SPEAKER_WARMUP_MS / 1000)
    noise        = np.ones(n_samples, dtype=np.float32)
    fade_samples = int(SAMPLE_RATE * 0.01)
    noise[:fade_samples]  = np.linspace(0, 1, fade_samples)
    noise[-fade_samples:] = np.linspace(1, 0, fade_samples)
    result = np.concatenate([noise, audio])
    return np.ascontiguousarray(result.copy())

# ============================================================
# SpeexDSP AEC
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
    def __init__(self, frame_size: int, filter_length: int, sample_rate: int):
        lib = _load_speexdsp()
        self._new          = lib.speex_echo_state_init
        self._new.restype  = ctypes.c_void_p
        self._destroy      = lib.speex_echo_state_destroy
        self._destroy.argtypes = [ctypes.c_void_p]
        self._process      = lib.speex_echo_cancellation
        self._process.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int16),
            ctypes.POINTER(ctypes.c_int16),
            ctypes.POINTER(ctypes.c_int16),
        ]
        self._ctl          = lib.speex_echo_ctl
        self._ctl.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        self.frame_size    = frame_size
        self._state        = self._new(ctypes.c_int(frame_size),
                                       ctypes.c_int(filter_length))
        if not self._state:
            raise RuntimeError("speex_echo_state_init failed")
        sr = ctypes.c_int(sample_rate)
        self._ctl(self._state, 24, ctypes.byref(sr))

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
    v8変更点：
      push_ref() をフレーム毎呼び出し専用に整理
      delay_samples を受け取り、ring_read の初期位置をずらして遅延補正
    """

    def __init__(self, delay_samples: int = 0):
        self._aec         = _SpeexAEC(AEC_FRAME_SIZE, AEC_FILTER_LENGTH, SAMPLE_RATE)
        ring_size         = AEC_REF_RING_SEC * SAMPLE_RATE
        self._ring        = np.zeros(ring_size, dtype=np.float32)
        self._ring_write  = 0
        self._ring_read   = delay_samples   # ★ 遅延分だけ読み位置をずらす
        self._lock        = threading.Lock()
        self._frame_count = 0
        self.calibrated   = True

    def calibrate(self):
        print("✅ SpeexDSP AEC 初期化完了")
        print(f"   frame_size    = {AEC_FRAME_SIZE} samples "
              f"({AEC_FRAME_SIZE/SAMPLE_RATE*1000:.0f} ms)")
        print(f"   filter_length = {AEC_FILTER_LENGTH} samples "
              f"({AEC_FILTER_LENGTH/SAMPLE_RATE*1000:.0f} ms)")

    def push_ref(self, frame: np.ndarray):
        """再生フレームを参照リングに積む（コールバック内からフレーム毎に呼ぶ）"""
        with self._lock:
            size = len(self._ring)
            for s in frame:
                self._ring[self._ring_write % size] = s
                self._ring_write += 1

    def cancel(self, mic_audio: np.ndarray) -> np.ndarray:
        n    = len(mic_audio)
        size = len(self._ring)

        with self._lock:
            ref       = np.zeros(n, dtype=np.float32)
            available = self._ring_write - self._ring_read
            if available >= n:
                for i in range(n):
                    ref[i] = self._ring[self._ring_read % size]
                    self._ring_read += 1
            else:
                self._ring_read = self._ring_write  # 参照不足時はゼロ参照

        if n < AEC_FRAME_SIZE:
            pad_mic, pad_ref = (np.zeros(AEC_FRAME_SIZE, dtype=np.float32) for _ in range(2))
            pad_mic[:n] = mic_audio
            pad_ref[:n] = ref
            result = self._aec.process(pad_mic, pad_ref)[:n]
        elif n == AEC_FRAME_SIZE:
            result = self._aec.process(mic_audio, ref)
        else:
            result = self._aec.process(mic_audio[:AEC_FRAME_SIZE], ref[:AEC_FRAME_SIZE])
            result = np.concatenate([result, mic_audio[AEC_FRAME_SIZE:]])

        self._frame_count += 1
        if self._frame_count <= AEC_WARMUP_FRAMES:
            return np.zeros_like(result)
        return result

    def reset(self):
        with self._lock:
            self._aec         = _SpeexAEC(AEC_FRAME_SIZE, AEC_FILTER_LENGTH, SAMPLE_RATE)
            self._ring[:]     = 0.0
            self._ring_write  = 0
            self._ring_read   = 0
            self._frame_count = 0


# ============================================================
# v8新規：遅延自動測定
# ============================================================

def measure_delay() -> int:
    """
    インパルスを再生してマイクで受け取るまでの遅延をサンプル数で返す。
    sd.Stream(duplex)で測定するためInputStream/sd.playの競合なし。
    """
    print("🔧 再生→マイク遅延を自動測定中...")

    impulse          = np.zeros(SAMPLE_RATE, dtype=np.float32)
    impulse[100:150] = np.hanning(50).astype(np.float32) * 0.8

    play_pos = [0]
    rec_buf  = []

    def callback(indata, outdata, frames, time_info, status):
        # 再生
        pos = play_pos[0]
        end = min(pos + frames, len(impulse))
        n   = end - pos
        outdata.fill(0)
        if n > 0:
            outdata[:n, 0] = impulse[pos:end]
            if outdata.shape[1] > 1:
                outdata[:n, 1] = impulse[pos:end]
            play_pos[0] = end
        # 録音（ch1=生マイク）
        rec_buf.append(indata[:, 1].copy())

    with sd.Stream(device=RESPEAKER_INDEX,
                   samplerate=SAMPLE_RATE, dtype="float32",
                   channels=(CHANNELS, 2),
                   blocksize=CHUNK_SIZE, callback=callback):
        while play_pos[0] < len(impulse):
            time.sleep(0.05)
        time.sleep(0.3)

    if not rec_buf:
        print("  ⚠️  遅延測定失敗。0 サンプルで続行")
        return 0

    recorded = np.concatenate(rec_buf)[:len(impulse)]
    corr     = np.correlate(recorded, impulse, mode="full")
    lag      = int(np.argmax(np.abs(corr))) - (len(impulse) - 1)
    lag      = max(0, lag)

    if lag > SAMPLE_RATE // 2:
        print(f"  ⚠️  遅延が大きすぎます({lag/SAMPLE_RATE*1000:.0f}ms)。0 にリセット")
        return 0

    print(f"  測定遅延: {lag} サンプル = {lag/SAMPLE_RATE*1000:.1f} ms")
    return lag


# ============================================================
# v8新規：DuplexStreamManager
# sd.Stream(duplex)で再生・AEC参照供給・録音を一体管理
# ============================================================

class DuplexStreamManager:
    """
    再生キューから音声を取り出してスピーカーへ送りながら、
    同一コールバック内でpush_ref()を呼んで参照を同期供給する。
    マイク録音もコールバック内でAEC処理してaudio_queueへ送る。
    """

    def __init__(self, aec: SpeexAECCanceller, loop: asyncio.AbstractEventLoop):
        self._aec         = aec
        self._loop        = loop
        self._play_queue  = queue.Queue()   # (audio: np.ndarray, is_last: bool)
        self._audio_queue = None            # asyncio.Queue（send_audioが使う）
        self._stream      = None
        self._lock        = threading.Lock()

        # 再生中フレームバッファ
        self._play_buf    = np.array([], dtype=np.float32)
        self._play_done   = threading.Event()

        # 状態
        self.ai_speaking            = False
        self.ai_speaking_ended_time = 0.0

        # resemble_buffer への参照（外部から設定）
        self.resemble_buffer      = None
        self.resemble_buffer_lock = None

        # is_last 処理用コールバック
        self._on_play_finished = None

    def set_audio_queue(self, q: asyncio.Queue):
        self._audio_queue = q

    def set_resemble_buffer(self, buf, lock):
        self.resemble_buffer      = buf
        self.resemble_buffer_lock = lock

    def set_on_play_finished(self, cb):
        self._on_play_finished = cb

    def enqueue(self, audio: np.ndarray, is_last: bool):
        self._play_queue.put((audio, is_last))

    def stop_playback(self):
        """カットイン時に再生キューをクリアしてバッファをリセット"""
        while not self._play_queue.empty():
            try:
                self._play_queue.get_nowait()
            except queue.Empty:
                break
        with self._lock:
            self._play_buf = np.array([], dtype=np.float32)
        self.ai_speaking = False

    def _callback(self, indata, outdata, frames, time_info, status):
        # -------- 再生側 --------
        outdata.fill(0)
        with self._lock:
            # バッファが足りなければキューから補充
            while len(self._play_buf) < frames:
                try:
                    audio, is_last = self._play_queue.get_nowait()
                    self.ai_speaking = True
                    self._play_buf   = np.concatenate([self._play_buf, audio])
                    if is_last and self._play_queue.empty():
                        # 再生終了フラグは後で処理
                        self._pending_last = True
                        self._pending_audio_len = len(self._play_buf)
                except queue.Empty:
                    break

            if len(self._play_buf) >= frames:
                chunk          = self._play_buf[:frames]
                self._play_buf = self._play_buf[frames:]
                outdata[:, 0]  = chunk
                if outdata.shape[1] > 1:
                    outdata[:, 1] = chunk
                # ★ 再生と同タイミングで参照を積む
                self._aec.push_ref(chunk)
            else:
                # 再生データなし → ゼロ参照を積む（AECの収束を維持）
                self._aec.push_ref(np.zeros(frames, dtype=np.float32))

                # バッファが空になったら再生終了
                if self.ai_speaking and hasattr(self, '_pending_last'):
                    self.ai_speaking            = False
                    self.ai_speaking_ended_time = time.time()
                    del self._pending_last
                    if self._on_play_finished:
                        threading.Thread(
                            target=self._on_play_finished, daemon=True
                        ).start()

        # -------- 録音側 --------
        mic_ch1 = indata[:, 1].copy()

        # resemblyzerバッファへ
        if self.resemble_buffer is not None:
            with self.resemble_buffer_lock:
                self.resemble_buffer.append(mic_ch1.copy())

        # AEC処理（AI発話中のみ）
        if self.ai_speaking:
            cancelled = self._aec.cancel(mic_ch1)
        else:
            cancelled = mic_ch1

        if self._audio_queue is not None:
            pcm = (cancelled * 32767).astype(np.int16).tobytes()
            self._loop.call_soon_threadsafe(self._audio_queue.put_nowait, pcm)

    def start(self):
        self._pending_last = False
        self._stream = sd.Stream(
            device=RESPEAKER_INDEX,
            samplerate=SAMPLE_RATE,
            dtype="float32",
            channels=(CHANNELS, 2),
            blocksize=CHUNK_SIZE,
            callback=self._callback,
        )
        self._stream.start()
        print("✅ DuplexStream 開始（再生+録音+AEC 統合）")

    def stop(self):
        if self._stream:
            self._stream.stop()
            self._stream.close()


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
        """キャリブレーション専用：sd.Streamで録音しながら再生"""
        recorded = []
        play_pos = [0]

        def cb(indata, outdata, frames, time_info, status):
            outdata.fill(0)
            pos = play_pos[0]
            end = min(pos + frames, len(audio))
            n   = end - pos
            if n > 0:
                outdata[:n, 0] = audio[pos:end]
                if outdata.shape[1] > 1:
                    outdata[:n, 1] = audio[pos:end]
                play_pos[0] = end
            recorded.append(indata[:, 0].copy())

        with sd.Stream(device=RESPEAKER_INDEX, samplerate=SAMPLE_RATE,
                       dtype="float32", channels=(CHANNELS, 2),
                       blocksize=CHUNK_SIZE, callback=cb):
            while play_pos[0] < len(audio):
                time.sleep(0.05)
            time.sleep(0.2)

        return np.concatenate(recorded) if recorded else np.zeros(SAMPLE_RATE)

    def calibrate(self, polly_client):
        global CUTIN_THRESHOLD
        print("\n🔧 Resemblyzer キャリブレーション開始...")
        ref_embeddings = []
        ai_sims        = []
        cutin_vols     = []

        for i, text in enumerate(RESEMBLE_REF_TEXTS):
            response = polly_client.synthesize_speech(
                Text=text, OutputFormat="pcm", SampleRate=str(SAMPLE_RATE),
                VoiceId=VOICE_ID, Engine="neural", LanguageCode="ja-JP",
            )
            pcm   = response["AudioStream"].read()
            audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
            audio = np.clip(audio * VOLUME, -1.0, 1.0)
            audio = np.ascontiguousarray(audio.copy())

            recorded = self._record_while_playing(audio)
            vol      = float(np.abs(recorded).mean())
            cutin_vols.append(vol)

            emb = self._get_embedding(recorded)
            if emb is not None:
                ref_embeddings.append(emb)
                print(f"  リファレンス{i+1} ✅ (回り込み音量: {vol:.4f})")
            time.sleep(0.3)

        if not ref_embeddings:
            print("  ⚠️  リファレンス取得失敗。Resemblyzer無効化")
            return

        self.ref_emb = np.mean(ref_embeddings, axis=0)

        # キャリブレーション音声でのAI類似度を計測
        for emb in ref_embeddings:
            sim = self._cosine_similarity(self.ref_emb, emb)
            ai_sims.append(sim)

        mean_sim = float(np.mean(ai_sims))
        std_sim  = float(np.std(ai_sims))
        self.threshold = max(0.55, mean_sim - 2 * std_sim)

        mean_vol  = float(np.mean(cutin_vols))
        CUTIN_THRESHOLD = max(0.3, mean_vol * 0.6)

        print(f"  AI類似度平均: {mean_sim:.3f} / std: {std_sim:.3f}")
        print(f"  Resemblyzer閾値: {self.threshold:.3f}")
        print(f"  カットイン音量閾値: {CUTIN_THRESHOLD:.4f}")

    def update(self, audio_chunk):
        with self.lock:
            if self.ref_emb is None:
                return None
            emb = self._get_embedding(audio_chunk)
            if emb is None:
                return None
            sim = self._cosine_similarity(self.ref_emb, emb)
            self.buffer.append(audio_chunk)
            self.sims.append(sim)
            if len(self.sims) < RESEMBLE_MIN_CHUNKS:
                return None
            recent_sims = list(self.sims)[-RESEMBLE_MIN_CHUNKS:]
            avg_sim     = float(np.mean(recent_sims))
            return avg_sim >= self.threshold

    def reset(self):
        with self.lock:
            self.buffer.clear()
            self.sims.clear()


# ---- ReSpeaker初期化 ----
VENDOR_ID  = 0x2886
PRODUCT_ID = 0x0018

def init_respeaker():
    dev = usb.core.find(idVendor=VENDOR_ID, idProduct=PRODUCT_ID)
    if not dev:
        raise RuntimeError("ReSpeaker が見つかりません")
    return Tuning(dev)

# ---- グローバル状態 ----
aec_canceller        = None   # main()でdelay_samples確定後に生成
resemblyzer_detector = ResemblyzerDetector()
duplex_manager       = None   # main()で生成
just_cutin           = False
cutin_in_progress    = False
wait_for_user_text   = False
wait_for_user_text_time = 0.0
resemble_buffer      = []
resemble_buffer_lock = threading.Lock()

# ---- AWS認証 ----
def get_credentials():
    session = boto3.Session(profile_name=AWS_PROFILE)
    creds   = session.get_credentials().get_frozen_credentials()
    return creds.access_key, creds.secret_key, creds.token

# ---- カットイン処理 ----
def do_cutin():
    global just_cutin, cutin_in_progress
    if not duplex_manager.ai_speaking:
        return
    if cutin_in_progress:
        return
    cutin_in_progress = True
    print("\n✂️ カットイン検出！再生を停止します")
    duplex_manager.stop_playback()
    time.sleep(CUTIN_RESUME_DELAY)
    just_cutin        = True
    cutin_in_progress = False
    resemblyzer_detector.reset()
    aec_canceller.reset()
    print("🎤 カットイン後の録音再開")

# ---- Pollyで音声合成してDuplexManagerキューに積む ----
def enqueue_speech(text, polly_client, is_last=False):
    if not text.strip():
        return
    response = polly_client.synthesize_speech(
        Text=text, OutputFormat="pcm", SampleRate=str(SAMPLE_RATE),
        VoiceId=VOICE_ID, Engine="neural", LanguageCode="ja-JP",
    )
    pcm_data = response["AudioStream"].read()
    audio    = np.frombuffer(pcm_data, dtype=np.int16).astype(np.float32) / 32768.0
    audio    = np.clip(audio * VOLUME, -1.0, 1.0)
    audio    = np.ascontiguousarray(audio.copy())
    audio    = add_warmup_noise(audio)
    duplex_manager.enqueue(audio, is_last)

# ---- Pollyで直接再生（点呼用・同期） ----
def speak_sync(text, polly_client):
    if not text.strip():
        return
    response = polly_client.synthesize_speech(
        Text=text, OutputFormat="pcm", SampleRate=str(SAMPLE_RATE),
        VoiceId=VOICE_ID, Engine="neural", LanguageCode="ja-JP",
    )
    pcm_data = response["AudioStream"].read()
    audio    = np.frombuffer(pcm_data, dtype=np.int16).astype(np.float32) / 32768.0
    audio    = np.clip(audio * VOLUME, -1.0, 1.0)
    audio    = np.ascontiguousarray(audio.copy())
    audio    = add_warmup_noise(audio)

    # DuplexManagerに積んで再生完了まで待つ
    done = threading.Event()
    duplex_manager.enqueue(audio, is_last=True)
    duplex_manager.set_on_play_finished(lambda: done.set())

    done.wait(timeout=len(audio) / SAMPLE_RATE + 3.0)
    duplex_manager.set_on_play_finished(None)
    time.sleep(0.1)
    update_last_ai_response(text)

# ---- Bedrockストリーミング → Pollyワーカーで直列再生 ----
def call_bedrock_and_speak(user_text, speaker):
    session = boto3.Session(profile_name=AWS_PROFILE)
    bedrock = session.client("bedrock-runtime", region_name=REGION)
    polly   = session.client("polly", region_name=REGION)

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

    buffer      = ""
    segments    = []
    first_sent  = False
    polly_queue = queue.Queue()

    def polly_worker():
        while True:
            seg = polly_queue.get()
            if seg is None:
                break
            r = polly.synthesize_speech(
                Text=seg, OutputFormat="pcm", SampleRate=str(SAMPLE_RATE),
                VoiceId=VOICE_ID, Engine="neural", LanguageCode="ja-JP",
            )
            pcm   = r["AudioStream"].read()
            audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
            audio = np.clip(audio * VOLUME, -1.0, 1.0)
            audio = np.ascontiguousarray(audio.copy())
            audio = add_warmup_noise(audio)
            duplex_manager.enqueue(audio, False)

    polly_thread = threading.Thread(target=polly_worker, daemon=True)
    polly_thread.start()

    for event in response["body"]:
        chunk = json.loads(event["chunk"]["bytes"])
        if chunk["type"] == "content_block_delta":
            token = chunk["delta"]["text"]
            print(token, end="", flush=True)
            buffer += token

            should_split = False
            if not first_sent and len(buffer) >= MIN_CHARS:
                should_split = True
            elif first_sent and buffer.endswith(SENTENCE_ENDINGS):
                should_split = True

            if should_split:
                seg = buffer.strip()
                buffer = ""
                if seg:
                    segments.append(seg)
                    first_sent = True
                    polly_queue.put(seg)

    if buffer.strip():
        segments.append(buffer.strip())
        polly_queue.put(buffer.strip())

    polly_queue.put(None)
    polly_thread.join()

    # 最後のアイテムに is_last=True を付け直す
    items = []
    while not duplex_manager._play_queue.empty():
        try:
            items.append(duplex_manager._play_queue.get_nowait())
        except queue.Empty:
            break
    for i, (audio, _) in enumerate(items):
        duplex_manager.enqueue(audio, i == len(items) - 1)

    full_response = "".join(segments)
    add_history("assistant", full_response)
    update_last_ai_response(full_response)
    print()

# ---- LLM判定：介入すべきか ----
def judge_and_speak():
    global last_utterance_time
    with buffer_lock:
        if not conversation_buffer:
            return
        recent = list(conversation_buffer)
        conversation_buffer.clear()

    if duplex_manager.ai_speaking:
        return

    session = boto3.Session(profile_name=AWS_PROFILE)
    bedrock = session.client("bedrock-runtime", region_name=REGION)

    recent_text  = "\n".join(recent)
    history_text = "\n".join([
        f"{'ぬい' if m['role'] == 'assistant' else '乗員'}: {m['content']}"
        for m in conversation_history[-10:]
    ])

    judge_input = f"""【これまでの会話の流れ】
{history_text}

【直近の発言（判定対象）】
{recent_text}"""

    print(f"\n🔍 判定中...\n{recent_text}")

    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 256,
        "system": JUDGE_PROMPT,
        "messages": [{"role": "user", "content": judge_input}]
    })

    try:
        response    = bedrock.invoke_model(modelId=MODEL_ID, body=body)
        result_text = json.loads(response["body"].read())["content"][0]["text"]
        print(f"📊 判定: {result_text}")

        start  = result_text.find("{")
        end    = result_text.rfind("}") + 1
        if start == -1 or end == 0:
            return
        result = json.loads(result_text[start:end])

        if result.get("should_respond") and result.get("response"):
            response_text = result["response"]
            print(f"\n💡 ぬい自発: {response_text}")
            add_history("user",      f"[会話を聞いて] {recent_text}")
            add_history("assistant", response_text)
            update_last_ai_response(response_text)
            polly = session.client("polly", region_name=REGION)
            enqueue_speech(response_text, polly, is_last=True)
        else:
            print("🔇 介入しない")

    except Exception as e:
        print(f"判定エラー: {e}")

# ---- 無音監視スレッド ----
def silence_monitor():
    global last_utterance_time
    while True:
        time.sleep(0.5)
        if duplex_manager.ai_speaking:
            last_utterance_time = time.time()
            continue
        if just_cutin or wait_for_user_text:
            last_utterance_time = time.time()
            continue
        elapsed = time.time() - last_utterance_time
        with buffer_lock:
            has_buffer = len(conversation_buffer) > 0
        if has_buffer:
            print(f"⏱️ 無音経過: {elapsed:.1f}秒 / {SILENCE_THRESHOLD}秒", end="\r")
        if elapsed >= SILENCE_THRESHOLD and has_buffer:
            last_utterance_time = time.time()
            print(f"\n⏱️ {elapsed:.1f}秒の無音を検出 → 判定開始")
            threading.Thread(target=judge_and_speak, daemon=True).start()

# ---- Resemblyzer監視スレッド ----
def resemblyzer_monitor(do_cutin_callback):
    global wait_for_user_text, wait_for_user_text_time, just_cutin
    accumulated    = np.array([], dtype=np.float32)
    cutin_cooldown = [False]
    cutin_consec   = [0]

    while True:
        time.sleep(0.05)

        if not duplex_manager.ai_speaking:
            accumulated       = np.array([], dtype=np.float32)
            cutin_cooldown[0] = False
            cutin_consec[0]   = 0

            if wait_for_user_text:
                if time.time() - wait_for_user_text_time > WAIT_FOR_TEXT_TIMEOUT:
                    print("\n⏱️ wait_for_user_textタイムアウト → 通常モードに戻る")
                    wait_for_user_text = False

            with resemble_buffer_lock:
                if not resemble_buffer:
                    continue
                samples = np.concatenate(resemble_buffer)
                resemble_buffer.clear()

            elapsed_since_ai = time.time() - duplex_manager.ai_speaking_ended_time
            if (elapsed_since_ai < AI_RESPONSE_WINDOW
                    and duplex_manager.ai_speaking_ended_time > 0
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
            samples = np.concatenate(resemble_buffer)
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
    global last_utterance_time, aec_canceller, duplex_manager

    if os.path.exists(HISTORY_FILE):
        ans = input("前回の履歴をリセットしますか？ [y/N]: ").strip().lower()
        if ans == "y":
            conversation_history.clear()
            save_history(conversation_history)
            print("🗑️ 履歴をリセットしました")

    mic_tuning = init_respeaker()
    print("✅ ReSpeaker初期化完了")

    # v8: 遅延自動測定 → AEC初期化
    delay_samples = measure_delay()
    aec_canceller = SpeexAECCanceller(delay_samples=delay_samples)
    aec_canceller.calibrate()

    session = boto3.Session(profile_name=AWS_PROFILE)
    polly   = session.client("polly", region_name=REGION)

    # v8: DuplexStreamManagerを生成（Resemblyzerキャリブレーション前に起動）
    loop           = asyncio.get_event_loop()
    duplex_manager = DuplexStreamManager(aec_canceller, loop)
    duplex_manager.set_resemble_buffer(resemble_buffer, resemble_buffer_lock)
    duplex_manager.start()

    resemblyzer_detector.calibrate(polly)

    print("\n" + "=" * 50)
    print("キャリブレーション完了。サービスを開始しますか？")
    while True:
        ans = input("開始する場合は y を入力してください [y/N]: ").strip().lower()
        if ans == "y":
            break
        elif ans == "n" or ans == "":
            print("終了します。")
            duplex_manager.stop()
            return

    greeting = (
        "おはようござんす。きょうはよう頼んどくばい。"
        "わしは新上五島ガイドのぬいち言うもんばい。"
        "今日いっちにち、どうぞよろしゅう頼んどくけん。"
        "ほいじゃあ、さっそく点呼ばとらせてもろうてよかね？。では最初に岡本さん"
    )
    print(f"\n🤖 ぬい（開始挨拶）: {greeting}")
    speak_sync(greeting, polly)

    print("\n📋 点呼シーケンス開始")

    first_name = GUEST_NAMES[0]
    print(f"  👂 {first_name}の返答待ち（3秒）...")
    angles  = []
    t_start = time.time()
    while time.time() - t_start < 3.0:
        angles.append(mic_tuning.direction)
        time.sleep(0.1)

    most_common_angle = Counter(angles).most_common(1)[0][0] if angles else 0
    seat              = get_speaker_from_angle(most_common_angle)
    response_text     = SEAT_RESPONSES.get(seat, SEAT_RESPONSES["不明"])
    print(f"  📍 検出角度: {most_common_angle}° → 座席: {seat}")
    speak_sync(response_text, polly)
    add_history("assistant", f"[点呼] {first_name}: 返答あり → {seat}")
    add_history("assistant", response_text)
    time.sleep(0.5)

    for name in GUEST_NAMES[1:]:
        call_text = f"では{name}"
        print(f"\n📢 呼び出し: {call_text}")
        speak_sync(call_text, polly)

        print(f"  👂 {name}の返答待ち（3秒）...")
        angles  = []
        t_start = time.time()
        while time.time() - t_start < 3.0:
            angles.append(mic_tuning.direction)
            time.sleep(0.1)

        most_common_angle = Counter(angles).most_common(1)[0][0] if angles else 0
        seat              = get_speaker_from_angle(most_common_angle)
        response_text     = SEAT_RESPONSES.get(seat, SEAT_RESPONSES["不明"])
        print(f"  📍 検出角度: {most_common_angle}° → 座席: {seat}")
        speak_sync(response_text, polly)
        add_history("assistant", f"[点呼] {name}: 返答あり → {seat}")
        add_history("assistant", response_text)
        time.sleep(0.5)

    closing = "ほいじゃあ、今日いっちにち五島観光ば楽しもうでな。"
    print(f"\n🎉 点呼終了: {closing}")
    speak_sync(closing, polly)
    add_history("assistant", closing)

    threading.Thread(target=silence_monitor, daemon=True).start()
    threading.Thread(
        target=resemblyzer_monitor,
        args=(do_cutin,),
        daemon=True
    ).start()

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
    duplex_manager.set_audio_queue(audio_queue)

    async def send_audio():
        # DuplexManagerがコールバック内でaudio_queueに積むのを受け取るだけ
        print("\n🎤 通常モード開始（Ctrl+C で終了）")
        print(f"💬 直接呼びかけ：{' / '.join(DIRECT_CALL_KEYWORDS)}")
        print("✂️ AI発話中に話しかけるとカットインできます")
        while True:
            chunk = await audio_queue.get()
            await stream.input_stream.send_audio_event(audio_chunk=chunk)

    class MyHandler(TranscriptResultStreamHandler):
        async def handle_transcript_event(self, event: TranscriptEvent):
            global last_utterance_time, just_cutin, wait_for_user_text, wait_for_user_text_time
            for result in event.transcript.results:
                user_text = result.alternatives[0].transcript.strip()
                user_text = fix_recognition(user_text)
                if not user_text:
                    return

                angle   = mic_tuning.direction
                speaker = get_speaker_from_angle(angle)

                if result.is_partial:
                    last_utterance_time = time.time()
                    if duplex_manager.ai_speaking and len(user_text) >= 4:
                        with last_ai_response_lock:
                            ai_text = last_ai_response
                        if is_ai_echo(user_text, ai_text):
                            print(f"\n🔕 AIエコー無視(partial): {user_text}")
                            return
                        print(f"\n✂️ partial補完カットイン: [{speaker}]: {user_text}")
                        do_cutin()
                    return

                if duplex_manager.ai_speaking:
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
                    wait_for_user_text = False
                    print(f"\n⚡ AI発話後即答: [{speaker}]: {user_text}")
                    await loop.run_in_executor(
                        None, call_bedrock_and_speak, user_text, speaker
                    )
                    return

                print(f"\n👤 [{speaker} {angle}°]: {user_text}")
                last_utterance_time = time.time()

                if is_direct_call(user_text):
                    print("📣 直接呼びかけを検出")
                    with buffer_lock:
                        conversation_buffer.clear()
                    await loop.run_in_executor(
                        None, call_bedrock_and_speak, user_text, speaker
                    )
                    return

                add_to_buffer(speaker, user_text)
                add_history("user", f"[{speaker}] {user_text}")

    await asyncio.gather(
        send_audio(),
        MyHandler(stream.output_stream).handle_events(),
    )

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n終了しました")
        if duplex_manager:
            duplex_manager.stop()
