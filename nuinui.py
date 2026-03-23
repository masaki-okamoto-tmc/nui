# nuinui5_v3.py
import asyncio
import sounddevice as sd
import numpy as np
import boto3
import json
import threading
import queue
import os
import time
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
SILENCE_THRESHOLD    = 2.5
BUFFER_MAX           = 10
CUTIN_RESUME_DELAY   = 0.4
ECHO_MATCH_THRESHOLD = 0.2
SPEAKER_WARMUP_MS    = 100
ai_speaking_ended_time = 0.0  # AI発話終了時刻
AI_RESPONSE_WINDOW     = 1.0  # AI発話終了後の即答ウィンドウ（秒）
# グローバル変数に追加
first_partial_time = 0.0  # partialが最初に届いた時刻
is_first_partial   = True  # 新しい発話の最初のpartialか


# ---- Resemblyzer設定 ----
RESEMBLE_THRESHOLD   = 0.68
RESEMBLE_HALF_SEC    = SAMPLE_RATE // 2
RESEMBLE_WINDOW_SECS = 3
RESEMBLE_MIN_CHUNKS  = 3
RESEMBLE_REF_TEXTS   = [
    "五島列島へようこそ。美しい海と豊かな自然をお楽しみください。",
    "今日のおすすめは五島うどんです。もちもちした食感が特徴です。",
    "教会巡りはいかがですか。世界遺産にも登録されています。",
    "五島牛は柔らかくて美味しいですよ。ぜひ味わってみてください。",
    "新上五島町には美しい教会がたくさんあります。",
]

# ---- エコーキャンセル設定 ----
CUTIN_THRESHOLD   = 0.7
CALIB_DURATION    = 1.0
MAX_DELAY_SAMPLES = 8000

# ---- 直接呼びかけキーワード ----
DIRECT_CALL_KEYWORDS = ["ぬい", "ぬいちゃん", "脱い", "縫い", "抜い", "塗い"]
# ---- 誤認識修正辞書 ----
REPLACE_DICT = {
    # 五島
    "五頭":     "五島",
    "後頭":     "五島",
    "後藤":     "五島",
    "五藤":     "五島",
    "五東":     "五島",
    "五刀":     "五島",
    "ご豆":     "五島",
    "後島":     "五島",
    "五峠":     "五島",
    # 五島牛
    "五頭牛":   "五島牛",
    "後頭牛":   "五島牛",
    "後藤牛":   "五島牛",
    "五藤牛":   "五島牛",
    "五東牛":   "五島牛",
    "五刀牛":   "五島牛",
    "ご豆牛":   "五島牛",
    # 五島うどん
    "五頭うどん":   "五島うどん",
    "後頭うどん":   "五島うどん",
    "後藤うどん":   "五島うどん",
    "後島うどん":   "五島うどん",
    "五東うどん":   "五島うどん",
    # 五島列島
    "後藤列島":     "五島列島",
    "五頭列島":     "五島列島",
    "後島列島":     "五島列島",
    # 新上五島
    "新上後島":     "新上五島",
    "新神戸島":     "新上五島",
    "新上五頭":     "新上五島",
    "新上後藤":     "新上五島",
    # 頭ヶ島
    "頭が島":       "頭ヶ島",
    "頭ケ島":       "頭ヶ島",
    # 青砂ヶ浦
    "青砂が浦":     "青砂ヶ浦",
    "青砂ケ浦":     "青砂ヶ浦",
    # ぬい
    "脱い":     "ぬい",
    "縫い":     "ぬい",
    "抜い":     "ぬい",
    "塗い":     "ぬい",
}

def fix_recognition(text):
    """誤認識テキストを修正する"""
    for wrong, correct in REPLACE_DICT.items():
        text = text.replace(wrong, correct)
    return text
# ---- 点呼設定 ----
GUEST_NAMES = ["岡本さん", "荒木さん", "はかまぎさん", "yanagihashiさん"]

SEAT_RESPONSES = {
    "運転席":  "運転手さんばいね。安全運転で、よう頼んどくばい。",
    "助手席":  "助手席ん人ばいね。よろしゅう頼んどくけん。",
    "後部右":  "右後ろん席ん人ばいね。よろしゅう頼んどくけん。",
    "後部左":  "左後ろの席ん人ばいね。よろしゅう頼んどくけん。",
    "不明":    "よろしゅう頼んどくけん。",
}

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
- 困っている様子があり自分が助けになれる（怪我・体調不良・迷子など）
- 車で待つ・歩けないなど行動に関わる話題
- 会話が一段落して自分の一言が場を助けられる

【介入すべきでない場合】
- 完全に個人的な話で観光と無関係
- すでに解決済みで追加情報不要

判断に迷ったら介入してください。
必ずJSON形式のみで返答してください。前置きや説明は不要です。
{
  "should_respond": true または false,
  "response": "介入する場合の発言内容。五島弁で親しみやすく。しない場合は空文字"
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

# ---- Resemblyzer 音声識別 ----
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
        recorded = []
        done     = [False]
        def callback(indata, frames, time_info, status):
            if not done[0]:
                recorded.append(indata[:, 0].copy())
        with sd.InputStream(device=RESPEAKER_INDEX, channels=CHANNELS,
                            samplerate=SAMPLE_RATE, dtype="float32",
                            blocksize=CHUNK_SIZE, callback=callback):
            sd.play(audio, samplerate=SAMPLE_RATE, device=RESPEAKER_INDEX)
            sd.wait()
            time.sleep(0.2)
            done[0] = True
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

        print(f"\n✅ Resemblyzer キャリブレーション完了")
        print(f"   AI音声平均類似度:  {ai_sim_avg:.4f}")
        print(f"   自動しきい値:      {auto_threshold:.4f}")
        print(f"   CUTIN_THRESHOLD:   {CUTIN_THRESHOLD:.4f}")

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

# ---- ReSpeaker初期化 ----
VENDOR_ID  = 0x2886
PRODUCT_ID = 0x0018

def init_respeaker():
    dev = usb.core.find(idVendor=VENDOR_ID, idProduct=PRODUCT_ID)
    if not dev:
        raise RuntimeError("ReSpeaker が見つかりません")
    return Tuning(dev)

# ---- エコーキャンセラー ----
class EchoCanceller:
    def __init__(self):
        self.delay_samples = 0
        self.attenuation   = 0.0
        self.ref_buffer    = np.zeros(MAX_DELAY_SAMPLES, dtype=np.float32)
        self.calibrated    = False
        self.lock          = threading.Lock()

    def calibrate(self):
        print("\n🔧 エコーキャンセルキャリブレーション開始...")
        n_samples = int(SAMPLE_RATE * CALIB_DURATION)
        t         = np.linspace(0, CALIB_DURATION, n_samples)
        test_tone = (np.sin(2 * np.pi * 1000 * t) * 0.3).astype(np.float32)
        recorded  = np.zeros(n_samples + MAX_DELAY_SAMPLES, dtype=np.float32)
        rec_idx   = [0]

        def rec_callback(indata, frames, time_info, status):
            mono = indata[:, 0]
            end  = min(rec_idx[0] + frames, len(recorded))
            recorded[rec_idx[0]:end] = mono[:end - rec_idx[0]]
            rec_idx[0] = end

        with sd.InputStream(device=RESPEAKER_INDEX, channels=CHANNELS,
                            samplerate=SAMPLE_RATE, dtype="float32",
                            callback=rec_callback):
            sd.play(test_tone, samplerate=SAMPLE_RATE, device=RESPEAKER_INDEX)
            sd.wait()
            time.sleep(0.3)

        rec_segment = recorded[:n_samples + MAX_DELAY_SAMPLES]
        correlation = np.correlate(rec_segment, test_tone, mode="valid")
        delay       = int(np.argmax(np.abs(correlation)))
        delay       = min(delay, MAX_DELAY_SAMPLES)

        if delay < len(rec_segment) - len(test_tone):
            rec_aligned = rec_segment[delay:delay + n_samples]
            attenuation = (np.max(np.abs(rec_aligned)) / np.max(np.abs(test_tone))
                          if np.max(np.abs(test_tone)) > 0 else 0.0)
        else:
            attenuation = 0.0

        with self.lock:
            self.delay_samples = delay
            self.attenuation   = attenuation
            self.calibrated    = True

        print(f"✅ エコーキャンセル完了: 遅延={delay}サンプル({delay/SAMPLE_RATE*1000:.1f}ms) 減衰={attenuation:.3f}")

    def update_ref(self, play_audio):
        with self.lock:
            audio = play_audio.copy()
            n     = len(audio)
            self.ref_buffer = np.roll(self.ref_buffer, -n)
            self.ref_buffer[-min(n, len(self.ref_buffer)):] = audio[:min(n, len(self.ref_buffer))]

    def cancel(self, mic_audio):
        if not self.calibrated:
            return mic_audio
        with self.lock:
            delay = self.delay_samples
            att   = self.attenuation
        if att == 0.0:
            return mic_audio
        ref       = np.roll(self.ref_buffer, delay)[-len(mic_audio):]
        cancelled = mic_audio - ref * att
        return cancelled

    def detect_cutin(self, mic_audio):
        cancelled = self.cancel(mic_audio)
        volume    = float(np.abs(cancelled).mean())
        return volume > CUTIN_THRESHOLD, volume

# ---- グローバル状態 ----
echo_canceller       = EchoCanceller()
resemblyzer_detector = ResemblyzerDetector()
play_queue           = queue.Queue()
ai_speaking          = False
cutin_detected       = False
just_cutin           = False
resemble_buffer      = []
resemble_buffer_lock = threading.Lock()

# ---- AWS認証 ----
def get_credentials():
    session = boto3.Session(profile_name=AWS_PROFILE)
    creds   = session.get_credentials().get_frozen_credentials()
    return creds.access_key, creds.secret_key, creds.token

# ---- 再生スレッド ----
def playback_worker():
    global ai_speaking, ai_speaking_ended_time
    while True:
        item = play_queue.get()
        if item is None:
            continue
        audio, is_last = item
        ai_speaking = True
        resemblyzer_detector.reset()
        echo_canceller.update_ref(audio)
        sd.play(audio, samplerate=SAMPLE_RATE, device=RESPEAKER_INDEX)
        sd.wait()
        if is_last and play_queue.empty():
            ai_speaking = False
            ai_speaking_ended_time = time.time()  # ← 追加
            resemblyzer_detector.reset()

# ---- カットイン処理 ----
cutin_in_progress = False  # グローバルに追加

def do_cutin():
    global ai_speaking, cutin_detected, just_cutin, cutin_in_progress
    if not ai_speaking:
        return
    if cutin_in_progress:  # 多重起動防止
        return
    cutin_in_progress = True
    print("\n✂️ カットイン検出！再生を停止します")
    cutin_detected = False
    while not play_queue.empty():
        try:
            play_queue.get_nowait()
        except queue.Empty:
            break
    try:
        sd.stop()
    except Exception:
        pass
    time.sleep(CUTIN_RESUME_DELAY)
    ai_speaking       = False
    just_cutin        = True
    cutin_in_progress = False
    resemblyzer_detector.reset()
    print("🎤 カットイン後の録音再開")






# ---- Pollyで音声合成してキューに積む ----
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
    play_queue.put((audio, is_last))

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
    audio    = np.ascontiguousarray(audio.copy())
    echo_canceller.update_ref(audio)
    sd.play(audio, samplerate=SAMPLE_RATE, device=RESPEAKER_INDEX)
    sd.wait()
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
            play_queue.put((audio, False))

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

    items = []
    while not play_queue.empty():
        items.append(play_queue.get())
    for i, (audio, _) in enumerate(items):
        play_queue.put((audio, i == len(items) - 1))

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

    if ai_speaking:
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
        if ai_speaking:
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
    global just_cutin
    accumulated    = np.array([], dtype=np.float32)
    cutin_cooldown = [False]

    while True:
        time.sleep(0.05)

        if not ai_speaking:
            accumulated        = np.array([], dtype=np.float32)
            cutin_cooldown[0]  = False

            # AI発話終了後にユーザー音声を検出したら即答フラグをセット
            with resemble_buffer_lock:
                if not resemble_buffer:
                    continue
                samples         = np.concatenate(resemble_buffer)
                resemble_buffer.clear()

            # ユーザーが話しているか確認（音量ベース）
            vol              = float(np.abs(samples).mean())
            elapsed_since_ai = time.time() - ai_speaking_ended_time

            if vol > 0.01 and elapsed_since_ai < AI_RESPONSE_WINDOW and ai_speaking_ended_time > 0:
                print(f"\n⚡ AI発話終了{elapsed_since_ai:.1f}秒後のユーザー発話検出 → 即答待機")
                just_cutin = True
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
                print(f"\n🎙️ Resemblyzer: ユーザー音声検出 → カットイン")
                cutin_cooldown[0] = True
                threading.Thread(target=do_cutin_callback, daemon=True).start()



def ex_resemblyzer_monitor(do_cutin_callback):
    accumulated    = np.array([], dtype=np.float32)
    cutin_cooldown = [False]  # カットイン後のクールダウンフラグ

    while True:
        time.sleep(0.05)

        if not ai_speaking:
            accumulated = np.array([], dtype=np.float32)
            # ai_speakingがFalseになったらクールダウンも解除
            cutin_cooldown[0] = False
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
                print(f"\n🎙️ Resemblyzer: ユーザー音声検出 → カットイン")
                cutin_cooldown[0] = True  # クールダウン開始
                threading.Thread(target=do_cutin_callback, daemon=True).start()









# ---- 直接呼びかけ判定 ----
def is_direct_call(text):
    return any(kw in text for kw in DIRECT_CALL_KEYWORDS)

# ---- メイン ----
async def main():
    global last_utterance_time

    if os.path.exists(HISTORY_FILE):
        ans = input("前回の履歴をリセットしますか？ [y/N]: ").strip().lower()
        if ans == "y":
            conversation_history.clear()
            save_history(conversation_history)
            print("🗑️ 履歴をリセットしました")

    mic_tuning = init_respeaker()
    print("✅ ReSpeaker初期化完了")

    echo_canceller.calibrate()

    session = boto3.Session(profile_name=AWS_PROFILE)
    polly   = session.client("polly", region_name=REGION)
    resemblyzer_detector.calibrate(polly)

    # ---- ① サービス開始確認 ----
    print("\n" + "=" * 50)
    print("キャリブレーション完了。サービスを開始しますか？")
    while True:
        ans = input("開始する場合は y を入力してください [y/N]: ").strip().lower()
        if ans == "y":
            break
        elif ans == "n" or ans == "":
            print("終了します。")
            return

    # ---- ② 開始挨拶 ----
    greeting = (
        "おはようござんす。きょうはよう頼んどくばい。"
        "わしは新上五島ガイドのぬいちゅうもんばい。"
        "今日いちにち、どうぞよろしゅう頼んどくけん。"
        "ほいじゃあ、さっそく点呼ばとらせてもろうてよかね？。では最初に岡本さん"
    )
    print(f"\n🤖 ぬい（開始挨拶）: {greeting}")
    speak_sync(greeting, polly)

    # ---- ③ 点呼シーケンス ----
    print("\n📋 点呼シーケンス開始")

    # 岡本さんの返答待ち（挨拶に含まれているため呼び出しなし）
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

    # 残りのゲスト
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

    # 点呼終了
    closing = "ほいじゃあ、今日いっちにち五島観光ば楽しもうでな。"
    print(f"\n🎉 点呼終了: {closing}")
    speak_sync(closing, polly)
    add_history("assistant", closing)

    # ---- 通常モード開始 ----
    threading.Thread(target=playback_worker, daemon=True).start()
    threading.Thread(target=silence_monitor, daemon=True).start()
    threading.Thread(
        target=resemblyzer_monitor,
        args=(do_cutin,),
        daemon=True
    ).start()

    loop = asyncio.get_event_loop()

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
        vocabulary_name="goto-tourism-table",  # ← 追加
    )

    audio_queue = asyncio.Queue()

    def audio_callback(indata, frames, time_info, status):
        mono = indata[:, 0].copy()
        if ai_speaking:
            with resemble_buffer_lock:
                resemble_buffer.append(mono.copy())
            cancelled = echo_canceller.cancel(mono)
            pcm = (cancelled * 32767).astype(np.int16).tobytes()
        else:
            pcm = (mono * 32767).astype(np.int16).tobytes()
        loop.call_soon_threadsafe(audio_queue.put_nowait, pcm)

    async def send_audio():
        with sd.InputStream(
            device=RESPEAKER_INDEX,
            channels=CHANNELS,
            samplerate=SAMPLE_RATE,
            dtype="float32",
            blocksize=CHUNK_SIZE,
            callback=audio_callback,
        ):
            print("\n🎤 通常モード開始（Ctrl+C で終了）")
            print(f"💬 直接呼びかけ：{' / '.join(DIRECT_CALL_KEYWORDS)}")
            print("✂️ AI発話中に話しかけるとカットインできます")
            while True:
                chunk = await audio_queue.get()
                await stream.input_stream.send_audio_event(audio_chunk=chunk)

    class MyHandler(TranscriptResultStreamHandler):
        async def handle_transcript_event(self, event: TranscriptEvent):
            global last_utterance_time, just_cutin, first_partial_time, is_first_partial
            for result in event.transcript.results:
                user_text = result.alternatives[0].transcript.strip()
                user_text = fix_recognition(user_text)
                if not user_text:
                    return

                angle   = mic_tuning.direction
                speaker = get_speaker_from_angle(angle)

                if result.is_partial:
                    last_utterance_time = time.time()

                    # 新しい発話の最初のpartialが届いた時刻を記録
                    if is_first_partial:
                        first_partial_time = time.time()
                        is_first_partial   = False
                        # AI発話終了後1秒以内の最初のpartial → 即答フラグをセット
                        elapsed_since_ai = first_partial_time - ai_speaking_ended_time
                        print(f"\n🔍 最初のpartial elapsed={elapsed_since_ai:.2f}秒")
                        if elapsed_since_ai < AI_RESPONSE_WINDOW and ai_speaking_ended_time > 0:
                            print(f"\n⚡ AI発話終了{elapsed_since_ai:.1f}秒後の発話検出 → 即答待機")
                            just_cutin = True

                    if ai_speaking:
                        if len(user_text) >= CUTIN_MIN_CHARS:
                            with last_ai_response_lock:
                                ai_text = last_ai_response
                            if is_ai_echo(user_text, ai_text):
                                print(f"\n🔕 AIエコー無視(partial): {user_text}")
                                return
                            print(f"\n✂️ partial検出でカットイン: {user_text}")
                            do_cutin()
                            with buffer_lock:
                                conversation_buffer.clear()
                            last_utterance_time = time.time() - SILENCE_THRESHOLD - 1
                    return

                # 確定テキスト
                is_first_partial = True  # 次の発話のためにリセット

                if ai_speaking:
                    if len(user_text) < CUTIN_MIN_CHARS:
                        print(f"\n🔕 無視({len(user_text)}文字): {user_text}")
                        return
                    with last_ai_response_lock:
                        ai_text = last_ai_response
                    if is_ai_echo(user_text, ai_text):
                        print(f"\n🔕 AIエコー無視: {user_text}")
                        return
                    print(f"\n✂️ カットイン: [{speaker}]: {user_text}")
                    do_cutin()
                    await loop.run_in_executor(
                        None, call_bedrock_and_speak, user_text, speaker
                    )
                    return

                # カットイン直後または即答フラグあり → 即応答
                if just_cutin:
                    just_cutin = False
                    print(f"\n⚡ 即応答: [{speaker}]: {user_text}")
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
                else:
                    add_to_buffer(speaker, user_text)
                    add_history("user", f"[{speaker}] {user_text}")




    class ex2MyHandler(TranscriptResultStreamHandler):
        async def handle_transcript_event(self, event: TranscriptEvent):
            global last_utterance_time, just_cutin
            for result in event.transcript.results:
                user_text = result.alternatives[0].transcript.strip()
                user_text = fix_recognition(user_text)
                if not user_text:
                    return

                angle   = mic_tuning.direction
                speaker = get_speaker_from_angle(angle)

                if result.is_partial:
                    last_utterance_time = time.time()
                    if ai_speaking:
                        if len(user_text) >= CUTIN_MIN_CHARS:
                            with last_ai_response_lock:
                                ai_text = last_ai_response
                            if is_ai_echo(user_text, ai_text):
                                print(f"\n🔕 AIエコー無視(partial): {user_text}")
                                return
                            print(f"\n✂️ partial検出でカットイン: {user_text}")
                            do_cutin()
                            with buffer_lock:
                                conversation_buffer.clear()
                            last_utterance_time = time.time() - SILENCE_THRESHOLD - 1
                    return

                # 確定テキスト
                if ai_speaking:
                    if len(user_text) < CUTIN_MIN_CHARS:
                        print(f"\n🔕 無視({len(user_text)}文字): {user_text}")
                        return
                    with last_ai_response_lock:
                        ai_text = last_ai_response
                    if is_ai_echo(user_text, ai_text):
                        print(f"\n🔕 AIエコー無視: {user_text}")
                        return
                    print(f"\n✂️ カットイン: [{speaker}]: {user_text}")
                    do_cutin()
                    await loop.run_in_executor(
                        None, call_bedrock_and_speak, user_text, speaker
                    )
                    return

                # カットイン直後の確定テキスト → 即応答
                if just_cutin:
                    just_cutin = False
                    print(f"\n⚡ カットイン後即応答: [{speaker}]: {user_text}")
                    await loop.run_in_executor(
                        None, call_bedrock_and_speak, user_text, speaker
                    )
                    return

                # AI発話終了後1秒以内の発言 → 即応答
                elapsed_since_ai = time.time() - ai_speaking_ended_time
                print(f"\n🔍 DEBUG elapsed={elapsed_since_ai:.2f}秒 ended={ai_speaking_ended_time:.2f}")
                
                if elapsed_since_ai < AI_RESPONSE_WINDOW and ai_speaking_ended_time > 0:
                    print(f"\n⚡ AI発話終了{elapsed_since_ai:.1f}秒後の発言 → 即応答: [{speaker}]: {user_text}")
                    with buffer_lock:
                        conversation_buffer.clear()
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
                else:
                    add_to_buffer(speaker, user_text)
                    add_history("user", f"[{speaker}] {user_text}")    



    class ex_MyHandler(TranscriptResultStreamHandler):
        async def handle_transcript_event(self, event: TranscriptEvent):
            global last_utterance_time, just_cutin
            for result in event.transcript.results:
                user_text = result.alternatives[0].transcript.strip()
                user_text = fix_recognition(user_text)  # ← 追加
                if not user_text:
                    return

                angle   = mic_tuning.direction
                speaker = get_speaker_from_angle(angle)

                if result.is_partial:
                    last_utterance_time = time.time()
                    if ai_speaking:
                        if len(user_text) >= CUTIN_MIN_CHARS:
                            with last_ai_response_lock:
                                ai_text = last_ai_response
                            if is_ai_echo(user_text, ai_text):
                                print(f"\n🔕 AIエコー無視(partial): {user_text}")
                                return
                            print(f"\n✂️ partial検出でカットイン: {user_text}")
                            do_cutin()
                            with buffer_lock:
                                conversation_buffer.clear()
                            last_utterance_time = time.time() - SILENCE_THRESHOLD - 1
                    return

                # 確定テキスト
                if ai_speaking:
                    if len(user_text) < CUTIN_MIN_CHARS:
                        print(f"\n🔕 無視({len(user_text)}文字): {user_text}")
                        return
                    with last_ai_response_lock:
                        ai_text = last_ai_response
                    if is_ai_echo(user_text, ai_text):
                        print(f"\n🔕 AIエコー無視: {user_text}")
                        return
                    print(f"\n✂️ カットイン: [{speaker}]: {user_text}")
                    do_cutin()
                    await loop.run_in_executor(
                        None, call_bedrock_and_speak, user_text, speaker
                    )
                    return

                # カットイン直後の確定テキスト → 即応答
                if just_cutin:
                    just_cutin = False
                    print(f"\n⚡ カットイン後即応答: [{speaker}]: {user_text}")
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
                else:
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
