# -*- coding: utf-8 -*-
"""
EArSL Direction-1 FastAPI server
  upload video -> MediaPipe extract (306-dim) -> CTC Phase1 -> gloss2arabic -> Arabic

Run:
  uvicorn app:app --host 0.0.0.0 --port 8000
Then on this machine:      http://localhost:8000
On a phone (same Wi-Fi):   http://<this-machine-LAN-IP>:8000
"""

import os
import io
import json
import pickle
import tempfile
import numpy as np
import tensorflow as tf
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Input, Embedding, GRU, Dense, Concatenate, Attention
from tensorflow.keras.models import Model
from sklearn.preprocessing import LabelEncoder

# ══════════════════════════════════════════════════════════════
# PATHS  — edit to your local copies
# ══════════════════════════════════════════════════════════════
BASE             = os.environ.get("EARSL_BASE", "./files")
CTC_MODEL_PATH   = f"{BASE}/CTC/ctc_phase1_complete.keras"
SEQ2SEQ_ENC_PATH = f"{BASE}/gloss to arabic/gloss2arabic_encoder.weights.h5"
SEQ2SEQ_MOD_PATH = f"{BASE}/gloss to arabic/gloss2arabic.weights.h5"
SEQ2SEQ_TOK_PATH = f"{BASE}/gloss to arabic/gloss2arabic_tokenizers.pkl"
SEQ2SEQ_META     = f"{BASE}/gloss to arabic/gloss2arabic_meta.json"
CTC_META         = f"{BASE}/CTC/ctc_meta.json"
LE_JSON          = f"{BASE}/TCN/label_encoder_classes.json"
PROTOS_NPY       = f"{BASE}/CTC/protos.npy"

# MediaPipe .task models (download once; see README)
FACE_MODEL = f"{BASE}/mp/face_landmarker.task"
POSE_MODEL = f"{BASE}/mp/pose_landmarker_full.task"
HAND_MODEL = f"{BASE}/mp/hand_landmarker.task"

FEATURE_DIM = 306
TARGET_FPS  = 21
EPS         = 1e-4

# ── landmark indices (verbatim from preprocessing script) ──────
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW       = 13, 14
LEFT_WRIST, RIGHT_WRIST       = 15, 16
POSE_IDX = [LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST]
MOUTH_IDX         = list(range(61, 88))
LEFT_EYEBROW_IDX  = list(range(46, 56))
RIGHT_EYEBROW_IDX = list(range(276, 286))
NOSE_IDX          = [1, 2, 4, 5, 6, 168, 197]
IMPORTANT_FACE_IDX = list(dict.fromkeys(
    MOUTH_IDX + LEFT_EYEBROW_IDX + RIGHT_EYEBROW_IDX + NOSE_IDX))

# ══════════════════════════════════════════════════════════════
# MODEL LOADING (once at startup)
# ══════════════════════════════════════════════════════════════
class L2Normalize(tf.keras.layers.Layer):
    supports_masking = True
    def call(self, x):
        return tf.math.l2_normalize(x, axis=-1)

print("loading CTC Phase 1 encoder")
ctc_model = tf.keras.models.load_model(
    CTC_MODEL_PATH, custom_objects={"L2Normalize": L2Normalize}, compile=False)
ctc_max_time = ctc_model.input_shape[1] or 0

print("loading label encoder")
with open(LE_JSON, encoding="utf-8") as f:
    le_classes = json.load(f)
le = LabelEncoder(); le.classes_ = np.array(le_classes)

with open(CTC_META) as f:
    ctc_meta = json.load(f)
BLANK_INDEX       = ctc_meta.get("blank_index", 0)
num_valid_glosses = ctc_meta.get("num_valid_glosses", len(le_classes))
UNK_INDEX         = ctc_meta.get("unk_index", num_valid_glosses + 1)
UNK_GLOSS         = ctc_meta.get("unk_gloss", "G999")
TEMPERATURE       = ctc_meta.get("temperature", 3.0)

print("loading prototypes")
protos_full = np.load(PROTOS_NPY).astype(np.float32)
assert protos_full.shape[0] == len(le_classes), "protos rows != classes"
protos_gpu = tf.constant(protos_full, dtype=tf.float32)

print("loading seq2seq")
with open(SEQ2SEQ_META) as f:
    seq_meta = json.load(f)
max_enc_len = seq_meta["max_enc"]; max_dec_len = seq_meta["max_dec"]
sos_id = seq_meta["sos_id"]; eos_id = seq_meta["eos_id"]
src_vocab = seq_meta["src_vocab"]; tgt_vocab = seq_meta["tgt_vocab"]
EMBED_DIM_S = seq_meta.get("embed_dim", 128); GRU_UNITS = seq_meta.get("gru_units", 256)

enc_input = Input(shape=(max_enc_len,), name="enc_input")
enc_emb   = Embedding(src_vocab, EMBED_DIM_S, mask_zero=True, name="enc_embed")(enc_input)
enc_out, enc_state = GRU(GRU_UNITS, return_sequences=True, return_state=True, name="enc_gru")(enc_emb)
dec_input = Input(shape=(max_dec_len - 1,), name="dec_input")
dec_emb   = Embedding(tgt_vocab, EMBED_DIM_S, mask_zero=True, name="dec_embed")(dec_input)
dec_gru   = GRU(GRU_UNITS, return_sequences=True, return_state=True, name="dec_gru")
dec_out, _ = dec_gru(dec_emb, initial_state=enc_state)
attention = Attention(use_scale=True, name="attention")
context   = attention([dec_out, enc_out])
combined  = Concatenate(name="combine")([dec_out, context])
logits    = Dense(tgt_vocab, name="output_dense")(combined)
seq2seq_training = Model([enc_input, dec_input], logits)
seq2seq_encoder  = Model(enc_input, [enc_out, enc_state])
seq2seq_training.load_weights(SEQ2SEQ_MOD_PATH)
seq2seq_encoder.load_weights(SEQ2SEQ_ENC_PATH)

with open(SEQ2SEQ_TOK_PATH, "rb") as f:
    _toks = pickle.load(f)
gloss_tok = _toks["src"]; arabic_tok = _toks["tgt"]
print("all models loaded.")

# ══════════════════════════════════════════════════════════════
# PREPROCESSING (verbatim logic from the preprocessing script)
# ══════════════════════════════════════════════════════════════
BaseOptions       = mp.tasks.BaseOptions
VisionRunningMode = vision.RunningMode

def build_landmarkers():
    face_lm = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=FACE_MODEL),
            running_mode=VisionRunningMode.VIDEO))
    pose_lm = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=POSE_MODEL),
            running_mode=VisionRunningMode.VIDEO))
    hand_lm = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=HAND_MODEL),
            running_mode=VisionRunningMode.VIDEO, num_hands=2))
    return face_lm, pose_lm, hand_lm

def normalize_points(points, center, scale):
    if not np.any(points):
        return np.zeros(points.size)
    points = points - center
    points = points / max(scale, EPS)
    return points.flatten()

def compute_shoulder_reference(pose_array):
    left  = pose_array[LEFT_SHOULDER]; right = pose_array[RIGHT_SHOULDER]
    center = (left + right) / 2.0
    width  = float(np.linalg.norm(left - right))
    return center, width

def extract_frame_features(frame_rgb, timestamp_ms, face_lm, pose_lm, hand_lm):
    n_pose = len(POSE_IDX)*3; n_hand = 21*3; n_face = len(IMPORTANT_FACE_IDX)*3
    zero_frame = np.zeros(n_pose + n_hand + n_hand + n_face)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    pose_res = pose_lm.detect_for_video(mp_image, timestamp_ms)
    face_res = face_lm.detect_for_video(mp_image, timestamp_ms)
    hand_res = hand_lm.detect_for_video(mp_image, timestamp_ms)

    if pose_res.pose_landmarks:
        pose_arr = np.array([[lm.x, lm.y, lm.z] for lm in pose_res.pose_landmarks[0]])
        center, width = compute_shoulder_reference(pose_arr)
        if width < 0.05:
            return zero_frame
        pose_vec = normalize_points(pose_arr[POSE_IDX], center, width)
    else:
        return zero_frame

    left_hand = np.zeros((21, 3)); right_hand = np.zeros((21, 3))
    if hand_res.hand_landmarks:
        for hand_lms, handedness in zip(hand_res.hand_landmarks, hand_res.handedness):
            label = handedness[0].category_name
            pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms])
            if label == "Left":
                left_hand = pts
            else:
                right_hand = pts
    left_vec  = normalize_points(left_hand,  center, width)
    right_vec = normalize_points(right_hand, center, width)

    if face_res.face_landmarks:
        f0 = face_res.face_landmarks[0]
        face_pts = np.array([[f0[i].x, f0[i].y, f0[i].z] for i in IMPORTANT_FACE_IDX])
        face_vec = normalize_points(face_pts, center, width)
    else:
        face_vec = np.zeros(n_face)

    return np.concatenate([pose_vec, left_vec, right_vec, face_vec])

def video_to_features(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    original_fps = cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS
    frame_skip   = max(1, round(original_fps / TARGET_FPS))
    face_lm, pose_lm, hand_lm = build_landmarkers()
    all_frames, frame_idx = [], 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_skip == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts = int((frame_idx / original_fps) * 1000)
            all_frames.append(extract_frame_features(frame_rgb, ts, face_lm, pose_lm, hand_lm))
        frame_idx += 1
    cap.release()
    face_lm.close(); pose_lm.close(); hand_lm.close()
    if not all_frames:
        return None
    return np.array(all_frames, dtype=np.float32)

# ══════════════════════════════════════════════════════════════
# INFERENCE
# ══════════════════════════════════════════════════════════════
def ctc_id_to_gloss(cid):
    if cid == BLANK_INDEX: return "<BLANK>"
    if cid == UNK_INDEX:   return UNK_GLOSS
    return le.inverse_transform([cid - 1])[0]

def embeddings_to_logits(frame_embs):
    sims = tf.matmul(frame_embs, protos_gpu, transpose_b=True) * TEMPERATURE
    b = tf.shape(frame_embs)[0]; t = tf.shape(frame_embs)[1]
    return tf.concat([tf.zeros([b, t, 1]), sims, tf.zeros([b, t, 1])], axis=-1)

def ctc_decode(seq):
    seq = np.clip(seq.astype(np.float32), -5, 5)
    real_len = seq.shape[0]
    if ctc_max_time and ctc_max_time > 0:
        real_len = min(seq.shape[0], ctc_max_time)
        if seq.shape[0] > ctc_max_time:
            seq = seq[:ctc_max_time]
        elif seq.shape[0] < ctc_max_time:
            seq = np.vstack([seq, np.zeros((ctc_max_time - seq.shape[0], FEATURE_DIM), np.float32)])
    x = seq[np.newaxis]
    embs   = ctc_model(tf.constant(x, tf.float32), training=False)
    logits = embeddings_to_logits(embs)
    lt = tf.clip_by_value(tf.transpose(logits, [1, 0, 2]), 1e-7, 1e9)
    decoded, _ = tf.nn.ctc_greedy_decoder(
        inputs=tf.math.log(lt),
        sequence_length=np.array([real_len], dtype=np.int32),
        blank_index=BLANK_INDEX)
    dense = tf.sparse.to_dense(decoded[0], default_value=-1).numpy()
    ids = dense[0][dense[0] >= 0]
    return [ctc_id_to_gloss(int(i)) for i in ids] if len(ids) > 0 else []

def seq2seq_translate(gloss_list, max_output=50):
    if not gloss_list:
        return ""
    enc_seq = pad_sequences(gloss_tok.texts_to_sequences([" ".join(gloss_list)]),
                            maxlen=max_enc_len, padding="post")
    enc_o, enc_s = seq2seq_encoder.predict(enc_seq, verbose=0)
    tok, state, result = np.array([[sos_id]]), enc_s, []
    for _ in range(max_output):
        d_emb = seq2seq_training.get_layer("dec_embed")(tok)
        d_out, state = seq2seq_training.get_layer("dec_gru")(d_emb, initial_state=state)
        ctx = seq2seq_training.get_layer("attention")([d_out, enc_o])
        cat = tf.concat([d_out, ctx], axis=-1)
        lg  = seq2seq_training.get_layer("output_dense")(cat)
        pid = int(tf.argmax(lg[0, 0]).numpy())
        if pid == eos_id:
            break
        w = arabic_tok.index_word.get(pid, "")
        if w not in ("<sos>", "<eos>", "<unk>", ""):
            result.append(w)
        tok = np.array([[pid]])
    return " ".join(result)

def run_pipeline(video_path):
    feats = video_to_features(video_path)
    if feats is None:
        return {"error": "Could not extract features (no readable frames / no pose detected).",
                "glosses": [], "arabic": ""}
    total = feats.shape[0]
    zero_frames = int(np.sum(np.all(feats == 0, axis=1)))
    glosses_raw = ctc_decode(feats)
    glosses = [g.split("_")[0] for g in glosses_raw]
    arabic  = seq2seq_translate(glosses)
    return {
        "glosses": glosses,
        "glosses_named": glosses_raw,
        "arabic": arabic,
        "frames": total,
        "zero_frames": zero_frames,
    }

# ══════════════════════════════════════════════════════════════
# FASTAPI APP
# ══════════════════════════════════════════════════════════════
app = FastAPI(title="EArSL Direction 1")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename or "video.mp4")[1] or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        result = run_pipeline(tmp_path)
    except Exception as e:
        result = {"error": str(e), "glosses": [], "arabic": ""}
    finally:
        os.unlink(tmp_path)
    return JSONResponse(result)

@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_PAGE

HTML_PAGE = """<!DOCTYPE html>
<html lang="ar" dir="auto">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>EArSL — Sign to Arabic</title>
<style>
  * { box-sizing: border-box; }
  body { font-family: -apple-system, system-ui, sans-serif; margin: 0;
         background: #0f1320; color: #e8eaf0; min-height: 100vh; }
  .wrap { max-width: 640px; margin: 0 auto; padding: 24px 18px 60px; }
  h1 { font-size: 1.35rem; font-weight: 650; margin: 8px 0 4px; }
  .sub { color: #9aa0b4; font-size: .9rem; margin-bottom: 24px; }
  .card { background: #171c2e; border: 1px solid #232a42; border-radius: 16px;
          padding: 20px; margin-bottom: 18px; }
  input[type=file] { width: 100%; padding: 14px; background: #0f1320;
          border: 1px dashed #3a4566; border-radius: 12px; color: #cdd2e4; }
  button { width: 100%; margin-top: 14px; padding: 14px; font-size: 1rem;
           font-weight: 600; border: none; border-radius: 12px; cursor: pointer;
           background: #4a6cf7; color: white; }
  button:disabled { opacity: .5; cursor: default; }
  video { width: 100%; border-radius: 12px; margin-top: 14px; background: #000; }
  .label { font-size: .78rem; text-transform: uppercase; letter-spacing: .06em;
           color: #8088a0; margin-bottom: 6px; }
  .arabic { font-size: 1.5rem; line-height: 1.6; direction: rtl; text-align: right;
            min-height: 1.6em; }
  .glosses { font-family: ui-monospace, monospace; color: #7fd6a8; font-size: .95rem;
             direction: ltr; word-spacing: 4px; }
  .meta { color: #6b7290; font-size: .8rem; margin-top: 10px; direction: ltr; }
  .spinner { display: none; margin: 16px auto 0; width: 30px; height: 30px;
             border: 3px solid #2a3150; border-top-color: #4a6cf7; border-radius: 50%;
             animation: spin .8s linear infinite; }
  @keyframes spin { to { transform: rotate(360deg); } }
  .warn { color: #f0b95a; font-size: .82rem; margin-top: 8px; }
  .hidden { display: none; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Egyptian Arabic Sign Language</h1>
  <div class="sub">Upload a signing video — the system recognizes the signs and translates to Arabic.</div>

  <div class="card">
    <input id="file" type="file" accept="video/*">
    <video id="preview" class="hidden" controls muted playsinline></video>
    <button id="go" disabled>Translate</button>
    <div id="spinner" class="spinner"></div>
  </div>

  <div id="result" class="card hidden">
    <div class="label">Recognized glosses</div>
    <div id="glosses" class="glosses"></div>
    <div class="label" style="margin-top:18px">Arabic translation</div>
    <div id="arabic" class="arabic"></div>
    <div id="meta" class="meta"></div>
    <div id="warn" class="warn"></div>
  </div>
</div>

<script>
const fileInput = document.getElementById('file');
const go        = document.getElementById('go');
const preview   = document.getElementById('preview');
const spinner   = document.getElementById('spinner');
const resultBox = document.getElementById('result');
let chosen = null;

fileInput.addEventListener('change', e => {
  chosen = e.target.files[0];
  if (chosen) {
    preview.src = URL.createObjectURL(chosen);
    preview.classList.remove('hidden');
    go.disabled = false;
  }
});

go.addEventListener('click', async () => {
  if (!chosen) return;
  go.disabled = true;
  spinner.style.display = 'block';
  resultBox.classList.add('hidden');

  const fd = new FormData();
  fd.append('file', chosen);

  try {
    const r = await fetch('/predict', { method: 'POST', body: fd });
    const d = await r.json();
    document.getElementById('glosses').textContent =
        (d.glosses && d.glosses.length) ? d.glosses.join('  ') : '(none decoded)';
    document.getElementById('arabic').textContent = d.arabic || '—';
    document.getElementById('meta').textContent =
        d.frames ? `${d.frames} frames · ${d.zero_frames} with no pose detected` : '';
    const warn = document.getElementById('warn');
    if (d.error) { warn.textContent = '⚠ ' + d.error; }
    else if (d.zero_frames && d.frames && d.zero_frames > d.frames * 0.5) {
      warn.textContent = '⚠ Many frames had no detectable pose — recognition may be unreliable. Use a clearer, front-facing upper-body video.';
    } else { warn.textContent = ''; }
    resultBox.classList.remove('hidden');
  } catch (err) {
    alert('Request failed: ' + err);
  } finally {
    spinner.style.display = 'none';
    go.disabled = false;
  }
});
</script>
</body>
</html>"""
