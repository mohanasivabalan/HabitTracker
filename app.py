"""
HabitTrack – Flask Application
================================
Endpoints
---------
GET  /            → redirect to /dashboard or /login
GET  /login       → login page
POST /login       → authenticate user
GET  /signup      → signup page
POST /signup      → register user
GET  /logout      → clear session, redirect to /login
GET  /dashboard   → main SPA (dashboard.html)
POST /analyze     → NLP + ML emotion analysis  ← core endpoint
GET  /history     → last 20 analyses for current user
GET  /model_info  → training report + ml_ready flag

Dependencies
------------
pip install flask spacy nltk scikit-learn
python -m spacy download en_core_web_sm
python -m nltk.downloader punkt averaged_perceptron_tagger wordnet
"""

import json
import pickle
import re
import sqlite3
import string
import warnings
from datetime import datetime
from functools import wraps
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

import nltk
import spacy
from flask import (Flask, g, jsonify, redirect, render_template,
                   request, session, url_for)
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer
from werkzeug.security import check_password_hash, generate_password_hash

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Bootstrap NLTK data (silent – only downloads if missing)
# ─────────────────────────────────────────────────────────────────────────────
for _pkg in ("punkt", "averaged_perceptron_tagger", "wordnet",
             "stopwords", "punkt_tab", "averaged_perceptron_tagger_eng"):
    try:
        nltk.download(_pkg, quiet=True)
    except Exception:
        pass

# ─────────────────────────────────────────────────────────────────────────────
# App & config
# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "habittrack-secret-key-change-in-production"

BASE_DIR   = Path(__file__).parent
MODEL_DIR  = BASE_DIR / "model"
DB_PATH    = BASE_DIR / "habittrack.db"

# ─────────────────────────────────────────────────────────────────────────────
# spaCy – load once at startup
# ─────────────────────────────────────────────────────────────────────────────
try:
    nlp_spacy = spacy.load("en_core_web_sm")
    SPACY_OK  = True
except OSError:
    nlp_spacy = None
    SPACY_OK  = False
    print("[WARN] spaCy model 'en_core_web_sm' not found. "
          "Run: python -m spacy download en_core_web_sm")

lemmatizer = WordNetLemmatizer()

# ─────────────────────────────────────────────────────────────────────────────
# ML model – loaded once
# ─────────────────────────────────────────────────────────────────────────────
EMOTION_MAP = {
    0: "neutral", 1: "anger", 2: "disgust", 3: "fear",
    4: "happiness", 5: "sadness", 6: "surprise",
}

CONTRACTION_MAP = {
    "can't": "cannot", "won't": "will not", "n't": " not",
    "'re":   " are",   "'ve":   " have",    "'ll": " will",
    "'d":    " would", "'m":    " am",      "it's":"it is",
    "i'm":   "i am",   "he's":  "he is",   "she's":"she is",
    "that's":"that is","what's":"what is", "there's":"there is",
}

NEGATION = {
    "not","no","never","nothing","nobody","nowhere","neither","nor",
    "cannot","cant","wont","wouldnt","shouldnt","couldnt","isnt",
    "arent","wasnt","werent","dont","doesnt","didnt","havent",
    "hasnt","hadnt",
}

# ─────────────────────────────────────────────────────────────────────────────
# LexicalFeatureExtractor – must be defined here so pickle can deserialise
# the feature_pipeline.pkl that was saved during training (train_model.py ran
# this class as __main__; app.py is now __main__, so it must live here too).
# ─────────────────────────────────────────────────────────────────────────────
EMOTION_LEXICON = {
    "anger":     ["angry","furious","rage","mad","hate","annoyed","frustrated",
                  "irritated","outraged","livid","infuriated","resentful"],
    "disgust":   ["disgusting","gross","awful","horrible","nasty","yuck","ew",
                  "repulsive","revolting","vile","dreadful","terrible"],
    "fear":      ["scared","afraid","fear","terrified","panic","anxious","worried",
                  "nervous","frightened","horror","dread","phobia"],
    "happiness": ["happy","great","wonderful","amazing","fantastic","love","joy",
                  "excited","thrilled","delighted","glad","pleased","cheerful",
                  "ecstatic","elated","blissful","smile","laugh"],
    "sadness":   ["sad","unhappy","depressed","miserable","cry","crying","tears",
                  "grief","heartbroken","lonely","hopeless","sorrow","mourn"],
    "surprise":  ["wow","really","unbelievable","incredible","shocking","omg",
                  "amazing","unexpected","astonishing","astonished","stunned"],
    "neutral":   [],
}

class LexicalFeatureExtractor(BaseEstimator, TransformerMixin):
    """Mirrors the class in train_model.py exactly — required for pickle compat."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        out = []
        for text in X:
            lower  = str(text).lower()
            tokens = lower.split()
            feat   = []
            for _, words in EMOTION_LEXICON.items():
                feat.append(sum(1 for w in tokens if w in words))
            feat.append(text.count("!"))
            feat.append(text.count("?"))
            feat.append(text.count("..."))
            feat.append(sum(1 for w in tokens if w in NEGATION))
            feat.append(len(tokens))
            feat.append(len(text))
            feat.append(sum(c.isupper() for c in text) / max(len(text), 1))
            feat.append(sum(len(w) for w in tokens) / max(len(tokens), 1))
            out.append(feat)
        return np.array(out, dtype=np.float32)

def _load_models():
    """Load trained ML artifacts. Returns (model, feat_pipe, label_enc) or Nones."""
    try:
        with open(MODEL_DIR / "emotion_model.pkl",    "rb") as f: model     = pickle.load(f)
        with open(MODEL_DIR / "feature_pipeline.pkl", "rb") as f: feat_pipe = pickle.load(f)
        with open(MODEL_DIR / "label_encoder.pkl",    "rb") as f: label_enc = pickle.load(f)
        return model, feat_pipe, label_enc
    except FileNotFoundError:
        return None, None, None

ML_MODEL, FEAT_PIPE, LABEL_ENC = _load_models()
ML_READY = ML_MODEL is not None

def _load_report():
    rpt_path = MODEL_DIR / "training_report.json"
    if rpt_path.exists():
        with open(rpt_path) as f:
            return json.load(f)
    return {}

# ─────────────────────────────────────────────────────────────────────────────
# Suggestion rules (keyword-based fallback)
# ─────────────────────────────────────────────────────────────────────────────
KEYWORD_RULES = {
    "stressed": {
        "tag": "stressed",
        "keywords": ["stressed","stress","overwhelmed","deadline","pressure","burnout","anxious","anxiety"],
        "suggestions": [
            "Try the 4-7-8 breathing technique: inhale 4s, hold 7s, exhale 8s.",
            "Break your task list into 3 micro-goals for today.",
            "Take a 10-minute walk — movement clears cortisol.",
            "Write down the one thing worrying you most, then close the notebook.",
        ],
    },
    "low_energy": {
        "tag": "low_energy",
        "keywords": ["tired","exhausted","drained","sleepy","fatigue","lethargic","sluggish"],
        "suggestions": [
            "Drink a full glass of water — dehydration mimics fatigue.",
            "Try a 20-minute power nap (set an alarm to avoid grogginess).",
            "Eat a protein-rich snack to stabilise blood sugar.",
            "Step outside for 5 minutes of natural light.",
        ],
    },
    "sleep": {
        "tag": "sleep",
        "keywords": ["sleep","insomnia","cant sleep","awake","nighttime","bedtime","rest","nap"],
        "suggestions": [
            "Keep your bedroom cool (16–19 °C / 61–66 °F) for deeper sleep.",
            "Avoid screens 1 hour before bed — use blue-light glasses if needed.",
            "A magnesium glycinate supplement (200–400 mg) can aid relaxation.",
            "Write tomorrow's to-do list tonight so your brain can switch off.",
        ],
    },
    "fitness": {
        "tag": "fitness",
        "keywords": ["gym","workout","exercise","training","run","running","lift","cardio","yoga","weights"],
        "suggestions": [
            "Log your session: sets, reps, and how you felt — trends matter.",
            "Aim for 20–30 g protein within 30 minutes post-workout.",
            "Schedule your next session now while motivation is high.",
            "Include 5 minutes of stretching to cut next-day soreness.",
        ],
    },
    "nutrition": {
        "tag": "nutrition",
        "keywords": ["eat","food","diet","meal","hungry","snack","calories","nutrition","weight"],
        "suggestions": [
            "Fill half your plate with vegetables before adding carbs or protein.",
            "Prep ingredients for two meals on Sunday to avoid weekday choices.",
            "Track meals for 3 days — awareness alone reduces overeating.",
            "Replace one processed snack daily with nuts or fruit.",
        ],
    },
    "sadness": {
        "tag": "sad",
        "keywords": ["sad","unhappy","depressed","down","crying","lonely","hopeless","grief","heartbroken"],
        "suggestions": [
            "Reach out to one friend or family member — connection matters.",
            "Allow yourself to feel it: journaling for 10 minutes can help.",
            "Go for a gentle walk in nature — it measurably lifts mood.",
            "If sadness persists, consider speaking with a professional.",
        ],
    },
    "happiness": {
        "tag": "happy",
        "keywords": ["happy","great","amazing","wonderful","excited","fantastic","joy","thrilled","elated"],
        "suggestions": [
            "Write down 3 specific things that made you feel good today.",
            "Share your positive energy — call or message someone you care about.",
            "Use this momentum to tackle one task you've been putting off.",
            "Savour the moment: positive states are worth consciously noting.",
        ],
    },
    "motivation": {
        "tag": "motivation",
        "keywords": ["motivated","goal","achieve","ambition","dream","focus","productive","progress"],
        "suggestions": [
            "Define one measurable outcome for the next 7 days.",
            "Use time-blocking: assign specific tasks to specific hours.",
            "Tell someone your goal — accountability doubles follow-through.",
            "Celebrate small wins; dopamine fuels the next step.",
        ],
    },
    "social": {
        "tag": "social",
        "keywords": ["friend","family","relationship","meeting","people","social","party","date","colleague"],
        "suggestions": [
            "Reflect on which relationships energise vs drain you.",
            "Schedule regular check-ins with people who matter.",
            "Practice active listening — put your phone away during conversations.",
            "Express gratitude to one person today.",
        ],
    },
    "mindfulness": {
        "tag": "mindfulness",
        "keywords": ["meditat","mindful","breath","calm","peace","relax","present","zen","serene"],
        "suggestions": [
            "Try a 5-minute body-scan meditation before bed.",
            "Use the 5-4-3-2-1 grounding technique when feeling overwhelmed.",
            "Practise single-tasking: one thing, full attention.",
            "Spend 2 minutes on gratitude journaling each morning.",
        ],
    },
}

EMOTION_SUGGESTIONS = {
    "anger": {
        "tag": "angry",
        "suggestions": [
            "Pause before responding — wait 10 seconds before reacting.",
            "Channel the energy: a brisk walk or workout can defuse anger fast.",
            "Write out what's bothering you, then decide if it's worth engaging.",
            "Ask yourself: will this matter in 5 years?",
        ],
    },
    "disgust": {
        "tag": "uncomfortable",
        "suggestions": [
            "Identify the specific trigger and decide if you can limit exposure.",
            "Ground yourself with slow breathing to calm the nervous system.",
            "Talk through what you experienced with someone you trust.",
            "Engage in an activity you genuinely enjoy to reset your mood.",
        ],
    },
    "fear": {
        "tag": "anxious",
        "suggestions": [
            "Write down your fear and the realistic worst-case scenario.",
            "Use box breathing (4s in, 4s hold, 4s out, 4s hold) to calm the nervous system.",
            "Break the feared situation into the smallest possible first step.",
            "Speak to someone you trust — externalising fear reduces its power.",
        ],
    },
    "happiness": {
        "tag": "happy",
        "suggestions": [
            "Capture this moment: write 3 specific things that made you happy.",
            "Share your positive energy with someone who needs a lift.",
            "Use this momentum to tackle a goal you've been postponing.",
            "Practise gratitude: name one person who contributed to your good day.",
        ],
    },
    "sadness": {
        "tag": "sad",
        "suggestions": [
            "Allow yourself to feel it — suppressing sadness prolongs it.",
            "Reach out: even a short message to a friend helps.",
            "A gentle 20-minute walk in daylight measurably lifts mood.",
            "If sadness is persistent, consider talking to a professional.",
        ],
    },
    "surprise": {
        "tag": "surprised",
        "suggestions": [
            "Give yourself a moment to process before reacting.",
            "Reflect on whether this surprise changes any of your plans.",
            "Talk through it with someone to gain perspective.",
            "Surprises can be opportunities — look for the upside.",
        ],
    },
    "neutral": {
        "tag": "general",
        "suggestions": [
            "Use this steady moment to plan your next week.",
            "A neutral day is a great time to build a new habit.",
            "Check in with your body: hydration, posture, breath.",
            "Reach out to someone you haven't spoken to in a while.",
        ],
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Database helpers
# ─────────────────────────────────────────────────────────────────────────────
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH, detect_types=sqlite3.PARSE_DECLTYPES)
        g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close_db(exc=None):
    db = g.pop("db", None)
    if db:
        db.close()

def init_db():
    db = sqlite3.connect(DB_PATH)
    db.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id       INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT    NOT NULL,
            email    TEXT    NOT NULL UNIQUE,
            password TEXT    NOT NULL,
            created  TEXT    DEFAULT (datetime('now'))
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS analyses (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     INTEGER NOT NULL,
            text        TEXT    NOT NULL,
            emotion     TEXT,
            confidence  REAL,
            suggestions TEXT,
            timestamp   TEXT    DEFAULT (datetime('now')),
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    """)
    db.commit()
    db.close()

init_db()

# ─────────────────────────────────────────────────────────────────────────────
# Auth decorator
# ─────────────────────────────────────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated

# ─────────────────────────────────────────────────────────────────────────────
# Text preprocessing (mirrors train_model.py)
# ─────────────────────────────────────────────────────────────────────────────
def expand_contractions(text):
    for c, exp in CONTRACTION_MAP.items():
        text = text.replace(c, exp)
    return text

def handle_negation(tokens):
    result, negate = [], False
    for tok in tokens:
        if tok in NEGATION:
            negate = True
            result.append(tok)
        elif negate and tok in string.punctuation:
            negate = False
            result.append(tok)
        elif negate:
            result.append("NEG_" + tok)
        else:
            result.append(tok)
    return result

def preprocess(text, negate=True):
    text   = str(text).lower()
    text   = expand_contractions(text)
    text   = re.sub(r"([!?])", r" \1 ", text)
    text   = re.sub(r"[^\w\s!?]", " ", text)
    tokens = text.split()
    if negate:
        tokens = handle_negation(tokens)
    return " ".join(tokens)

# ─────────────────────────────────────────────────────────────────────────────
# ML prediction
# ─────────────────────────────────────────────────────────────────────────────
def predict_emotion(text):
    """Returns dict with emotion, confidence, all_emotions, model_used."""
    if not ML_READY:
        return None

    cleaned  = preprocess(text)
    features = FEAT_PIPE.transform([cleaned])

    proba    = ML_MODEL.predict_proba(features)[0]
    classes  = ML_MODEL.classes_           # encoded label integers
    label_idx = int(proba.argmax())
    label_enc_val = classes[label_idx]
    emotion  = EMOTION_MAP.get(int(label_enc_val), "neutral")

    all_emotions = {
        EMOTION_MAP.get(int(classes[i]), f"cls_{i}"): float(proba[i])
        for i in range(len(proba))
    }

    return {
        "emotion":    emotion,
        "confidence": float(proba[label_idx]),
        "all_emotions": all_emotions,
        "model_used": "Deep Neural Network",
    }

# ─────────────────────────────────────────────────────────────────────────────
# Suggestion builder
# ─────────────────────────────────────────────────────────────────────────────
def build_suggestions(text, ml_emotion=None):
    """Returns list of suggestion group dicts."""
    lower   = text.lower()
    groups  = []
    seen_tags = set()

    # 1. Keyword-based groups
    for rule in KEYWORD_RULES.values():
        matched = [kw for kw in rule["keywords"] if kw in lower]
        if matched:
            tag = rule["tag"]
            if tag not in seen_tags:
                seen_tags.add(tag)
                groups.append({
                    "emotion_tag":      tag,
                    "matched_keywords": matched[:4],
                    "suggestions":      rule["suggestions"],
                    "source":           "keyword",
                })

    # 2. ML-based group (if model is available and tag not already covered)
    if ml_emotion and ml_emotion in EMOTION_SUGGESTIONS:
        emo_data = EMOTION_SUGGESTIONS[ml_emotion]
        tag      = emo_data["tag"]
        if tag not in seen_tags:
            seen_tags.add(tag)
            groups.append({
                "emotion_tag":      tag,
                "matched_keywords": [],
                "suggestions":      emo_data["suggestions"],
                "source":           "ML model",
            })

    # 3. Fallback: always give at least one group
    if not groups:
        fallback = EMOTION_SUGGESTIONS.get(ml_emotion or "neutral",
                                           EMOTION_SUGGESTIONS["neutral"])
        groups.append({
            "emotion_tag":      fallback["tag"],
            "matched_keywords": [],
            "suggestions":      fallback["suggestions"],
            "source":           "ML model",
        })

    return groups[:4]   # cap at 4 groups

# ─────────────────────────────────────────────────────────────────────────────
# NLP helpers
# ─────────────────────────────────────────────────────────────────────────────
def get_tokens(text):
    try:
        tokens = nltk.word_tokenize(text)
        stopwords_set = set(nltk.corpus.stopwords.words("english"))
        return [t for t in tokens if t.isalpha() and t.lower() not in stopwords_set]
    except Exception:
        return text.split()

def get_pos_tags(text):
    try:
        tokens = nltk.word_tokenize(text)
        tagged = nltk.pos_tag(tokens)
        return [{"word": w, "tag": t} for w, t in tagged]
    except Exception:
        return []

def get_entities(text):
    if not SPACY_OK:
        return []
    try:
        doc = nlp_spacy(text)
        return [{"text": ent.text, "label": ent.label_} for ent in doc.ents]
    except Exception:
        return []

def get_dependencies(text):
    if not SPACY_OK:
        return []
    try:
        doc = nlp_spacy(text)
        return [
            {"word": t.text, "pos": t.pos_, "dep": t.dep_, "head": t.head.text}
            for t in doc
            if not t.is_space
        ][:30]   # cap for display
    except Exception:
        return []

def _wn_pos(treebank_tag):
    if treebank_tag.startswith("J"): return wordnet.ADJ
    if treebank_tag.startswith("V"): return wordnet.VERB
    if treebank_tag.startswith("N"): return wordnet.NOUN
    if treebank_tag.startswith("R"): return wordnet.ADV
    return wordnet.NOUN

def get_wsd(text):
    """Simple WSD: for content words, pick most common WordNet sense."""
    try:
        tokens = nltk.word_tokenize(text)
        tagged = nltk.pos_tag(tokens)
        results = []
        for word, tag in tagged:
            if not word.isalpha() or len(word) < 4:
                continue
            wn_pos  = _wn_pos(tag)
            synsets = wordnet.synsets(word, pos=wn_pos)
            if synsets:
                syn  = synsets[0]
                defn = syn.definition()
                name = syn.lemmas()[0].name().replace("_", " ")
                results.append({"word": word, "sense": name, "definition": defn})
            if len(results) >= 8:   # cap
                break
        return results
    except Exception:
        return []

# ─────────────────────────────────────────────────────────────────────────────
# Routes – Auth
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))

@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    if request.method == "GET":
        return render_template("login.html", error=None, success=None)

    email    = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")
    db       = get_db()
    user     = db.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()

    if not user or not check_password_hash(user["password"], password):
        return render_template("login.html",
                               error="Invalid email or password.", success=None)

    session.clear()
    session["user_id"]  = user["id"]
    session["username"] = user["username"]
    return redirect(url_for("dashboard"))

@app.route("/signup", methods=["GET", "POST"])
def signup():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    if request.method == "GET":
        return render_template("signup.html", error=None)

    username = request.form.get("username", "").strip()
    email    = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")
    confirm  = request.form.get("confirm_password", "")

    if not username or not email or not password:
        return render_template("signup.html", error="All fields are required.")
    if len(password) < 6:
        return render_template("signup.html", error="Password must be at least 6 characters.")
    if password != confirm:
        return render_template("signup.html", error="Passwords do not match.")

    db = get_db()
    if db.execute("SELECT id FROM users WHERE email=?", (email,)).fetchone():
        return render_template("signup.html", error="Email already registered.")

    hashed = generate_password_hash(password)
    db.execute("INSERT INTO users (username, email, password) VALUES (?,?,?)",
               (username, email, hashed))
    db.commit()
    return redirect(url_for("login") + "?success=Account+created!+Please+log+in.")

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

# ─────────────────────────────────────────────────────────────────────────────
# Routes – Dashboard
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/dashboard")
@login_required
def dashboard():
    return render_template("dashboard.html",
                           username=session["username"],
                           ml_ready=ML_READY)

# ─────────────────────────────────────────────────────────────────────────────
# Routes – Core API
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/analyze", methods=["POST"])
@login_required
def analyze():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "No text provided."}), 400
    if len(text) < 5:
        return jsonify({"error": "Text too short."}), 400
    if len(text) > 2000:
        return jsonify({"error": "Text too long (max 2000 characters)."}), 400

    # 1. ML emotion prediction
    ml_result = predict_emotion(text)
    ml_emotion = ml_result["emotion"] if ml_result else None

    # 2. Suggestions
    suggestions = build_suggestions(text, ml_emotion)

    # 3. NLP pipeline
    tokens       = get_tokens(text)
    pos_tags     = get_pos_tags(text)
    entities     = get_entities(text)
    wsd          = get_wsd(text)
    dependencies = get_dependencies(text)

    # 4. Persist to DB
    try:
        db = get_db()
        suggestion_summary = "; ".join(
            grp["emotion_tag"] for grp in suggestions
        )
        db.execute(
            "INSERT INTO analyses (user_id, text, emotion, confidence, suggestions) "
            "VALUES (?,?,?,?,?)",
            (
                session["user_id"],
                text[:500],
                ml_emotion or "neutral",
                ml_result["confidence"] if ml_result else 0.0,
                suggestion_summary,
            ),
        )
        db.commit()
    except Exception as e:
        app.logger.warning(f"DB write failed: {e}")

    return jsonify({
        "original_text": text,
        "ml_result":     ml_result,
        "suggestions":   suggestions,
        "tokens":        tokens,
        "pos_tags":      pos_tags,
        "entities":      entities,
        "wsd":           wsd,
        "dependencies":  dependencies,
    })

@app.route("/history")
@login_required
def history():
    db   = get_db()
    rows = db.execute(
        "SELECT text, emotion, confidence, suggestions, timestamp "
        "FROM analyses WHERE user_id=? ORDER BY id DESC LIMIT 20",
        (session["user_id"],),
    ).fetchall()

    result = []
    for row in rows:
        ts = row["timestamp"]
        try:
            dt  = datetime.fromisoformat(ts)
            ts  = dt.strftime("%d %b %Y, %H:%M")
        except Exception:
            pass
        result.append({
            "text":        row["text"],
            "emotion":     row["emotion"],
            "confidence":  row["confidence"],
            "suggestions": row["suggestions"],
            "timestamp":   ts,
        })
    return jsonify(result)

@app.route("/model_info")
@login_required
def model_info():
    return jsonify({
        "ml_ready": ML_READY,
        "report":   _load_report(),
    })

# ─────────────────────────────────────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, port=5000)