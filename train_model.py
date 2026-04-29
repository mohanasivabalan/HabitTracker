"""
HabitTrack – Emotion Classification Model Trainer
===================================================
Dataset  : DailyDialog (train.csv)
Models   : Deep MLP (3-layer neural net)  <- main model
           Logistic Regression (lbfgs)    <- fixed — no more freezing
           LinearSVC (calibrated)         <- fast baseline

FIXES vs previous version
--------------------------
1. LogisticRegression solver changed from 'saga' -> 'lbfgs'
   saga is slow on 70k-dim sparse matrices; lbfgs converges fast
2. max_iter lowered to 300, tol loosened to 1e-3 — finishes in ~1-2 min
3. Removed multi_class kwarg (removed in sklearn >= 1.5)
4. Removed ProcessPoolExecutor — fully sequential, Windows-safe
5. verbose=True on MLP so you can watch epoch progress
6. Windows-safe  if __name__ == '__main__':  guard

Run:
    python train_model.py
"""

import re
import json
import pickle
import string
import warnings
import time
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import FeatureUnion
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.utils import resample

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
DATA_PATH = Path("data/train.csv")
MODEL_DIR = Path("model")
MODEL_DIR.mkdir(exist_ok=True)

EMOTION_MAP = {
    0: "neutral",
    1: "anger",
    2: "disgust",
    3: "fear",
    4: "happiness",
    5: "sadness",
    6: "surprise",
}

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

NEGATION = {
    "not","no","never","nothing","nobody","nowhere","neither","nor",
    "cannot","cant","wont","wouldnt","shouldnt","couldnt","isnt",
    "arent","wasnt","werent","dont","doesnt","didnt","havent",
    "hasnt","hadnt",
}


# ─────────────────────────────────────────────────────────────────────────────
# 1. Data loading & parsing
# ─────────────────────────────────────────────────────────────────────────────
def parse_turns(dialog_str):
    raw   = str(dialog_str)
    parts = raw.split("\n")
    turns = []
    for p in parts:
        p = p.strip().strip("[]")
        p = re.sub(r"^['\"\s]+", "", p)
        p = re.sub(r"['\"\s]+$", "", p)
        p = p.strip()
        if len(p) > 3:
            turns.append(p)
    return turns


def parse_int_list(s):
    return list(map(int, re.findall(r"\d+", str(s))))


def load_dataset(path):
    df   = pd.read_csv(path)
    rows = []
    for _, row in df.iterrows():
        turns = parse_turns(row["dialog"])
        emos  = parse_int_list(row["emotion"])
        ml    = min(len(turns), len(emos))
        for i in range(ml):
            t = turns[i].strip()
            if len(t) > 3:
                rows.append({"text": t, "emotion": emos[i]})
    flat = pd.DataFrame(rows)
    print(f"  Loaded {len(flat):,} utterance-emotion pairs "
          f"from {len(df):,} dialogs")
    return flat


# ─────────────────────────────────────────────────────────────────────────────
# 2. Text preprocessing
# ─────────────────────────────────────────────────────────────────────────────
CONTRACTION_MAP = {
    "can't":  "cannot",    "won't":   "will not",  "n't":     " not",
    "'re":    " are",      "'ve":     " have",      "'ll":     " will",
    "'d":     " would",    "'m":      " am",        "it's":    "it is",
    "i'm":    "i am",      "he's":    "he is",      "she's":   "she is",
    "that's": "that is",   "what's":  "what is",    "there's": "there is",
}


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
# 3. Lexical features
# ─────────────────────────────────────────────────────────────────────────────
class LexicalFeatureExtractor(BaseEstimator, TransformerMixin):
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


# ─────────────────────────────────────────────────────────────────────────────
# 4. Feature pipeline
# ─────────────────────────────────────────────────────────────────────────────
def build_feature_pipeline():
    word_tfidf = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 3),
        max_features=40000, sublinear_tf=True, min_df=2,
    )
    char_tfidf = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 5),
        max_features=30000, sublinear_tf=True, min_df=3,
    )
    return FeatureUnion([
        ("word_tfidf", word_tfidf),
        ("char_tfidf", char_tfidf),
        ("lexical",    LexicalFeatureExtractor()),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# 5. Oversample minority classes for MLP
# ─────────────────────────────────────────────────────────────────────────────
def oversample_minority(X, y):
    counts    = Counter(y)
    max_count = max(counts.values())
    threshold = max_count // 4
    idx_all   = []
    for cls, cnt in counts.items():
        idx = np.where(y == cls)[0]
        if cnt < threshold:
            target = min(cnt * 3, max_count // 2)
            idx    = resample(idx, replace=True,
                              n_samples=target, random_state=42)
        idx_all.extend(idx)
    idx_all = np.array(idx_all)
    np.random.default_rng(42).shuffle(idx_all)
    return X[idx_all], y[idx_all]


# ─────────────────────────────────────────────────────────────────────────────
# 6. Model constructors
# ─────────────────────────────────────────────────────────────────────────────
def make_mlp():
    """
    Deep MLP — 3 hidden layers (512 -> 256 -> 128).
    verbose=True so you can watch epoch progress in the terminal.
    """
    return MLPClassifier(
        hidden_layer_sizes=(512, 256, 128),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=256,
        learning_rate="adaptive",
        learning_rate_init=0.001,
        max_iter=200,
        early_stopping=True,
        validation_fraction=0.10,
        n_iter_no_change=15,
        random_state=42,
        verbose=True,           # shows loss each epoch so you know it's alive
    )


def make_lr():
    """
    Logistic Regression — lbfgs solver.

    KEY FIX: switched from saga -> lbfgs
    - saga freezes on high-dimensional sparse TF-IDF (70k features)
    - lbfgs is a quasi-Newton method, converges in 1-2 min on same data
    - max_iter=300 + tol=1e-3 gives good accuracy without waiting forever
    - multi_class kwarg removed (not supported in sklearn >= 1.5)
    """
    return LogisticRegression(
        C=1.0,
        max_iter=300,           # enough for lbfgs to converge
        solver="lbfgs",         # KEY FIX: replaces saga
        tol=1e-3,               # looser tolerance = stops earlier, still accurate
        class_weight="balanced",
        random_state=42,
    )


def make_svm():
    """
    LinearSVC wrapped in CalibratedClassifierCV for probability estimates.
    """
    base = LinearSVC(
        C=0.5,
        max_iter=2000,
        class_weight="balanced",
        random_state=42,
    )
    return CalibratedClassifierCV(base, cv=3)


# ─────────────────────────────────────────────────────────────────────────────
# 7. Evaluation
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(model, X_test, y_test, label_names, name):
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    f1     = f1_score(y_test, y_pred, average="weighted")
    bar    = "-" * 52
    print(f"\n  {bar}")
    print(f"  {name}")
    print(f"  Accuracy : {acc:.4f}   Weighted-F1 : {f1:.4f}")
    print(f"  {bar}")
    print(classification_report(y_test, y_pred,
                                target_names=label_names, zero_division=0))
    return {"model": name, "accuracy": round(acc, 4), "f1_weighted": round(f1, 4)}


# ─────────────────────────────────────────────────────────────────────────────
# 8. Main pipeline  (fully sequential — no multiprocessing)
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 58)
    print("  HabitTrack - Emotion Classification Trainer")
    print("=" * 58)

    # 1. Load
    print("\n[1/6] Loading dataset ...")
    df = load_dataset(DATA_PATH)
    print("  Emotion distribution:")
    for eid, cnt in df["emotion"].value_counts().sort_index().items():
        print(f"    {eid} -> {EMOTION_MAP[eid]:<12} : {cnt:>6,}")

    # 2. Preprocess
    print("\n[2/6] Preprocessing text ...")
    df["clean"] = df["text"].apply(preprocess)
    print(f"  Before : {df['text'].iloc[10][:70]}")
    print(f"  After  : {df['clean'].iloc[10][:70]}")

    # 3. Encode labels
    print("\n[3/6] Encoding labels ...")
    le = LabelEncoder()
    df["label"] = le.fit_transform(df["emotion"])
    label_names  = [EMOTION_MAP[i] for i in sorted(EMOTION_MAP)]
    print(f"  Label order : {label_names}")

    # 4. Train/test split
    print("\n[4/6] Stratified 80/20 split ...")
    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        df["clean"].values, df["label"].values,
        test_size=0.20, stratify=df["label"].values, random_state=42,
    )
    print(f"  Train : {len(X_tr_raw):,}    Test : {len(X_te_raw):,}")

    # 5. Features
    print("\n[5/6] Fitting feature pipeline ...")
    feat_pipe = build_feature_pipeline()
    feat_pipe.fit(X_tr_raw)
    X_tr = feat_pipe.transform(X_tr_raw)
    X_te = feat_pipe.transform(X_te_raw)
    print(f"  Feature matrix shape : {X_tr.shape}")

    # ── Train models ──────────────────────────────────────────────────────────
    print("\n[6/6] Training models (sequential) ...")

    # [A] MLP
    print("\n  [A] Deep MLP  (512->256->128, ReLU, Adam) ...")
    print("      Epoch progress will print below:")
    t0 = time.time()
    X_tr_bal, y_tr_bal = oversample_minority(X_tr, y_tr)
    mlp = make_mlp()
    mlp.fit(X_tr_bal, y_tr_bal)
    mlp_time = time.time() - t0
    print(f"\n      Done in {mlp_time:.1f}s | iterations: {mlp.n_iter_}")

    # [B] Logistic Regression (lbfgs — fast on sparse high-dim data)
    print("\n  [B] Logistic Regression  (lbfgs, max_iter=300) ...")
    print("      Should finish in 1-2 minutes ...")
    t0 = time.time()
    lr = make_lr()
    lr.fit(X_tr, y_tr)
    lr_time = time.time() - t0
    print(f"      Done in {lr_time:.1f}s")

    # [C] LinearSVC
    print("\n  [C] LinearSVC  (calibrated, cv=3) ...")
    t0  = time.time()
    svm = make_svm()
    svm.fit(X_tr, y_tr)
    svm_time = time.time() - t0
    print(f"      Done in {svm_time:.1f}s")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 58)
    print("  EVALUATION ON HELD-OUT TEST SET")
    print("=" * 58)
    r_mlp = evaluate(mlp, X_te, y_te, label_names, "Deep MLP  (512->256->128)")
    r_lr  = evaluate(lr,  X_te, y_te, label_names, "Logistic Regression  (lbfgs)")
    r_svm = evaluate(svm, X_te, y_te, label_names, "LinearSVC  (calibrated)")
    results = [r_mlp, r_lr, r_svm]

    # ── Pick best ─────────────────────────────────────────────────────────────
    name_to_model = {
        r_mlp["model"]: mlp,
        r_lr["model"]:  lr,
        r_svm["model"]: svm,
    }
    best     = max(results, key=lambda r: r["f1_weighted"])
    best_mdl = name_to_model[best["model"]]
    print(f"\n  Best model : {best['model']}")
    print(f"  F1 = {best['f1_weighted']}  |  Accuracy = {best['accuracy']}")

    # ── Save ──────────────────────────────────────────────────────────────────
    print("\n  Saving artefacts ...")
    saves = {
        "emotion_model.pkl":    best_mdl,
        "feature_pipeline.pkl": feat_pipe,
        "label_encoder.pkl":    le,
        "mlp_model.pkl":        mlp,
        "lr_model.pkl":         lr,
        "svm_model.pkl":        svm,
    }
    for fname, obj in saves.items():
        with open(MODEL_DIR / fname, "wb") as f:
            pickle.dump(obj, f)
        print(f"    Saved {fname}")

    report = {
        "total_samples":        len(df),
        "train_samples":        len(X_tr_raw),
        "test_samples":         len(X_te_raw),
        "feature_dim":          X_tr.shape[1],
        "emotion_labels":       EMOTION_MAP,
        "emotion_distribution": df["emotion"].value_counts()
                                             .sort_index().to_dict(),
        "models":               results,
        "best_model":           best["model"],
        "best_f1":              best["f1_weighted"],
        "best_accuracy":        best["accuracy"],
        "training_time": {
            "mlp_seconds": round(mlp_time, 1),
            "lr_seconds":  round(lr_time,  1),
            "svm_seconds": round(svm_time, 1),
        },
    }
    with open(MODEL_DIR / "training_report.json", "w") as f:
        json.dump(report, f, indent=2, default=int)
    print("    Saved training_report.json")

    print("\n" + "=" * 58)
    print("  Training complete!")
    print("  Run:  python app.py")
    print("=" * 58)


# Windows-safe entry point
if __name__ == "__main__":
    main()