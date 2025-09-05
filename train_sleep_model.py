import glob
import numpy as np
import pandas as pd
import mne
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from xgboost import XGBClassifier
import joblib
from sklearn.utils.class_weight import compute_class_weight

EPOCH_LEN = 30.0
FMIN, FMAX = 0.5, 45.0
BANDS = {
    "Delta": (0.5, 4),
    "Theta": (4, 8),
    "Alpha": (8, 13),
    "Beta":  (13, 30),
    "Gamma": (30, 45),
}

NUM_CLASSES = 5

psg_files = sorted(glob.glob("DATA_BASE/Complex/sleep-cassette/*-PSG.edf"))
hyp_files = sorted(glob.glob("DATA_BASE/Complex/sleep-cassette/*-Hypnogram.edf"))
print("PSG files:", psg_files)
print("Hypnogram files:", hyp_files)

X_all, y_all = [], []

for psg, hyp in zip(psg_files, hyp_files):
    raw = mne.io.read_raw_edf(psg, preload=True, verbose=False)
    raw.filter(FMIN, FMAX, fir_design="firwin", verbose=False)
    raw.pick(picks="eeg", exclude="bads")

    ann = mne.read_annotations(hyp)
    raw.set_annotations(ann, emit_warning=False)

    print(f"Procesare fișier: {psg} și {hyp}")
    
    events, event_id = mne.events_from_annotations(
        raw,
        event_id = {
        "Sleep stage W": 0,
        "Sleep stage 1": 1, "Sleep stage N1": 1,
        "Sleep stage 2": 2, "Sleep stage N2": 2,
        "Sleep stage 3": 3, "Sleep stage N3": 3, "Sleep stage 4": 3,
        "Sleep stage R": 4,
    },
        verbose=False
    )

    if not events.size:
        continue

    epochs = mne.make_fixed_length_epochs(raw, duration=EPOCH_LEN, preload=True, verbose=False)
    labels = []
    for i, event in enumerate(epochs.events):
        start = event[0] / raw.info["sfreq"]
        stop = start + EPOCH_LEN
        labs = []
        for desc, onset, dur in zip(raw.annotations.description, raw.annotations.onset, raw.annotations.duration):
            if onset < stop and onset + dur > start:
                labs.append(desc)
        if not labs:
            labels.append(None)
        else:
            labs = [l for l in labs if l in event_id]
            if not labs:
                labels.append(None)
            else:
                labels.append(event_id[max(set(labs), key=labs.count)])

    good = [i for i, lbl in enumerate(labels) if lbl is not None]
    if not good:
        continue

    epoc = epochs[good]
    y = np.array([labels[i] for i in good], dtype=int)

    psd = epoc.compute_psd(fmin=FMIN, fmax=FMAX, verbose=False)
    freqs = psd.freqs
    pv = psd.get_data()
    total = pv.sum(axis=2, keepdims=True) + 1e-12

    feats = []
    for name, (lo, hi) in BANDS.items():
        idx = (freqs >= lo) & (freqs <= hi)
        feats.append((pv[:,:,idx].sum(axis=2) / total[:,:,0]).mean(axis=1))
    X = np.stack(feats, axis=1)

    X_all.append(X)
    y_all.append(y)

X = np.vstack(X_all)
y = np.concatenate(y_all)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)
######## for balancing the dataset
classes = np.unique(y_train)
class_weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
cw = dict(zip(classes, class_weights))
w_train = np.array([cw[c] for c in y_train])
#######
model = XGBClassifier(
    n_estimators=200, max_depth=6, learning_rate=0.05,
    objective="multi:softprob", num_class=NUM_CLASSES, n_jobs=-1, random_state=42
)
model.fit(X_train_s, y_train, sample_weight=w_train)

y_pred = model.predict(X_test_s)
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nReport:\n", classification_report(y_test, y_pred, digits=3))

joblib.dump(model, "sleep_xgb_real_labels.pkl")
joblib.dump(scaler, "scaler_real.pkl")
print("Model salvat.")
