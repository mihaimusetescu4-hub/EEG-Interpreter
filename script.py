import tkinter as tk
from tkinter import filedialog, scrolledtext
import mne
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

def analyze_edf(edf_path, output_widget, plot_container):
    epoch_len_s = 30.0
    fmin, fmax = 0.5, 45.0

    output_widget.delete(1.0, tk.END)
    for child in plot_container.winfo_children():
        child.destroy()

    output_widget.insert(tk.END, f"Processing {edf_path}\n")

    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    nyq = raw.info["sfreq"] / 2.0
    hfreq = min(fmax, nyq - 0.5) if nyq > 1.0 else fmax

    raw.filter(fmin, hfreq, fir_design="firwin", verbose=False)

    picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
    if len(picks) == 0:
        output_widget.insert(tk.END, "No EEG channels found.\n")
        return
    raw.pick(picks)

    epochs = mne.make_fixed_length_epochs(raw, duration=epoch_len_s, preload=True, verbose=False)
    psd = epochs.compute_psd(fmin=fmin, fmax=hfreq, verbose=False)
    freqs = psd.freqs
    psd_vals = psd.get_data()

    if psd_vals.size == 0 or freqs.size == 0:
        output_widget.insert(tk.END, "Empty PSD (check fmin/fmax vs sampling rate).\n")
        return

    total_power = psd_vals.sum(axis=2, keepdims=True) + 1e-12

    rel_delta = psd_vals[:, :, (freqs >= 0.5) & (freqs <= 4)].sum(axis=2) / total_power[:, :, 0]
    rel_theta = psd_vals[:, :, (freqs >= 4)   & (freqs <= 8)].sum(axis=2) / total_power[:, :, 0]
    rel_alpha = psd_vals[:, :, (freqs >= 8)   & (freqs <= 13)].sum(axis=2) / total_power[:, :, 0]
    rel_beta  = psd_vals[:, :, (freqs >= 13)  & (freqs <= 30)].sum(axis=2) / total_power[:, :, 0]
    rel_gamma = psd_vals[:, :, (freqs >= 30)  & (freqs <= 45)].sum(axis=2) / total_power[:, :, 0]

    features = np.column_stack([
        rel_delta.mean(axis=1),
        rel_theta.mean(axis=1),
        rel_alpha.mean(axis=1),
        rel_beta.mean(axis=1),
        rel_gamma.mean(axis=1),
    ])

    import predictor
    preds = predictor.predict_sleep_stages(features)
    preds = np.asarray(preds, dtype=int)

    label_map = {0: "AWAKE", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}

    def majority_smooth(arr, k=5):
        k = max(1, int(k) | 1)
        half = k // 2
        out = np.empty_like(arr)
        n = len(arr)
        for i in range(n):
            s = max(0, i - half); e = min(n, i + half + 1)
            window = arr[s:e]
            vals, counts = np.unique(window, return_counts=True)
            out[i] = vals[np.argmax(counts)]
        return out

    def enforce_min_run(y, stage, minlen):
        y = y.copy()
        n = len(y)
        i = 0
        while i < n:
            if y[i] != stage:
                i += 1
                continue
            j = i
            while j < n and y[j] == stage:
                j += 1
            run_len = j - i
            if 0 < run_len < minlen:
                left = y[i - 1] if i > 0 else None
                right = y[j] if j < n else None
                fill = right if right is not None else left
                if fill is not None:
                    y[i:j] = fill
            i = j
        return y

    preds_sm = majority_smooth(preds, k=5)
    preds_sm = enforce_min_run(preds_sm, stage=4, minlen=2) 
    preds_sm = enforce_min_run(preds_sm, stage=3, minlen=2)

    for i, p in enumerate(preds_sm):
        output_widget.insert(tk.END, f"Epoch {i+1}: {label_map[int(p)]}\n")

    total_ep = len(preds_sm)
    awake_count = int(np.sum(preds_sm == 0))
    sleep_count = total_ep - awake_count

    output_widget.insert(tk.END, "\nSummary (model, smoothed):\n")
    output_widget.insert(tk.END, f"AWAKE epochs: {awake_count} ({awake_count/total_ep*100:.1f}%)\n")
    output_widget.insert(tk.END, f"SLEEP  epochs: {sleep_count} ({sleep_count/total_ep*100:.1f}%)\n")

    output_widget.insert(tk.END, "Stage distribution:\n")
    for k in [0, 1, 2, 3, 4]:
        v = int(np.sum(preds_sm == k))
        pct = (v / total_ep * 100) if total_ep else 0.0
        output_widget.insert(tk.END, f"- {label_map[k]}: {v} ({pct:.1f}%)\n")

    x = np.arange(total_ep) * (epoch_len_s / 3600.0)

    fig = Figure(figsize=(8, 3), dpi=100)
    ax = fig.add_subplot(111)
    ax.step(x, preds_sm, where="mid")
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Stage")
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_yticklabels(["AWAKE", "N1", "N2", "N3", "REM"])
    ax.set_ylim(-0.5, 4.5)
    ax.invert_yaxis()
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.set_title("Hypnogram (smoothed)")

    canvas = FigureCanvasTkAgg(fig, master=plot_container)
    canvas.draw()
    canvas.get_tk_widget().pack(fill="both", expand=True)

def select_file_and_run():
    file_path = filedialog.askopenfilename(filetypes=[("EDF files", "*.edf")])
    if file_path:
        analyze_edf(file_path, output_text, plot_frame)

root = tk.Tk()
root.title("EEG Sleep/Awake Detector")
root.geometry("900x700")

select_btn = tk.Button(root, text="Select EDF File", command=select_file_and_run)
select_btn.pack(pady=10)

output_text = scrolledtext.ScrolledText(root, width=100, height=20)
output_text.pack(padx=10, pady=10, fill="x")

plot_frame = tk.Frame(root)
plot_frame.pack(padx=10, pady=10, fill="both", expand=True)

root.mainloop()