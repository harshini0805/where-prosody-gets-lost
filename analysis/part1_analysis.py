#!/usr/bin/env python3
"""
Part 1 prosody analysis: pitch (F0), energy (intensity), duration and pauses.

Usage
-----
    python part1_analysis.py --wav-dir recordings --out results

File naming (one speaker per run):
    s1_statement_t1.wav   s1_question_t2.wav   s1_emph_w2_t1.wav
    s1_neutral_t1.wav     s1_happy_t3.wav      en2_question_t1.wav   kn1_question_t1.wav (Kannada)
    <sentence>_<condition>[_w<focused word>]_t<take>.wav

Word boundaries (optional, same stem as the WAV, in the same folder):
    s1_statement_t1.txt   Audacity label export: start<TAB>end<TAB>label
    s1_statement_t1.lab   wavesurfer label file: "start end label" or "end label"

Outputs (in --out):
    summary_per_file.csv      required table: mean F0, F0 range (max-min), mean energy,
                              duration, pauses, plus diagnostic columns
    summary_per_condition.csv mean and SD across takes
    words.csv                 per-word F0 / energy / duration / contour shape
    focus_pfc.csv             on-focus raising and post-focus compression (emphasis files)
    emotion_keywords.csv      where the emotion change sits in the sentence
    question_cues.csv         terminal F0 rise, question minus statement (Tamil and English)
    settings.json             pitch floor/ceiling chosen and how
    contours/<stem>.csv       time, F0 (Hz), F0 (st), intensity (dB): used by the Part 2 notebook
    plots/                    per-file contours and comparison overlays
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import parselmouth

# A pause = internal silence >= 250 ms (De Jong & Bosker, 2013, silent-pause threshold).
# Shorter silences (80-250 ms) are mostly stop closures, e.g. Tamil geminates (kk, tt, cc),
# so they are reported separately, not counted as pauses.
# AutoProsody's long-break band (>= 290 ms; Thinakaran et al., 2025) is also reported.
PAUSE_MIN_S = 0.250
SILENCE_MIN_S = 0.080
PAUSE_LONG_S = 0.290
SILENCE_DB_BELOW_MAX = 25.0   # frame is "silent" if intensity < (max - 25 dB)
OCTAVE_JUMP_ST = 9.0          # consecutive-frame jump treated as a likely octave error
TIME_STEP = 0.01              # 10 ms frames for pitch and intensity

NAME_RE = re.compile(
    r"^(?P<sent>(?:s|en|kn)\d+)_(?P<cond>[a-z]+)(?:_w(?P<focus>\d+))?(?:_t(?P<take>\d+))?$"
)


# ----------------------------------------------------------------------------- helpers
@dataclass
class Recording:
    path: Path
    stem: str
    sentence: str
    condition: str
    focus: int | None
    take: int
    language: str

    @property
    def condition_id(self) -> str:
        f = f"_w{self.focus}" if self.focus else ""
        return f"{self.sentence}_{self.condition}{f}"


def parse_name(path: Path) -> Recording | None:
    m = NAME_RE.match(path.stem)
    if not m:
        return None
    sent = m["sent"]
    return Recording(path, path.stem, sent, m["cond"],
                     int(m["focus"]) if m["focus"] else None,
                     int(m["take"]) if m["take"] else 1,
                     {"en": "english", "kn": "kannada"}.get(sent[:2], "tamil"))


def read_labels(wav: Path) -> list[tuple[float, float, str]] | None:
    """Read Audacity (.txt) or wavesurfer (.lab) word labels; returns [(start, end, word)]."""
    for ext in (".txt", ".lab"):
        p = wav.with_suffix(ext)
        if not p.exists():
            continue
        rows, prev_end = [], 0.0
        for line in p.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split(None, 2)
            if not parts or line.startswith(("\\", "#")):
                continue  # Audacity spectral-selection lines start with '\'
            try:
                if len(parts) == 3 and _is_float(parts[1]):
                    s, e, w = float(parts[0]), float(parts[1]), parts[2]
                elif len(parts) >= 2:          # xwaves style: "end label"
                    s, e, w = prev_end, float(parts[0]), parts[-1]
                else:
                    continue
            except ValueError:
                continue
            prev_end = e
            if w.strip().lower() in {"sil", "#", "pau", "sp", ""}:
                continue
            rows.append((s, e, w.strip()))
        return rows or None
    return None


def _is_float(x: str) -> bool:
    try:
        float(x)
        return True
    except ValueError:
        return False


def to_st(f0: np.ndarray, ref: float) -> np.ndarray:
    """Semitones relative to ref: 12 * log2(f / ref)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return 12.0 * np.log2(f0 / ref)


def extract(snd: parselmouth.Sound, floor: float, ceiling: float):
    """Raw-autocorrelation F0 (Boersma 1993) and intensity on a shared 10 ms grid."""
    pitch = snd.to_pitch_ac(time_step=TIME_STEP, pitch_floor=floor, pitch_ceiling=ceiling)
    t = pitch.xs()
    f0 = pitch.selected_array["frequency"].astype(float)
    f0[f0 == 0] = np.nan                      # 0 = unvoiced, not a measurement
    inten = snd.to_intensity(minimum_pitch=floor, time_step=TIME_STEP)
    db = np.interp(t, inten.xs(), inten.values[0], left=np.nan, right=np.nan)
    return t, f0, db


def speech_span(t, db):
    """First and last non-silent frame (excludes leading/trailing silence)."""
    thr = np.nanmax(db) - SILENCE_DB_BELOW_MAX
    loud = np.where(db >= thr)[0]
    if len(loud) == 0:
        return t[0], t[-1], thr
    return t[loud[0]], t[loud[-1]], thr


def find_pauses(t, db, start, end, thr, min_s=PAUSE_MIN_S):
    """Internal silent stretches >= min_s between start and end."""
    inside = (t >= start) & (t <= end)
    silent = (db < thr) & inside
    pauses, i = [], 0
    while i < len(t):
        if silent[i]:
            j = i
            while j + 1 < len(t) and silent[j + 1]:
                j += 1
            dur = (j - i + 1) * TIME_STEP
            if dur >= min_s:
                pauses.append((t[i], t[j], dur))
            i = j + 1
        else:
            i += 1
    return pauses


def mean_db_power(db):
    """Power-domain mean of dB values: 10*log10(mean(10^(dB/10)))."""
    db = db[np.isfinite(db)]
    return float(10 * np.log10(np.mean(10 ** (db / 10)))) if len(db) else np.nan


def count_octave_jumps(f0):
    v = f0.copy()
    jumps = 0
    prev = np.nan
    for x in v:
        if np.isfinite(x):
            if np.isfinite(prev) and abs(12 * np.log2(x / prev)) > OCTAVE_JUMP_ST:
                jumps += 1
            prev = x
        else:
            prev = np.nan        # only compare consecutive voiced frames
    return jumps


def contour_shape(tw, fw):
    """
    AutoProsody-inspired descriptive shape of one word's F0 contour (not their exact classifier).
    Fit a 3rd-order polynomial to the voiced frames, then classify the fitted curve.
    Range classes as in AutoProsody: flat < 10 Hz, S 10-60, M 60-100, B > 100 Hz.
    """
    ok = np.isfinite(fw)
    if ok.sum() < 5:
        return "unvoiced", np.nan
    x = (tw[ok] - tw[ok][0]) / max(tw[ok][-1] - tw[ok][0], 1e-6)
    deg = 3 if ok.sum() >= 8 else 2
    coef = np.polyfit(x, fw[ok], deg)
    xs = np.linspace(0, 1, 50)
    y = np.polyval(coef, xs)
    rng = float(y.max() - y.min())
    if rng < 10:
        return "flat", rng
    size = "S" if rng < 60 else ("M" if rng <= 100 else "B")
    imax, imin = int(np.argmax(y)), int(np.argmin(y))
    interior = lambda i: 7 <= i <= 42                       # not within ~15% of the edges
    if interior(imax) and y[imax] - max(y[0], y[-1]) > 0.3 * rng:
        shape = "hat (rise-fall)"
    elif interior(imin) and min(y[0], y[-1]) - y[imin] > 0.3 * rng:
        shape = "bucket (fall-rise)"
    else:
        shape = "rise" if y[-1] > y[0] else "fall"
    return f"{size}-{shape}", rng


# ----------------------------------------------------------------------------- main analysis
def choose_pitch_range(recs, floor_arg, ceil_arg):
    """Two-pass range (De Looze & Hirst 2008): floor = 0.75*q25, ceiling = 1.5*q75."""
    if floor_arg and ceil_arg:
        return floor_arg, ceil_arg, {"method": "user-specified"}
    vals = []
    for r in recs:
        snd = parselmouth.Sound(str(r.path))
        _, f0, _ = extract(snd, 75, 600)
        vals.append(f0[np.isfinite(f0)])
    allv = np.concatenate(vals)
    q25, q75 = np.percentile(allv, [25, 75])
    floor, ceil = round(0.75 * q25), round(1.5 * q75)
    return floor, ceil, {"method": "two-pass (De Looze & Hirst 2008)",
                         "first_pass_range_hz": [75, 600],
                         "q25_hz": round(float(q25), 1), "q75_hz": round(float(q75), 1)}


def analyse(wav_dir: Path, out: Path, floor_arg=None, ceil_arg=None, main_take=1):
    out.mkdir(parents=True, exist_ok=True)
    (out / "contours").mkdir(exist_ok=True)
    (out / "plots").mkdir(exist_ok=True)

    recs, skipped = [], []
    for p in sorted(wav_dir.glob("*.wav")):
        r = parse_name(p)
        (recs if r else skipped).append(r or p.name)
    if not recs:
        raise SystemExit(f"No correctly named WAV files in {wav_dir}")
    if skipped:
        print("Skipped (name not recognised):", ", ".join(skipped))

    floor, ceil, how = choose_pitch_range(recs, floor_arg, ceil_arg)
    print(f"Pitch range: {floor}-{ceil} Hz ({how['method']})")

    # speaker reference for semitones: median voiced F0 over all files
    data, all_f0 = {}, []
    for r in recs:
        snd = parselmouth.Sound(str(r.path))
        if snd.sampling_frequency != 16000 or snd.n_channels != 1:
            print(f"  note: {r.stem} is {snd.sampling_frequency:.0f} Hz, {snd.n_channels} ch (task asks 16 kHz mono)")
        t, f0, db = extract(snd, floor, ceil)
        _, f0_default, _ = extract(snd, 75, 600)
        data[r.stem] = (r, snd, t, f0, db, f0_default)
        all_f0.append(f0[np.isfinite(f0)])
    ref = float(np.median(np.concatenate(all_f0)))

    file_rows, word_rows = [], []
    for stem, (r, snd, t, f0, db, f0_def) in data.items():
        st = to_st(f0, ref)
        s0, s1, thr = speech_span(t, db)
        pauses = find_pauses(t, db, s0, s1, thr)
        short_sil = find_pauses(t, db, s0, s1, thr, SILENCE_MIN_S)
        span = (t >= s0) & (t <= s1)
        v = f0[span & np.isfinite(f0)]
        file_rows.append({
            "file": stem, "sentence": r.sentence, "condition": r.condition_id, "take": r.take,
            "language": r.language,
            "mean_F0_Hz": np.mean(v), "F0_range_maxmin_Hz": np.max(v) - np.min(v),
            "F0_min_Hz": np.min(v), "F0_max_Hz": np.max(v),
            "F0_range_p5_p95_Hz": np.subtract(*np.percentile(v, [95, 5])),
            "F0_range_st": 12 * np.log2(np.max(v) / np.min(v)),
            "mean_energy_dB": np.nanmean(db[span]),              # mean of dB values
            "mean_energy_dB_power": mean_db_power(db[span]),     # power-domain mean
            "total_duration_s": snd.duration,
            "speech_duration_s": s1 - s0,
            "n_pauses": len(pauses),
            "n_pauses_long_290ms": sum(p[2] >= PAUSE_LONG_S for p in pauses),
            "n_silences_80ms": len(short_sil),
            "pause_total_s": sum(p[2] for p in pauses),
            "voiced_pct": 100 * np.isfinite(f0[span]).mean(),
            "octave_jumps_tuned": count_octave_jumps(f0),
            "octave_jumps_default_75_600": count_octave_jumps(f0_def),
        })
        pd.DataFrame({"time_s": t, "F0_Hz": f0, "F0_st": st, "intensity_dB": db}).to_csv(
            out / "contours" / f"{stem}.csv", index=False)

        labels = read_labels(r.path)
        if labels:
            utt_db = np.nanmean(db[span])
            for i, (ws, we, w) in enumerate(labels, 1):
                m = (t >= ws) & (t <= we)
                # sounding frames only: a pause absorbed into a word label (no SIL label)
                # must not lower its energy or inflate its duration
                snd_m = m & (db >= thr)
                fw = f0[m]
                shape, rng = contour_shape(t[m], fw)
                vw = fw[np.isfinite(fw)]
                word_rows.append({
                    "file": stem, "condition": r.condition_id, "take": r.take,
                    "word_idx": i, "word": w, "start_s": ws, "end_s": we, "label_duration_s": we - ws,
                    "duration_s": snd_m.sum() * TIME_STEP,          # sounding duration
                    "mean_F0_Hz": np.mean(vw) if len(vw) else np.nan,
                    "peak_F0_Hz": np.max(vw) if len(vw) else np.nan,
                    "mean_st": np.nanmean(to_st(vw, ref)) if len(vw) else np.nan,
                    "peak_st": np.nanmax(to_st(vw, ref)) if len(vw) else np.nan,
                    "range_st": 12 * np.log2(vw.max() / vw.min()) if len(vw) > 1 else np.nan,
                    "mean_dB": np.nanmean(db[snd_m]), "rel_dB": np.nanmean(db[snd_m]) - utt_db,
                    "shape": shape, "fitted_range_Hz": rng,
                    "voiced_pct": 100 * np.isfinite(fw).mean() if len(fw) else np.nan,
                })
        plot_file(stem, t, f0, db, labels, out / "plots" / f"{stem}.png", floor, ceil)

    files = pd.DataFrame(file_rows)
    files.round(3).to_csv(out / "summary_per_file.csv", index=False)
    words = pd.DataFrame(word_rows)
    if len(words):
        words.round(3).to_csv(out / "words.csv", index=False)

    # mean +/- SD across takes
    num = files.select_dtypes("number").columns.drop("take")
    agg = files.groupby("condition")[num].agg(["mean", "std", "count"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.round(3).to_csv(out / "summary_per_condition.csv")

    main = files[files["take"] == main_take]
    question_cues(data, ref, out)
    if len(words):
        w_main = words[words["take"] == main_take]
        focus_pfc(w_main, out)
        emotion_keywords(w_main, out)
        overlays(data, words, ref, main_take, out)

    json.dump({"pitch_floor_Hz": floor, "pitch_ceiling_Hz": ceil, **how,
               "semitone_reference_Hz": round(ref, 1),
               "pitch_method": "raw autocorrelation (parselmouth bundles Praat 6.1; filtered AC needs Praat >= 6.4)",
               "time_step_s": TIME_STEP, "pause_min_s": PAUSE_MIN_S,
               "pause_rule": "internal silence >= 250 ms (De Jong & Bosker 2013); 80-250 ms silences reported separately (stop closures)",
               "silence_threshold": f"max intensity - {SILENCE_DB_BELOW_MAX} dB",
               "main_take": main_take},
              open(out / "settings.json", "w"), indent=2)

    cols = ["file", "mean_F0_Hz", "F0_range_maxmin_Hz", "mean_energy_dB",
            "speech_duration_s", "total_duration_s", "n_pauses"]
    print("\nRequired table (main take):")
    print(main[cols].round(2).to_string(index=False))
    print(f"\nOctave jumps, default 75-600 Hz: {int(files.octave_jumps_default_75_600.sum())}"
          f"  vs tuned {floor}-{ceil} Hz: {int(files.octave_jumps_tuned.sum())}")
    print(f"Results written to {out}/")


# ----------------------------------------------------------------------------- comparisons
def question_cues(data, ref, out):
    """Terminal F0: mean st over the last 25% of voiced frames, and terminal slope (st/s)."""
    rows = []
    for stem, (r, snd, t, f0, db, _) in data.items():
        if r.condition not in ("statement", "question"):
            continue
        ok = np.isfinite(f0)
        tv, sv = t[ok], to_st(f0[ok], ref)
        k = max(int(0.25 * len(sv)), 3)
        slope = np.polyfit(tv[-k:], sv[-k:], 1)[0] if len(sv) >= 3 else np.nan
        rows.append({"sentence": r.sentence, "language": r.language, "condition": r.condition,
                     "take": r.take, "terminal_st": np.mean(sv[-k:]),
                     "terminal_slope_st_per_s": slope, "utterance_mean_st": np.mean(sv)})
    if not rows:
        return
    q = pd.DataFrame(rows)
    piv = q.groupby(["language", "sentence", "condition"])[
        ["terminal_st", "terminal_slope_st_per_s"]].agg(["mean", "std"]).round(2)
    piv.to_csv(out / "question_cues.csv")
    # question minus statement, per sentence
    m = q.groupby(["language", "sentence", "condition"])["terminal_st"].mean().unstack()
    if {"question", "statement"} <= set(m.columns):
        m["question_minus_statement_st"] = m["question"] - m["statement"]
        m.round(2).to_csv(out / "question_minus_statement.csv")


def focus_pfc(w, out):
    """On-focus raising and post-focus compression relative to a baseline rendition of S1."""
    base_cond = next((c for c in ("s1_neutral", "s1_statement") if c in set(w.condition)), None)
    if base_cond is None:
        return
    base = w[w.condition == base_cond].set_index("word_idx")
    rows = []
    for cond, g in w[w.condition.str.contains("_emph_w")].groupby("condition"):
        fidx = int(re.search(r"_w(\d+)", cond).group(1))
        g = g.set_index("word_idx")
        for i in g.index.intersection(base.index):
            region = "on-focus" if i == fidx else ("post-focus" if i > fidx else "pre-focus")
            rows.append({"condition": cond, "focus_word": fidx, "word_idx": i,
                         "word": g.at[i, "word"], "region": region,
                         "d_peak_st": g.at[i, "peak_st"] - base.at[i, "peak_st"],
                         "d_range_st": g.at[i, "range_st"] - base.at[i, "range_st"],
                         "d_dB": g.at[i, "mean_dB"] - base.at[i, "mean_dB"],
                         "duration_ratio": g.at[i, "duration_s"] / base.at[i, "duration_s"]})
    if rows:
        df = pd.DataFrame(rows).round(3)
        df.to_csv(out / "focus_pfc.csv", index=False)
        df.groupby(["condition", "region"])[["d_peak_st", "d_range_st", "d_dB", "duration_ratio"]] \
          .mean().round(2).to_csv(out / "focus_pfc_by_region.csv")


def emotion_keywords(w, out):
    """Per-word change from neutral; share of the total change carried by the top word."""
    if "s1_neutral" not in set(w.condition):
        return
    base = w[w.condition == "s1_neutral"].set_index("word_idx")
    rows = []
    for emo in ("s1_happy", "s1_angry"):
        g = w[w.condition == emo].set_index("word_idx")
        if g.empty:
            continue
        idx = g.index.intersection(base.index)
        d_st = (g.loc[idx, "mean_st"] - base.loc[idx, "mean_st"])
        d_db = (g.loc[idx, "rel_dB"] - base.loc[idx, "rel_dB"])
        share = d_st.abs() / d_st.abs().sum()
        for i in idx:
            rows.append({"emotion": emo, "word_idx": i, "word": g.at[i, "word"],
                         "d_mean_st": d_st[i], "d_rel_dB": d_db[i],
                         "share_of_F0_change": share[i],
                         "shape_neutral": base.at[i, "shape"], "shape_emotion": g.at[i, "shape"]})
    if rows:
        pd.DataFrame(rows).round(3).to_csv(out / "emotion_keywords.csv", index=False)


# ----------------------------------------------------------------------------- plots
def plot_file(stem, t, f0, db, labels, path, floor, ceil):
    fig, ax = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True,
                           gridspec_kw={"height_ratios": [3, 2]})
    ax[0].plot(t, f0, ".", ms=3, color="#0b6e69")
    ax[0].set_ylabel("F0 (Hz)")
    ax[0].set_ylim(floor * 0.9, ceil * 1.05)
    ax[1].plot(t, db, color="#b45309", lw=1)
    ax[1].set_ylabel("Intensity (dB)")
    ax[1].set_xlabel("Time (s)")
    if labels:
        for s, e, w in labels:
            for a in ax:
                a.axvline(s, color="0.75", lw=0.7)
                a.axvline(e, color="0.75", lw=0.7)
            ax[0].text((s + e) / 2, ceil, w, ha="center", va="top", fontsize=8)
    ax[0].set_title(stem, fontsize=10)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def word_normalised(t, st, labels):
    """Map each word onto [i, i+1] so renditions with different timing line up word by word."""
    xs, ys = [], []
    for i, (s, e, _) in enumerate(labels):
        m = (t >= s) & (t <= e)
        xs.append(i + (t[m] - s) / max(e - s, 1e-6))
        ys.append(st[m])
        xs.append([np.nan]); ys.append([np.nan])
    return np.concatenate(xs), np.concatenate(ys)


def overlays(data, words, ref, take, out):
    emph = sorted({r.condition_id for r, *_ in data.values() if "_emph_w" in r.condition_id})
    groups = {
        "S1 emphasis": ["s1_statement"] + emph,
        "S1 emotion": ["s1_neutral", "s1_happy", "s1_angry"],
    }
    for s in ("s1", "s2", "s3"):
        groups[f"{s.upper()} statement vs question"] = [f"{s}_statement", f"{s}_question"]
    by_cond = {r.condition_id: (stem, r) for stem, (r, *_rest) in data.items() if r.take == take}
    for title, conds in groups.items():
        present = [c for c in conds if c in by_cond]
        if len(present) < 2:
            continue
        fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
        ticks = None
        for c in present:
            stem, r = by_cond[c]
            _, _, t, f0, db, _ = data[stem]
            labels = read_labels(r.path)
            st = to_st(f0, ref)
            if labels:
                x, y = word_normalised(t, st, labels)
                _, yd = word_normalised(t, db, labels)
                ticks = [w for *_x, w in labels]
            else:
                x, y, yd = t, st, db
            ax[0].plot(x, y, ".-", ms=2, lw=0.8, label=c)
            ax[1].plot(x, yd, lw=0.9, label=c)
        ax[0].set_ylabel(f"F0 (st re {ref:.0f} Hz)")
        ax[1].set_ylabel("Intensity (dB)")
        if ticks:
            ax[1].set_xticks(np.arange(len(ticks)) + 0.5)
            ax[1].set_xticklabels(ticks)
            for a in ax:
                for i in range(len(ticks) + 1):
                    a.axvline(i, color="0.85", lw=0.6)
            ax[1].set_xlabel("Word (time normalised within each word)")
        else:
            ax[1].set_xlabel("Time (s)")
        ax[0].legend(fontsize=8, frameon=False)
        ax[0].set_title(title, fontsize=10)
        for a in ax:
            a.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / "plots" / f"overlay_{title.replace(' ', '_')}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wav-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--floor", type=float, help="pitch floor (Hz); default: two-pass")
    ap.add_argument("--ceiling", type=float, help="pitch ceiling (Hz); default: two-pass")
    ap.add_argument("--main-take", type=int, default=1)
    a = ap.parse_args()
    analyse(a.wav_dir, a.out, a.floor, a.ceiling, a.main_take)
