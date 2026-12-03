# Where does Tamil prosody get lost?

Measuring Tamil prosody in human speech vs FastSpeech2/VITS TTS, and a pilot transfer of human question intonation back into synthesis.
This is a selection task for the MeitY Prosody Modeling project (speech-to-speech translation for Indian languages).

**Report:** `report/report.pdf`

## Findings

1. **Tamil yes/no questions (with the clitic -ā) end no higher than statements.** Question minus statement ending pitch is −0.4, −0.1 and −0.7 semitones. The question word instead peaks 0.6–1.9 st higher and is longer. My English declarative questions rise by +7.2, +2.1 and +0.4 st.
2. **English FastSpeech2 (LJSpeech) loses the question cues I use:** a final rise, a raised overall pitch and a faster tempo. "?" reaches the model as a token but changes the ending pitch by ≤ 0.3 st.
3. **The IIT Madras Tamil FastSpeech2 front-end deletes "?"**, and every phrase ends with ".". So "வந்தா." and "வந்தா?" give bit-identical audio.
4. **The prosody transfer pilot did not work** (correlation with my contour 0.11 vs −0.01 before). The likely cause is time alignment; word-level alignment is the next step.

## Repository layout

```
recordings/          16 kHz mono WAVs (Tamil s1-s3, English en1-en3; 3 takes for statements/questions)
                     + wavesurfer word labels (.lab) for the 12 main Tamil files
figures/wavesurfer/  wavesurfer screenshots: pitch, power, waveform, word labels
analysis/            part1_analysis.py: pitch/energy/duration/pause analysis (parselmouth)
results/part1/       tables (CSV), plots, per-file contours
notebooks/           part2_tts_experiments.ipynb: ESPnet experiments 2a, 2b-1..5, Tamil extension (Colab)
results/part2/       figures and synthesised audio from the notebook
report/              report.pdf
```

## Reproduce

**Part 1** (Linux/WSL; on Windows 11, Smart App Control may block pip):

```bash
pip install praat-parselmouth numpy pandas matplotlib soundfile
python3 analysis/part1_analysis.py --wav-dir recordings --out results/part1
```

Expected output: pitch range 149–411 Hz (two-pass), and 74 octave jumps at 75–600 Hz vs 5 when tuned.

**Part 2:** open `notebooks/part2_tts_experiments.ipynb` in Google Colab. Upload `recordings/` and `results/part1/` (`settings.json` + `contours/`) under `/content/`, then run the cells top to bottom.

## Analysis choices

| Choice | Reason |
|---|---|
| Pitch range per speaker, two-pass (floor 0.75·Q1, ceiling 1.5·Q3) | Fewer octave errors (De Looze & Hirst, 2008) |
| Raw autocorrelation F0 | parselmouth bundles Praat 6.1; filtered AC needs ≥ 6.4 |
| Semitones re speaker median | Pitch perception is logarithmic; allows comparing speakers |
| Pauses = internal silences ≥ 250 ms | De Jong & Bosker (2013); shorter silences are mostly Tamil geminate closures |
| Word energy/duration over sounding frames only | Pauses inside word labels (no SIL label) do not distort them |
| Word contour shapes (rise/fall/hat/bucket + S/M/B range) | Inspired by AutoProsody (Thinakaran et al., 2025); not its exact classifier |

## Reproducibility notes (Python 3.13 / Colab, Dec 2026)

- `parallel_wavegan` needs `pip install --no-build-isolation` (its setup.py imports pip).
- `pyworld` needs `setuptools<81` (it imports `pkg_resources`).
- Patch `parallel_wavegan/layers/pqmf.py`: `scipy.signal.kaiser` → `scipy.signal.windows.kaiser`.
- `espnet_tts_frontend` provides the English `tacotron_cleaner`.
- The LJSpeech HiFi-GAN (`ljspeech_hifigan.v1`) hit Google Drive's download quota, so it was downloaded manually and loaded with `vocoder_file`.
- The Tamil FastSpeech2 weights come from Hugging Face (`smtiitm/Fastspeech2_HS`), because the GitHub repo's Git LFS budget was exhausted.
- The SSN Tamil parser's 32-bit `tamil_trans` binary is rebuilt from `tamil_trans.c` (otherwise words missing from the dictionary are silently dropped).
- wavesurfer 1.8.8p5 was run under WSL (Ubuntu 24.04), because Windows 11 Smart App Control blocks its unsigned Snack library.

The notebook's setup cell applies all of these.

## Models

- `kan-bayashi/ljspeech_fastspeech2`, `kan-bayashi/ljspeech_vits` (ESPnet)
- `parallel_wavegan` `ljspeech_hifigan.v1`
- IIT Madras `Fastspeech2_HS`, Tamil female + Dravidian HiFi-GAN (Speech Technology Consortium, MeitY/Bhashini; CC BY 4.0)
