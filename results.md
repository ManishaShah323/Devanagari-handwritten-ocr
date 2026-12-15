# Results log (2026-12-15)

## Hindi IIIT-HW-Dev test split (unofficial HF copy)
| Model | CER | WER |
|---|---|---|
| Run1: CRNN, Hindi only | 0.0811 | 0.3047 |
| Run2: CRNN, synthetic pretrain (5 ep) + Hindi | 0.0854 | 0.3239 |

## Own Nepali handwriting (35 word images, one writer)
Default preprocessing: --thr 0.35, auto thickening, pad 0.2.
Tuned preprocessing: --thr 0.25 --thick 0 --pad=-1 (no auto-crop).
| Model | Default CER / exact | Tuned CER / exact |
|---|---|---|
| Run1 (Hindi only) | 1.024 / 0.029 | 0.750 / 0.000 |
| Run2 (+ synthetic) | 0.780 / 0.029 | 0.372 / 0.314 |
| Synthetic only (4-word pilot) | 1.267 / 0.000 | - |

Caveats: preprocessing was tuned on these same 35 images (optimistic);
single writer; small sample; 2 duplicate words (prashna, shikshak).

## Tesseract comparison (own handwriting, 35 word images, psm 8, lang nep)

| Input | CER | Exact |
|---|---|---|
| Raw grayscale | 1.067 | 0/35 |
| Cleaned (red channel, stretch, thr 0.25) | 0.713 | 1/35 |

Caveats: cleaning threshold was chosen on the same 35 images; many Tesseract outputs have a trailing "." or "।" that counts as an error; single writer, small sample.
