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

## Update 20 Dec 2026: ViT comparison and fine-tuning on own handwriting

### A. Hindi IIIT-HW-Dev test (unofficial HF copy, 12,869 words, one run each)
| Model | CER | WER |
|---|---|---|
| CRNN, Hindi only (Run1) | 0.0811 | 0.3047 |
| CRNN, synthetic + Hindi (Run3) | 0.0775 | 0.2965 |
| ViT-small (pretrained) + CTC, synthetic + Hindi | 0.0752 | 0.2991 |

CER and WER differences between CRNN Run3 and ViT are inside sampling noise (WER standard error about 0.004). H1 (ViT significantly better) is not supported on this test.

### B. Own handwriting, one writer, 35 test words (my_words), 16 dev words (dev_words)
Fine-tuned on own_train (88 words, augmentation), best epoch chosen on dev, tested once. 3 seeds, mean +- sd.
| Fine-tune words | CRNN CER / exact | ViT CER / exact |
|---|---|---|
| 0 | 0.543 / 5.7% | 0.335 / 40.0% |
| 11 | 0.272 +- 0.015 / 37.1% | 0.272 +- 0.021 / 34.3% |
| 22 | 0.246 +- 0.019 / 40.0% | 0.270 +- 0.013 / 38.1% |
| 44 | 0.252 +- 0.009 / 43.8% | 0.256 +- 0.016 / 39.0% |
| 88 | 0.242 +- 0.004 / 42.9% | 0.246 +- 0.029 / 43.8% |

CRNN start without synthetic pretraining (Hindi only), 88 words: CER 0.262 +- 0.011, exact 41.9%.
Wilson 95% interval: 14/35 = 26-56%; 2/35 = 2-19%.

### C. Caveats
- One writer, 35 test words, 16 dev words used for epoch selection.
- Preprocessing threshold (0.25) was tuned on the 35 test words with the CRNN (may favour CRNN).
- ViT is ImageNet-pretrained, CRNN is not: the comparison is architecture plus pretraining.
- 4 of 16 dev words appear in the Wikipedia word list used for synthetic data.
- ViT 11/22/44-word subsets were drawn in Colab file order, so they may differ from the CRNN subsets drawn on the Mac.
- Only one pretrained run per architecture; the +- covers fine-tuning seeds only.
