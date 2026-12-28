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

## Update 26 Dec 2026: confidence as prediction control, and app v3

### D. Confidence of the fine-tuned CRNN (one model, seed 0, greedy text, confidence = probability of the best beam)
Rule: answer only when confidence >= threshold. The threshold (0.7) was chosen on the 16 dev words, then reported on the 35 test words.
| Threshold | Test: answered | Test: accuracy on answered | Test: CER on answered | Dev: answered | Dev: accuracy on answered |
|---|---|---|---|---|---|
| 0.0 (answer all) | 35 of 35 | 42.9% | 0.250 | 16 of 16 | 50.0% |
| 0.5 | 23 of 35 | 56.5% | 0.110 | 12 of 16 | 50.0% |
| 0.6 | 19 of 35 | 68.4% | 0.071 | 10 of 16 | 60.0% |
| 0.7 | 16 of 35 | 75.0% | 0.056 | 9 of 16 | 66.7% |
| 0.8 | 13 of 35 | 76.9% | 0.057 | 9 of 16 | 66.7% |

AUROC of confidence for correct vs wrong words: 0.83 on test (approximate 95% interval 0.68 to 0.98), 0.72 on dev.
Reading: low-confidence rejection raises accuracy on the answered words, at the cost of skipping about half of them. Confidence is informative but not reliable: three wrong test words had confidence above 0.9 (बुबा->बुवा 0.99, दाल->छाल 0.96, पैसा->पैमा 0.92).

Caveats:
- 35 test words and 16 dev words, one writer; the table describes behaviour and does not give precise gains.
- Label issues to settle before final numbers: "हो।" carries a danda that the model may not output; बुबा/बुवा are both accepted spellings; the dev labels मोटो and बत्ती were not confirmed against the images.
- Confidence is not calibrated.

### E. App v3
Added: line mode that splits a line into words at white gaps (segment.py), per-word confidence with uncertain words marked [word?], editable text output, comparison of all models and Tesseract on the same image. Uploaded images are not stored.
Word splitting test: on 5 handwritten sentence images the splitting gave 4, 3, 3, 3 and 3 words, which is correct for each, at gap setting 0.7. In 104 single-word images, 86 were left whole at 0.7 (so single-word mode should be used for single words). One photo in the live app needed gap 1.0, so the gap depends on photo scale.

### F. LSTM language-model re-ranking (26 Dec 2026)
A 2-layer character LSTM (hidden 256) was trained on 1,195 Nepali words (words_ne.txt; all my_words and dev_words words excluded; 10% held out for validation, best validation perplexity about 13.3 per character). It re-ranks the CRNN's top-3 beam candidates: score = log(CRNN probability) + lambda x LM log-probability. Lambda was chosen on the 16 dev words, then shown on the 35 test words.
| lambda | dev exact | dev CER | test exact | test CER |
|---|---|---|---|---|
| 0 (no LM) | 0.562 | 0.164 | 0.486 | 0.245 |
| 0.5 | 0.562 | 0.164 | 0.543 | 0.196 |
| 1.0 | 0.500 | 0.182 | 0.543 | 0.196 |
Dev chose lambda = 0, so by the pre-set rule the language model is not adopted. Test shows 2 more words correct (17 to 19 of 35) at lambda >= 0.1, but dev shows no gain, and both differences are 1 to 2 words, within noise. Conclusion: no reliable gain from this language model. Likely reason: the training text is very small (about 1,200 words). Future work: train the language model on a large Nepali text corpus.

### F2. Length-normalised language-model score (26 Dec 2026)
The first re-ranking summed LM log-probabilities over the letters, which favours shorter candidates (e.g. "तकारी" over the correct "तरकारी"). A second variant divides the LM log-probability by word length + 1. Lambda was again chosen on dev only.
| lambda | dev exact | test exact | test CER |
|---|---|---|---|
| 0 (no LM) | 0.562 | 0.486 | 0.245 |
| 1 | 0.562 | 0.514 | 0.209 |
| 2 | 0.562 | 0.543 | 0.209 |
| 5 | 0.500 | 0.486 | 0.215 |
Dev chose lambda = 0 again (no LM). On test the small weights gain 1 to 2 words of 35, large weights gain nothing. Conclusion: with a language model trained on about 1,200 words, re-ranking the CRNN top-3 gives no reliable improvement under either scoring. In the app the switch is off by default and labelled experimental. Worked example in the app: the word "तरकारी" is read as "तकारी" (confidence 0.73) with the switch off and on, at weights 0.5, 1.0 and 1.5. The correct word was the second candidate (0.14), and the language model did not promote it.

## G. Conjunct-word test (27 Dec)

Model: fine-tuned CRNN (app default, crnn_ft_synth2.pt). Words: 100 conjunct words (words_conjunct.txt), split into 41 "seen" (also in the training word lists) and 59 "unseen", plus 40 control words with no conjunct (unseen). Images were rendered with 3 fonts that were NOT used in training (Mukta, Laila, Amita; Google Fonts, OFL) using make_conj_test.py and make_ctrl_test.py (Raqm shaping).

| Font | Control, no conjunct (40) | Conjunct, unseen (59) | Conjunct, seen (41) |
|---|---|---|---|
| Mukta | 77.5%, CER 0.071 | 64.4%, CER 0.074 | 61.0%, CER 0.089 |
| Laila | 42.5%, CER 0.207 | 35.6%, CER 0.178 | 39.0%, CER 0.177 |
| Amita | 47.5%, CER 0.286 | 6.8%, CER 0.432 | 4.9%, CER 0.409 |

Wilson 95% intervals for Mukta: control 31/40 = 62.5-87.7%, conjunct unseen 38/59 = 51.7-75.4% (overlap).
Findings: (1) seen and unseen words score about the same, so the model is not memorising words. (2) With the two plain fonts, conjunct words are not clearly harder than control words (CER about equal; exact match lower but within noise). (3) Font style matters far more than conjuncts (Mukta 77% vs Laila 42% on the same control words). (4) Only the decorative font Amita, which draws half-forms in an unusual shape, fails badly on conjuncts. Limitation: synthetic fonts only; the conjunct test on real handwriting is still to do.

## H. Nepali-only version (Version A, 27 Dec)

Synthetic Nepali only (synth_data2, 30,000 images, 15 epochs, final loss 0.008, no Hindi data), then finetune_own.py with its defaults (88 own words, 30 epochs, repeat 5, lr 1e-4), corrected test/dev labels.

| | Test CER | Test exact (35 words) |
|---|---|---|
| A before fine-tuning | 0.718 | 0.0% |
| A after fine-tuning, seed 0 | 0.540 | 2.9% (1/35) |
| A after fine-tuning, seed 1 | 0.534 | 5.7% (2/35) |
| B (Hindi, then synthetic, then own), seed 0, corrected labels | 0.239 | 48.6% |

Seed 2 was lost when the Colab runtime reset, so A has 2 seeds. In both seeds the dev CER stopped improving at epoch 4 (0.509, 0.545) while the training loss kept falling, a sign of over-fitting to the 88 words. Conclusion: typeset Nepali text alone does not teach the model to read handwriting; the public Hindi handwriting data is needed. B stays the main model; A is not a useful fallback. Note: the 3-seed table in section 6.3 uses the original labels, so compare only with the corrected-label B row.
