# Ethics log

## 2026-12-15
- Data sources: public IIIT-HW-Dev word images (unofficial Hugging Face copy used because the official server was unreachable). No other writers' handwriting collected; supervisor/teacher advised using synthetic data.
- Own handwriting: only the author's own handwriting is used as the evaluation set (35 word images). Single-writer limitation recorded.
- A personal printed document containing tax-registration details was kept out of GitHub and out of the report.
- Land-record style documents contain personal information; they must not be uploaded to the public demo or the repository.

## 2026-12-17
- Synthetic training words: derived from Nepali Wikipedia text (CC BY-SA, cite in report) plus a hand-written list. The 35 evaluation words were removed from the synthetic word list. Suffixed forms of evaluation words (e.g. word + "को") may still occur; disclose.
- Fonts used for synthetic images: macOS system Devanagari fonts and Google Fonts files (Kalam, Yatra One). Check and cite each font licence before the report is final.
- Word list bias: Wikipedia register (formal, place and population words) differs from everyday handwriting vocabulary; only 7 fonts; disclose as a limitation.
- Demo app: uploaded images are not stored; app is a research prototype tested on a single writer, not suitable for official or legal documents.

## 19-20 Dec 2026

- Supervisor/teacher instruction: use synthetic data instead of collecting handwriting from other people. No handwriting is collected from volunteers, so no human-participant data and no consent forms are involved. This is a deviation from the proposal (20-30 volunteers from Kathmandu Valley). To be recorded in the report and confirmed with the supervisor or module lead.
- Consequence: the proposal's claim about reducing demographic or regional bias (H2, second part) cannot be tested with one writer. It is reported as a limitation.
- Own handwriting: only the author's own handwriting is used (own_train 88 words, dev_words 16 words, my_words 35 words). Kept local, listed in .gitignore, not in the public GitHub repository or any public demo. A copy (own_data.zip) is on the author's private Google Drive only for the GPU run on Colab, not shared.
- Personal documents (printed tax-registration document, land-record documents) are not used and not committed.
- Public data: IIIT-HW-Dev words via an unofficial Hugging Face copy (c3rl/IIIT-INDIC-HW-WORDS-Hindi); the official source is Dutta et al., DAS 2018; the licence of the copy needs to be checked before releasing anything.
- Synthetic data: Nepali word list from Wikipedia (CC BY-SA, cite it); font licences (Kalam, Yatra One and macOS fonts) to be checked before publishing the synthetic dataset.
- Google Vision benchmark: not decided. It needs an API key and billing, and images would be sent to an external service; only synthetic or own images could be sent.
- Demo app must not store uploaded images.

## 26 Dec 2026: dev label corrections
While checking the dev images, two file names (labels) were found to be wrong: मोटो was actually माटो, and बत्ती was actually बती. They were renamed and the dev evaluation rerun. The test labels were not changed. The 0.7 confidence threshold was chosen on the dev set before these corrections, so it should be checked again on the corrected dev set.

## 26 Dec 2026: test label corrections
Two test labels were corrected after looking at the images: बुबा was actually written बुवा, and "हो।" was relabelled to "हो" because the model has no danda output, so the punctuation mark cannot be scored. The correction was made after seeing the model outputs, so it is disclosed here. Earlier result tables (Hindi test excluded) used the original labels and differ by at most two words out of 35.
