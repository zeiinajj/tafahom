# EArSL-DS code

Code for the paper *EArSL-DS: A Dataset for Egyptian Arabic Sign Language Recognition*.

## Files

| File | What it does |
|---|---|
| `preprocessing/sentence_gloss_ids.ipynb` | Adds gloss identifiers to the sentence metadata |
| `feature_extraction/word_keypoints_and_mirroring.ipynb` | Assigns word identifiers, extracts the word keypoints and creates the mirrored copies |
| `feature_extraction/sentence_keypoints.ipynb` | Extracts the sentence keypoints |
| `augmentation/sentence_augmentation.ipynb` | Creates augmented sentence sequences |
| `training/tcn_448_classes.ipynb` | TCN Prototypical Network on all 448 classes, with class ranking |
| `training/tcn_top200_classes.ipynb` | Same model on the top-200 classes |
| `training/tcn_top100_classes.ipynb` | Same model on the top-100 classes |
| `training/gru.ipynb` | GRU comparison model |
| `training/bilstm.ipynb` | BiLSTM comparison model, with and without attention |
| `training/sentence_ctc.ipynb` | Preliminary sentence-level experiment (CTC) |
| `training/gloss_to_arabic.ipynb` | Gloss sequence to Arabic text model (not reported in the paper) |
| `evaluation/tcn_top200_results/` | Saved results of the top-200 run |
| `inference/sentence_pipeline.ipynb` | Sentence keypoints to Arabic text, using trained models |
| `inference/app.py` | Demo server: video to Arabic text |

Each word-level training notebook also evaluates its model at the end.

## Before running

- The notebooks were written for Kaggle and Google Colab. Change the paths near the top of each notebook (such as `DATASET_ROOT`) to your own.
- **Warning:** `word_keypoints_and_mirroring.ipynb` renames video files and folders. Run it on a copy.
- Main packages: `tensorflow`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `mediapipe`, `opencv-python`. The inference code also uses `torch` and `transformers` (notebook) or `fastapi` and `uvicorn` (server).
- `inference/app.py` reads its models from the folder set in the `EARSL_BASE` environment variable (default `./files`). The trained models are not included here.

## Reproducing the paper

- `tcn_448_classes.ipynb` has the settings of the reference model, but it is not the original log of the reported run.
- The split uses `random_state=42` and also depends on the order in which the system lists the files, so results can differ on another machine.
- Prototypes use random augmentation, so accuracy changes slightly each time a model is evaluated.
- The Transformer comparison model is not included.

## Data

- Keypoints, metadata and documentation: https://doi.org/10.5281/zenodo.25716627
- Videos (restricted, on request): https://doi.org/10.5281/zenodo.25695194

## Licence

The code is released under the [MIT License](LICENSE).
