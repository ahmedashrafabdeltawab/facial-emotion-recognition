# 🙂 Facial Emotion Recognition (FER-2013, CNN from scratch)

![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-FF6F00?logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-real--time-5C3EE8?logo=opencv&logoColor=white)
![Test accuracy](https://img.shields.io/badge/PrivateTest%20accuracy-59.7%25-blue)
![Classes](https://img.shields.io/badge/classes-7-informational)

A **7-class facial emotion classifier** (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral) trained from scratch on FER-2013, with a real-time webcam demo (OpenCV face detection, then CNN classification).

## Results (official FER-2013 protocol)

Trained on `Training` (28,709 images), model selection on `PublicTest`, final numbers on the untouched **`PrivateTest`** split (3,589 images).

| Metric | Value |
|---|---|
| **Test accuracy** | **59.68 %** |
| Macro F1 / Weighted F1 | 0.550 / 0.578 |
| Best validation accuracy | 0.584 |
| Training | 40 epochs, 150 min on a laptop CPU |

For context, human agreement on FER-2013 is reported at about 65 %. The images are 48×48 grayscale with noisy labels.

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Happy | 0.88 | 0.83 | **0.85** |
| Surprise | 0.65 | 0.82 | 0.73 |
| Neutral | 0.47 | 0.78 | 0.59 |
| Angry | 0.51 | 0.52 | 0.51 |
| Disgust | 0.41 | 0.64 | 0.50 |
| Sad | 0.50 | 0.29 | 0.37 |
| Fear | 0.46 | 0.22 | 0.30 |

All numbers come from [`results/metrics.json`](results/metrics.json), written by `src/train.py`.

<p align="center">
  <img src="results/training_curves.png" width="60%" alt="Training curves"/>
  <img src="results/confusion_matrix.png" width="36%" alt="Confusion matrix"/>
</p>
<p align="center"><img src="results/sample_predictions.png" width="95%" alt="Sample test predictions"/></p>

**Error analysis.** *Fear* and *Sad* are the hardest classes: Sad is often predicted as Neutral (41 %), and Fear spreads across Surprise, Neutral and Angry. These are the confusions humans also make on low-resolution faces. *Disgust* has only ~1.5 % of the training data; class weighting lifts its recall to 0.64.

## Method

```
48×48 gray ─► augmentation (flip, rotate, zoom, shift)
           ─► 4 × [Conv-BN-ReLU ×2 ─► MaxPool ─► Dropout]   (64 → 128 → 256 → 512 filters)
           ─► GlobalAveragePooling ─► Dense 256 ─► Dropout 0.5 ─► Softmax (7)
```

* Class-weighted loss for the imbalanced classes
* Adam 1e-3 with ReduceLROnPlateau, plus EarlyStopping on validation accuracy (restores the best weights)
* Fixed seed (42) for reproducibility

## Usage

```bash
pip install -r requirements.txt

# reproduce training + evaluation (FER-2013 parquet files: train / publicTest / privateTest)
python src/train.py --data path/to/fer2013 --out results

# real-time demo
python src/predict.py --webcam
python src/predict.py --image photo.jpg
```

**Pretrained model:** download `fer2013_cnn.keras` (58 MB) from the [v1.0 release](../../releases/tag/v1.0) into `results/`.

Dataset: FER-2013 (Goodfellow et al., ICML 2013 Challenges in Representation Learning), loaded from a [Hugging Face mirror](https://huggingface.co/datasets/Aaryan333/fer2013_train_publicTest_privateTest). The data is not stored in this repo.

## Next steps

Transfer learning from a face-pretrained backbone, test-time augmentation, and training on FER+ (cleaned labels) are known to push accuracy into the 70 % range.

## Author

**Ahmed Ashraf AbdelTawab**, AI Engineer · [LinkedIn](https://www.linkedin.com/in/ahmed-ashraf-aa00b5304) · [Kaggle](https://www.kaggle.com/ahmedashraf299)

MIT License.
