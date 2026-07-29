# PRODIGY_ML_03 — Cat vs Dog Image Classification (SVM)

Machine Learning internship task at **Prodigy InfoTech** — implementing a Support Vector Machine (SVM) to classify images of cats and dogs.

## Task

Build an SVM classifier that distinguishes between images of cats and dogs, using the [Dogs vs. Cats dataset](https://www.kaggle.com/datasets/salader/dogsvscats) (a public mirror of Kaggle's original Dogs vs. Cats competition dataset, used here as the original competition's download is restricted).

## Approach

Since SVMs don't operate well on raw pixel data, images were first converted into **HOG (Histogram of Oriented Gradients)** feature vectors — a classic computer vision technique that captures shape and edge information — before being fed into the SVM.

1. **Data**: A balanced subset of 2,000 cat images + 2,000 dog images (4,000 total) from the training set.
2. **Preprocessing**: Each image converted to grayscale and resized to 128×128.
3. **Feature extraction**: HOG features computed per image (`orientations=9`, `pixels_per_cell=(8,8)`, `cells_per_block=(2,2)`), producing an 8,100-dimensional feature vector per image.
4. **Scaling**: Features standardized with `StandardScaler`.
5. **Model**: `SVC` with an RBF kernel (`C=10`, `gamma='scale'`) from scikit-learn.
6. **Split**: 80/20 stratified train/test split.

## Results

| Metric | Score |
|---|---|
| Accuracy | **75.4%** |
| Precision (avg) | 0.75 |
| Recall (avg) | 0.75 |
| F1-score (avg) | 0.75 |

Results are balanced across both classes, with no bias toward predicting one over the other.

### Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

## Tools Used

- Python, Google Colab
- scikit-learn (`SVC`, `StandardScaler`, `train_test_split`)
- scikit-image (`hog`)
- OpenCV (`cv2`)
- Matplotlib, Seaborn (visualization)

## Files

- `PRODIGY_ML_03.ipynb` — full notebook (data loading, HOG feature extraction, SVM training, evaluation)
- `confusion_matrix.png` — confusion matrix visualization

## Author

**Rahul Sohan Singh**
Machine Learning Intern, Prodigy InfoTech
[GitHub](https://github.com/rahul-sg10)
