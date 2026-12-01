# face-recognition-svm-pca
A Python-based educational face recognition project using Support Vector Machines (SVM), PCA, OpenCV and Scikit-learn.

## Project Overview

This project demonstrates a machine learning approach to face recognition using Support Vector Machines (SVM), Principal Component Analysis (PCA), and OpenCV.

The project covers the machine learning workflow, including semi-automated dataset preparation, manual face selection, image preprocessing, dimensionality reduction, model training, performance evaluation, and prediction on input images.

This project was developed as part of my learning in Python, machine learning, and computer vision.

## Project Objectives

- Develop a facial image classification prototype.
- Apply computer vision techniques using OpenCV.
- Prepare a dataset through manual facial sample selection.
- Reduce feature dimensionality using PCA.
- Train and evaluate an SVM classification model.
- Understand the impact of training data quality on model accuracy.
- Visualise model predictions on input images.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| OpenCV | Face detection and image processing |
| NumPy | Numerical operations and dataset storage |
| Scikit-learn | Machine learning and performance evaluation |
| PCA | Dimensionality reduction |
| SVM | Image classification |
| Joblib | Model saving and loading |
| Jupyter Notebook | Development and experimentation |

## Key Features

- Face detection using Haar Cascade classifiers.
- Semi-automated dataset preparation.
- Manual selection of appropriate facial samples.
- Grayscale image conversion.
- Facial image cropping and resizing to 50 × 50 pixels.
- Feature extraction using PCA.
- SVM classification using an RBF kernel.
- Model performance evaluation.
- Trained model saving and loading.
- Visual prediction output with bounding boxes and class labels.

## Project Workflow

```text
Input Training Images
        |
OpenCV Face Detection
        |
Manual Face Selection
        |
Image Preprocessing
        |
Dataset Preparation
        |
Feature Extraction (PCA)
        |
SVM Model Training
        |
Model Evaluation
        |
Save Trained Model
        |
Test Input Images
        |
Prediction Output
```

## Dataset Preparation

The project uses a semi-automated dataset preparation approach that combines OpenCV face detection with manual sample selection.

### Manual Face Selection

During dataset preparation, the program detects potential faces from the training images. However, user interaction is required to select the correct facial regions before adding them to the dataset.

The user must ensure that each selected face belongs to the intended classification category.

The dataset preparation process includes:

1. Loading the original training images.
2. Detecting potential faces using OpenCV.
3. Manually reviewing and selecting the correct facial regions.
4. Excluding incorrect detections and irrelevant objects.
5. Preparing grayscale facial images.
6. Resizing facial images to 50 × 50 pixels.
7. Converting the selected images into numerical arrays.
8. Saving the prepared dataset for model training.

### Importance of Correct Sample Selection

The quality of the training dataset depends on the accuracy of manual face selection.

If incorrect faces, unrelated objects, or incorrectly labelled facial regions are selected, the resulting dataset may contain noisy or misleading information.

This can negatively affect model training, classification accuracy, and prediction reliability.

Careful sample selection is therefore an important part of this implementation.

## Dataset Distribution

The prepared dataset contains 285 facial image samples across three predefined categories.

| Category | Number of Samples |
|---|---:|
| Barack Obama | 81 |
| Donald Trump | 113 |
| George W. Bush | 91 |
| **Total** | **285** |

Each facial image is represented as a 50 × 50 grayscale image, producing 2,500 numerical features.

The original training and testing images are not included in this repository. The dataset preparation notebook demonstrates the process used to generate the training dataset.

## Feature Extraction Using PCA

Principal Component Analysis (PCA) is applied to reduce the dimensionality of the image data.

| Feature Description | Number |
|---|---:|
| Original image width | 50 pixels |
| Original image height | 50 pixels |
| Original features | 2,500 |
| PCA components | 150 |

Dimensionality reduction helps reduce computational complexity and retain important information for classification.

## Model Training

The classification model uses a Support Vector Machine (SVM) with a Radial Basis Function (RBF) kernel.

The prepared dataset was divided into:

- Training data: approximately 90%
- Testing data: approximately 10%

PCA is used for dimensionality reduction before classification.

The trained model is saved for subsequent testing and prediction.

## Model Performance

The following results were recorded during the model evaluation.

| Evaluation Metric | Result |
|---|---:|
| Total Samples | 285 |
| Training Samples | 256 |
| Testing Samples | 29 |
| Accuracy | 93.10% |
| Weighted Precision | 94% |
| Weighted Recall | 93% |
| Weighted F1-Score | 93% |

### Confusion Matrix

| Actual / Predicted | Obama | Trump | Bush |
|---|---:|---:|---:|
| Obama | 7 | 0 | 1 |
| Trump | 0 | 11 | 1 |
| Bush | 0 | 0 | 9 |

The model correctly classified 27 out of 29 test samples in the recorded experiment.

Although the model achieved 93.10% accuracy, this result is based on a relatively small dataset and a single experiment. Further testing is required to evaluate its generalisation capabilities.

## Prediction Output

![Face Recognition Prediction](prediction_output.png)

The prediction output demonstrates the model's ability to classify a detected facial region.

A green bounding box is displayed around the detected face, together with the predicted class label.

## Project Components

| Component | Description |
|---|---|
| Creating the dataset | Face detection, manual sample selection and dataset preparation |
| Train the SVM | Feature extraction, model training and evaluation |
| Testing the SVM Model | Model loading and prediction on input images |
| data.npy | Preprocessed image feature data |
| target.npy | Classification labels |
| SVM-Face Recognition.sav | Saved trained classification model |
| images/ | Project demonstration screenshots |
| README.md | Project documentation |

Some generated files and original image datasets may not be included in the public repository.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/alokaperera39-debug/face-recognition-svm-pca.git
```

### 2. Navigate to the Project Directory

```bash
cd face-recognition-svm-pca
```

### 3. Install Required Libraries

```bash
pip install numpy opencv-python scikit-learn joblib notebook
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

### 5. Execute the Notebooks

Run the notebooks in the following order:

1. Creating the dataset
2. Train the SVM
3. Testing the SVM Model

### Additional Requirements

The original implementation requires:

- Compatible training images.
- Compatible testing images.
- Haar Cascade classifier XML file.
- Preprocessed NumPy datasets or a compatible trained model.

The original training and testing images are not included in this repository.

Users may need to provide their own compatible image datasets, configure the appropriate file paths, and manually select valid facial samples before training the model.

Only load saved model files from trusted sources.

## Challenges and Limitations

- Dataset preparation requires manual user interaction.
- Incorrect face selection may reduce model accuracy.
- OpenCV face detection may produce false positives.
- The training dataset is relatively small.
- Classification is restricted to three predefined categories.
- Prediction accuracy may be affected by lighting, facial orientation, and image quality.
- The model does not include an unknown-person rejection mechanism.
- The original train-test split does not use a fixed random seed.
- The reported accuracy is based on a limited test dataset.
- The model has not been validated for real-world deployment.

## Future Improvements

- Automate facial sample selection and validation.
- Reduce manual intervention during dataset preparation.
- Improve filtering of incorrect face detections.
- Increase the size and diversity of the training dataset.
- Improve image preprocessing techniques.
- Implement cross-validation.
- Perform SVM hyperparameter tuning.
- Compare alternative machine learning algorithms.
- Improve model reproducibility.
- Improve error handling and file path management.
- Implement an unknown-class rejection mechanism.
- Expand model performance evaluation.

## Learning Outcomes

Through this project, I gained practical experience in preparing image datasets, applying computer vision techniques, training machine learning models, and evaluating classification performance.

The project strengthened my understanding of the importance of data quality, correct sample selection, feature extraction, and preprocessing in machine learning.

It also helped me understand how incorrect or noisy training data can negatively influence model accuracy and prediction reliability.

## Acknowledgements

This project was developed for educational and portfolio purposes, building on academic course materials and machine learning exercises.

Credit is given to the original course material authors and the developers of OpenCV, NumPy, and Scikit-learn.

## Disclaimer

This project is an educational machine learning prototype.

It is not intended for surveillance, identity verification, security-critical applications, or commercial deployment.

The reported results represent a recorded educational experiment and do not guarantee real-world performance.

## Author

**Aloka Fernando**

Bachelor of Information Technology Student

Interested in Data Analytics, Machine Learning, Python Development, and Software Testing.

GitHub: [alokaperera39-debug](https://github.com/alokaperera39-debug)
