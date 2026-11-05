<div align="center">

# 🫀 AI CARDIOLOGIST: Post-COVID Cardiovascular Risk AI
### Multi-Modal Clinical Decision Support & Deep Learning Cardiac Diagnostic System

[![Python](https://img.shields.io/badge/Python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Django](https://img.shields.io/badge/Django-5.0+-092E20?logo=django&logoColor=white)](https://www.djangoproject.com/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.9+-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.0+-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.6+-EB5424)](https://xgboost.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

*An intelligent multi-modal artificial intelligence framework engineered to assess post-COVID-19 cardiovascular complications, stratify clinical cardiac risk, and classify ECG and cardiac imaging scans in real time.*

---

</div>

## 📌 Executive Overview

Growing clinical evidence confirms that COVID-19 significantly elevates the long-term risk of adverse cardiovascular outcomes, including **myocarditis, arrhythmias, acute coronary syndromes, heart block, and cardiomyopathy**, even in patients with mild initial viral symptoms.

**AI Cardiologist** bridges machine learning and deep learning into a unified clinical decision-support ecosystem:
1. **Clinical Biomarker Risk Stratifier**: Evaluates 17 clinical, laboratory, and post-COVID patient attributes to stratify risk levels into **High Risk**, **Medium Risk**, and **Low Risk**.
2. **Deep Learning Cardiac Image Classifier**: Analyzes ECG rhythm strips and cardiac scans to automatically diagnose 5 cardiac conditions.
3. **Full-Stack Clinical Web Application**: Built with Django, featuring role-based authentication, patient databases, image diagnostics, and analytics matrices.

---

## 🚀 Key Features

- **Dual-Modality Diagnostic Pipeline**:
  - **Tabular Clinical Data**: Analyzes patient demographics, vitals, inflammatory markers (CRP, D-Dimer, Troponin), and post-COVID severity.
  - **Computer Vision / Medical Imaging**: Deep Convolutional Neural Networks (CNNs) trained to classify cardiac and ECG imaging scans.
- **High-Performance Machine Learning Models**:
  - **Hybrid Ensemble Classifier**: Integrates Decision Tree, XGBoost, and Extra Trees Classifiers with `RandomOverSampler` to handle clinical class imbalance, achieving **>99.9% accuracy**.
  - **Voting Classifier**: Combines multiple estimators with 5-fold cross-validation (**88.58% accuracy**).
  - **Modified LeNet & Custom Deep CNNs**: Multi-layer convolutional neural networks designed for feature extraction and high-precision scan classification.
- **Production-Ready Django Web Portal**:
  - Responsive, modern user interface.
  - Form validation with clinical guidance and recommended interventions.
  - Persistent patient health record and scan prediction logging.
  - Integrated metric visualization reports.

---

## 🔬 System Architecture

```mermaid
flowchart TD
    subgraph Data Modalities
        A1["Clinical & Post-COVID Biomarkers\n(17 Features: SpO2, Troponin, D-Dimer, CRP, etc.)"]
        A2["Cardiac Imaging & ECG Scans\n(224x224 RGB)"]
    end

    subgraph Preprocessing & Feature Engineering
        B1["M1: Cleaning, Imputation & Encoding\nM2: Exploratory Data Analysis & EDA\nRandomOverSampler (Class Balancing)"]
        B2["Image Augmentation & Normalization\n(Rescaling 1./255, Target Size 224x224)"]
    end

    subgraph Model Zoo
        C1["Hybrid Classifier\n(Decision Tree + XGBoost + Extra Trees)"]
        C2["Voting Ensemble\n(Soft/Hard Voting + 5-Fold CV)"]
        C3["Modified LeNet CNN\n(LENET.h5)"]
        C4["Custom Deep CNN\n(MANUAL.h5 / keras_model.h5)"]
    end

    subgraph Django Web Application
        D1["Biomarker Risk Portal (/Deploy_9/)\nHigh / Medium / Low Risk"]
        D2["Image Diagnosis Portal (/Deploy_10/)\n5-Class Cardiac Scan Detection"]
        D3["Patient EHR & History (/patient_list/ & /database/)"]
    end

    A1 --> B1
    A2 --> B2
    B1 --> C1
    B1 --> C2
    B2 --> C3
    B2 --> C4
    C1 --> D1
    C2 --> D1
    C4 --> D2
```

---

## 📊 Diagnostic Classes & Features

### 1. Tabular Clinical Biomarkers (`heart_risk.csv`)
The model evaluates 17 clinical and laboratory parameters:
| Feature | Type | Description |
| :--- | :--- | :--- |
| **Age** | Numeric | Patient age in years |
| **Gender** | Categorical | Male / Female |
| **BMI** | Numeric | Body Mass Index ($kg/m^2$) |
| **Smoking_Status** | Categorical | Smoking history (Non-smoker, Former, Active) |
| **COVID_Severity** | Categorical | Mild, Moderate, Severe, Critical |
| **SpO2** | Numeric | Blood oxygen saturation percentage |
| **Blood_Pressure** | Numeric | Systolic blood pressure ($mmHg$) |
| **Heart_Rate** | Numeric | Resting heart rate ($bpm$) |
| **ECG_Result** | Categorical | Normal, ST-T Abnormality, Hypertrophy |
| **Troponin_Level** | Numeric | Cardiac Troponin marker ($ng/mL$) |
| **D_Dimer** | Numeric | Thromboembolism marker ($\mu g/mL$) |
| **CRP** | Numeric | C-Reactive Protein inflammatory marker ($mg/L$) |
| **Blood_Sugar** | Numeric | Fasting blood glucose ($mg/dL$) |
| **Cholesterol_Level** | Numeric | Serum cholesterol ($mg/dL$) |
| **Hypertension** | Categorical | Pre-existing hypertension (Yes/No) |
| **Diabetes** | Categorical | Diabetic history (Yes/No) |
| **Vaccine_Given** | Categorical | COVID-19 vaccination status (Yes/No) |
| **Output Target** | **3 Classes** | **High Risk**, **Medium Risk**, **Low Risk** |

### 2. Cardiac Image & ECG Classification
The deep learning pipeline diagnoses scans across 5 categories:
1. **Abnormal heart beats**: Cardiac rhythm anomalies, arrhythmias, and conduction blocks.
2. **Cardiomyopathy**: Heart muscle structural and functional disorders.
3. **COVID-19**: Post-COVID inflammatory cardiac involvement (myocarditis / pericarditis).
4. **Myocardial Infarction**: Ischemic acute myocardial infarction (heart attack).
5. **Normal**: Healthy baseline cardiac rhythm and anatomy.

---

## 📈 Model Performance & Benchmarks

| Model | Architecture / Method | Metric / Accuracy | Purpose |
| :--- | :--- | :--- | :--- |
| **Hybrid Ensemble** | Extra Trees + XGBoost + Decision Trees | **99.94% Accuracy** | Clinical biomarker risk prediction |
| **Voting Classifier** | Ensemble + 5-Fold Cross Validation | **88.58% Accuracy** | Robust ensemble risk stratification |
| **Modified LeNet** | Convolutional Neural Network | Multi-class Classification | ECG & Cardiac Scan Classification |
| **Custom Deep CNN** | Deep CNN (14.9M Parameters) | Multi-class Softmax (5 Classes) | Image Feature Extraction |

---

## 📁 Repository Structure

```
post-covid-cardiovascular-risk-ai/
├── DATASET/                             # Cardiac imaging dataset directory (Train/Test)
│   ├── TRAIN/                           # 5 classes (1,000 images per class)
│   └── TEST/                            # 5 classes (200 images per class)
├── Deploy/                              # Full-Stack Django Web Application
│   └── Project/
│       ├── App/                         # Core Django application
│       │   ├── models.py                # Patient and prediction database schemas
│       │   ├── views.py                 # Multi-modal inference handlers
│       │   ├── forms.py                 # Clinical input forms
│       │   ├── urls.py                  # App URL routing
│       │   ├── templates/               # Responsive HTML5 / Bootstrap templates
│       │   ├── static/                  # CSS, JS, branding assets
│       │   ├── heart.pkl                # Production tabular ML model
│       │   └── keras_model.h5           # Production image CNN model
│       ├── Project/                     # Django project settings and root routing
│       │   ├── settings.py
│       │   └── urls.py
│       ├── images/                      # Sample ECG / cardiac scans for quick UI testing
│       ├── db.sqlite3                   # Development SQLite database
│       └── manage.py                    # Django management script
├── M1-DATA PREPROCESSING.ipynb          # Notebook: Data cleaning, encoding, imputation
├── M2- DATA VISUALIZATION.ipynb         # Notebook: EDA, correlation heatmaps, distributions
├── M3-HYBRID.ipynb                      # Notebook: Hybrid ML ensemble training (99.9% acc)
├── M4 - VOTING.ipynb                    # Notebook: Voting Classifier & cross-validation
├── M5 -MANUAL NET.ipynb                 # Notebook: Custom Deep CNN architecture
├── M6- LENET.ipynb                      # Notebook: Modified LeNet training pipeline
├── heart_risk.csv                       # Clinical biomarker dataset (10,000 samples)
├── heart.pkl                            # Serialized tabular model checkpoint
├── LENET.h5                             # Trained LeNet model checkpoint (14 MB)
├── MANUAL.h5                            # Trained Deep CNN model checkpoint (Git LFS)
├── requirements.txt                     # Python package dependencies
├── .gitattributes                       # Git LFS configuration
├── .gitignore                           # Ignored caches, environments, and raw data
└── README.md                            # Comprehensive project documentation
```

---

## 🛠️ Installation & Setup

### 1. Prerequisites
- Python 3.9, 3.10, 3.11, or 3.12
- [Git](https://git-scm.com/) and [Git LFS](https://git-lfs.com/)
- Virtual environment tool (`venv` or `conda`)

### 2. Clone the Repository
```bash
git clone https://github.com/Sandhiyac2005hjj/post-covid-cardiovascular-risk-ai.git
cd post-covid-cardiovascular-risk-ai
```

### 3. Initialize Git LFS (for large model weights)
```bash
git lfs install
git lfs pull
```

### 4. Create and Activate a Virtual Environment
```bash
# Windows
python -m venv env
.\env\Scripts\activate

# macOS / Linux
python3 -m venv env
source env/bin/activate
```

### 5. Install Dependencies
```bash
pip install -r requirements.txt
```

### 6. Run the Django Application
```bash
cd "Deploy/Project"
python manage.py migrate
python manage.py runserver
```

Open your browser and navigate to:
```
http://127.0.0.1:8000/
```

---

## 💻 Web Application Walkthrough

1. **Home & Portal**: Access diagnostic guides, cardiologist insights, and platform navigation.
2. **User Authentication**: Register, log in, manage user profile, and securely store records.
3. **Biomarker Risk Assessment (`/Deploy_9/`)**:
   - Fill in patient vitals, clinical history, and laboratory biomarkers (Troponin, CRP, D-Dimer, etc.).
   - Receive instant risk stratification: **High Risk**, **Medium Risk**, or **Low Risk** with tailored clinical lifestyle recommendations.
4. **Cardiac Scan Diagnostic (`/Deploy_10/`)**:
   - Upload an ECG rhythm strip or cardiac image (samples provided in `Deploy/Project/images/`).
   - The deep neural network evaluates the image and returns a condition diagnosis with detailed pathophysiology and next steps.
5. **Patient Database & Metrics (`/patient_list/`, `/database/`, `/matrix/`)**:
   - View historical patient evaluations, image prediction archives, and performance metrics.

---

## ⚠️ Clinical Disclaimer

This software is an academic and research prototype intended for educational, experimental, and clinical research purposes only. It is **not** a certified medical diagnostic device. Final medical diagnoses and therapeutic decisions should always be made by qualified healthcare professionals and cardiologists.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

<div align="center">
Developed with ❤️ by <a href="https://github.com/Sandhiyac2005hjj">Sandhiya</a>
</div>

