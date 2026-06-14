# Continuous Sign Language (CSL) Sentence Recognition Model

A deep learning pipeline for transcribing Continuous Sign Language (CSL) video sequences into grammatically coherent text sentences using skeletal keypoints and a Bi-LSTM with Temporal Attention.

---

## 🎯 Project Objective
The goal is to design, train, and evaluate a robust model capable of accurately transcribing CSL sequences. Unlike isolated gesture recognition, this model handles fluid transitions and varying speeds in continuous signing by processing skeletal keypoints derived from video frames.

## 🛠️ Methodology

### 1. Data Preparation
- **Keypoint Extraction:** Utilized **MediaPipe Holistic** to extract 33 Pose, 21 Left Hand, and 21 Right Hand landmarks.
- **Feature Vector:** Coordinates (x, y, z) are flattened into a **225-dimensional feature vector** per frame.
- **Normalization:** 197 noisy label variations (due to casing/punctuation) were merged into **108 canonical target classes** (45% reduction in redundancy).
- **Standardization:** Sequences are padded/truncated to a fixed length of **60 frames**.

### 2. Model Architecture
The architecture leverages a **Bi-LSTM** backbone enhanced with a **Temporal Attention** mechanism:
- **Feature Extractor:** Multi-layer Perceptron (MLP) with LayerNorm and GELU (225 → 256 dim).
- **Bi-LSTM:** Captures bidirectional temporal dependencies (2 layers, 512-dim hidden state).
- **Temporal Attention:** Assigns weights to specific frames, allowing the model to focus on active gestures while ignoring static or padded frames.
- **Classifier:** Final MLP mapping to 108 target classes.

### 3. Training Setup
- **Loss Function:** CrossEntropyLoss with Label Smoothing (0.1).
- **Optimizer:** AdamW (Weight Decay: $1 \times 10^{-2}$).
- **Scheduler:** Cosine Annealing Learning Rate.
- **Hardware:** T4 GPU with Automatic Mixed Precision (AMP).

---

## 📊 Results
- **Training Accuracy:** 99.64%
- **Validation Accuracy:** 68.54%
- **Test Set Accuracy:** 62.04%
- **Linguistic Metrics:** 
  - Avg BLEU Score: 55.73
  - Avg CHRF Score: 67.55

The model demonstrates strong performance in mapping complex spatio-temporal gestures to text, though some overfitting was observed due to limited sample diversity.

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- PyTorch
- MediaPipe
- NumPy, Pandas, Matplotlib

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/Stranger-P/Continuous-Sign-Language-CSL-Sentence-Recognition-Model.git
   cd Continuous-Sign-Language-CSL-Sentence-Recognition-Model
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Project Structure
- `src/`: Core source code (Model, Dataset, Training, Evaluation).
- `data/`: Processed `.npy` keypoint files (excluded from Git via .gitignore).
- `metadata/`: Label mappings and data splits.
- `models/`: Saved model checkpoints (excluded from Git).
- `results/`: Performance plots and evaluation reports.

### Usage
- **Training:** Run `python src/train.py`
- **Evaluation:** Run `python src/evaluate.py`
- **Visualization:** Use `src/visualize_keypoints.py` to debug landmark extraction.

---

## 📈 Future Improvements
- **Dataset Expansion:** Increase signing variations to reduce overfitting.
- **Architecture Upgrade:** Transition to Spatio-Temporal Graph Convolutional Networks (ST-GCN) or Vision Transformers.
- **Augmentation:** Implement time-warping and frame masking.
