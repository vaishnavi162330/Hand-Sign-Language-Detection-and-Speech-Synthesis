# 🤟 Sign Language Detector — Real-Time Hand Gesture Recognition

A real-time sign language recognition system powered by **Deep Learning** and **Computer Vision**. Detects **Alphabets (A–Z)** and **Numbers (0–9)** using hand gestures with live voice feedback.

![Sign Language Catalog](Sign%20Language%20Catalog.jpeg)

---

## ✨ Features

- 🔤 **Alphabet Mode** — Recognizes A–Z hand gestures
- 🔢 **Number Mode** — Recognizes 0–9 hand gestures
- 🔊 **Voice Feedback** — Speaks detected characters aloud (cross-platform)
- 🎯 **Gesture-Based UI** — Switch modes by hovering fingers over the on-screen button
- 📷 **Real-Time Processing** — Works with any standard webcam
- 🧠 **Custom Training** — Collect your own dataset and train personalized models

---

## 🛠️ Tech Stack

| Component | Technology |
| :--- | :--- |
| Language | Python 3.9+ |
| Computer Vision | OpenCV |
| Hand Tracking | MediaPipe (21-point landmarks) |
| Deep Learning | TensorFlow / Keras (CNN) |
| Voice Engine | pyttsx3 (cross-platform) |
| Data Processing | NumPy, Scikit-learn |

---

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/sign-language-detector.git
cd sign-language-detector
```

### 2. Create a Virtual Environment

```bash
python3 -m venv venv

# Activate it
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the Models

Since the pre-trained model files (`.h5`) are too large for GitHub, you need to collect data and train them yourself.

#### Step 1 — Collect Hand Gesture Data

```bash
python3 data_collector_number.py     # Collect 0-9 gestures
python3 data_collector_alphabet.py   # Collect A-Z gestures
```

- **Position your hand** in front of the camera
- Press **SPACE** to begin capturing (100 images per gesture)
- The system captures **only hand skeleton points** on a black background — no background noise
- Repeat for each letter/number

#### Step 2 — Train CNN Models

```bash
python3 train_number.py    # Generates number_model.h5
python3 train_alpha.py     # Generates alphabet_model.h5
```

### 5. Run the Detector

```bash
python3 hand_detector.py
```

---

## 🎮 Controls

| Action | How |
| :--- | :--- |
| **Detect gestures** | Show hand in front of camera |
| **Switch mode** (Alphabet ↔ Number) | Raise **index + middle** fingers and hover over the pink **SWITCH** button for 2 seconds |
| **Voice output** | Automatic — speaks when a gesture is confidently detected |
| **Quit** | Press **`q`** on keyboard |

---

## 🧠 Model Architecture

### Alphabet Model (`alphabet_model.h5`)
- **Input:** 128×128×3 RGB image
- **Architecture:** Conv2D(32) → Conv2D(64) → Conv2D(128) → Dense(256) → Dropout(0.5) → Softmax(26)
- **Training:** Adam optimizer, 20 epochs

### Number Model (`number_model.h5`)
- **Input:** 128×128×3 RGB image
- **Architecture:** Conv2D(32) → Conv2D(64) → Conv2D(64) → Dense(128) → Dropout(0.5) → Softmax(10)
- **Training:** Adam optimizer, 15 epochs

---

## 📂 Project Structure

```
sign-language-detector/
├── hand_detector.py            # Main detection + voice output script
├── data_collector_alphabet.py  # Collect A-Z gesture images
├── data_collector_number.py    # Collect 0-9 gesture images
├── train_alpha.py              # Train the alphabet CNN model
├── train_number.py             # Train the number CNN model
├── labels.txt                  # Number label mapping (0-9)
├── labels_alphabet.txt         # Alphabet label mapping (A-Z)
├── requirements.txt            # Python dependencies
├── results/                    # Training charts & reports
│   ├── alphabet_confusion_matrix.png
│   ├── number_confusion_matrix.png
│   ├── alphabet_accuracy_loss_chart.png
│   ├── number_accuracy_loss_chart.png
│   └── results_summary.txt
├── Sign Language Catalog.jpeg  # Gesture reference chart
├── LICENSE
└── README.md
```

> **Note:** The `dataset/` folder and `.h5` model files are not included in the repository due to their size. You generate them locally by following the [Quick Start](#-quick-start) guide.

---

## 📊 Sample Results

After training, you can find detailed results in the `results/` directory:

- **Confusion Matrices** — Visual accuracy breakdown per class
- **Accuracy/Loss Charts** — Training vs. validation performance
- **Classification Reports** — Precision, recall, and F1-scores

---

## ⚙️ Requirements

- **Python** 3.9 or higher
- **Webcam** (built-in or USB)
- **OS:** macOS, Windows, or Linux

### Platform-Specific Notes

| OS | Voice Engine | Notes |
| :--- | :--- | :--- |
| macOS | pyttsx3 / `say` command | Works out of the box |
| Windows | pyttsx3 (SAPI5) | Works out of the box |
| Linux | pyttsx3 (espeak) | Install espeak: `sudo apt install espeak` |

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Commit your changes (`git commit -m 'Add my feature'`)
4. Push to the branch (`git push origin feature/my-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 🙏 Acknowledgements

- [MediaPipe](https://mediapipe.dev/) — Google's hand tracking framework
- [TensorFlow](https://www.tensorflow.org/) — Deep learning framework
- [OpenCV](https://opencv.org/) — Computer vision library
