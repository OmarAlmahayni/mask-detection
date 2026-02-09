# 🧠 Face Mask Detection with MobileNetV2

A deep learning image classification project that determines whether a person is wearing a **face mask** or **not wearing a mask**.

Built using **PyTorch** and **transfer learning** from a pretrained MobileNetV2 model.

---

## 🚀 Features

- ✅ Transfer learning (ImageNet → custom dataset)
- ✅ Automatic GPU / CPU selection
- ✅ Clean PyTorch training pipeline
- ✅ Batch loading & shuffling
- ✅ Model saving & automatic reloading
- ✅ Validation accuracy calculation

---

## 🗂 Dataset Structure

The dataset is organized using PyTorch `ImageFolder`.

```
dataset/
    train/
        mask/
        no_mask/
    val/
        mask/
        no_mask/
```

Each folder name is treated as a class label.

---

## 🏗 Model Architecture

- Base model: **MobileNetV2**
- Pretrained on ImageNet
- Final classifier modified to output **2 classes**

---

## 📊 Results

Example after training:

```
Validation Accuracy: ~99%
```

*(Accuracy may vary depending on dataset size and quality.)*

---

## ⚙️ Installation

### 1️⃣ Create virtual environment
```bash
python -m venv .venv
```

### 2️⃣ Activate environment

Windows:
```bash
.venv\Scripts\activate
```

### 3️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

---

## ▶️ Run Training

```bash
python train.py
```

If a saved model exists, it will be loaded automatically.  
Otherwise, a new model will be trained and saved as:

```
mobilenet_state_dict.pth
```

---

## 🧰 Technologies Used

- Python  
- PyTorch  
- Torchvision  
- MobileNetV2  

---

## 👤 Author

GitHub: **omar almahayni**
