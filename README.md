# 🧭 Campus Navigation System

Indoor & Outdoor navigation using WiFi fingerprinting + Machine Learning.

---

## 📁 Project Structure

```
campus-navigation/
├── train_model.py          ← Run this FIRST to train and create pickle
├── app.py                  ← Streamlit app
├── requirements.txt
├── models/
│   ├── campus_nav_model.pkl  ← Created by train_model.py (upload to GitHub)
│   └── model_info.json
└── data/
    └── trainingData.csv      ← From Kaggle (auto-downloaded or synthetic)
```

---

## 🚀 Full Setup Guide

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Get Kaggle Dataset (Optional)
1. Go to https://www.kaggle.com/settings → API → **Create New Token**
2. Save `kaggle.json` to `~/.kaggle/`
3. The training script auto-downloads the dataset

> If Kaggle is unavailable, the script auto-generates a synthetic dataset.

### Step 3 — Train the Model & Create Pickle
```bash
python train_model.py
```
This creates `./models/campus_nav_model.pkl`

### Step 4 — Upload to GitHub
```bash
git init
git add .
git commit -m "Initial campus navigation system"
git remote add origin https://github.com/YOUR_USERNAME/campus-navigation.git
git push -u origin main
```
> ⚠️ If pickle > 100MB, use Git LFS:
> ```bash
> git lfs install
> git lfs track "*.pkl"
> git add .gitattributes
> ```

### Step 5 — Deploy on Streamlit Cloud
1. Go to https://share.streamlit.io
2. Click **New App**
3. Connect your GitHub repo
4. Set **Main file path** → `app.py`
5. Click **Deploy** 🚀

---

## 🤖 Model Details

| Component | Algorithm | Target |
|---|---|---|
| Building Classifier | Random Forest | Which building |
| Floor Classifier | Gradient Boosting | Which floor |
| Coordinate Regressor | Random Forest | Lat / Lon |

---

## 📦 Pickle File Contents

```python
bundle = joblib.load("models/campus_nav_model.pkl")
# Keys:
# - building_model    → sklearn RandomForestClassifier
# - floor_model       → sklearn GradientBoostingClassifier
# - coord_model       → sklearn RandomForestRegressor
# - wap_columns       → list of WAP feature names
# - building_names    → dict {0: "Admin Block", ...}
# - floor_names       → dict {0: "Ground Floor", ...}
# - feature_count     → int
# - version           → str
```
