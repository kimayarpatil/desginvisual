"""
=============================================================
  CAMPUS NAVIGATION SYSTEM — MODEL TRAINING SCRIPT
  Indoor + Outdoor Navigation using UJIIndoorLoc Dataset
=============================================================

DATASET SOURCE (Kaggle):
  Name    : UJIIndoorLoc
  URL     : https://www.kaggle.com/datasets/giantuji/uji-indoor-localization
  Download: kaggle datasets download -d giantuji/uji-indoor-localization

NO DATABASE REQUIRED — Uses CSV files directly from Kaggle.

OUTPUT:
  - campus_nav_model.pkl  → Upload to GitHub, used by Streamlit
  - label_encoders.pkl    → Required for decoding predictions
  - scaler.pkl            → Feature normalization artifact

INSTALL DEPENDENCIES:
  pip install pandas numpy scikit-learn joblib kaggle
=============================================================
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score
from sklearn.multioutput import MultiOutputClassifier
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────
#  STEP 1: DOWNLOAD DATASET FROM KAGGLE
# ─────────────────────────────────────────
def download_dataset():
    """
    Downloads UJIIndoorLoc dataset from Kaggle.
    Requires: kaggle.json API key in ~/.kaggle/
    Get your key at: https://www.kaggle.com/settings → API → Create New Token
    """
    print("\n📥 STEP 1: Downloading Dataset from Kaggle...")

    try:
        import kaggle
        kaggle.api.authenticate()
        kaggle.api.dataset_download_files(
            "giantuji/uji-indoor-localization",
            path="./data",
            unzip=True
        )
        print("✅ Dataset downloaded to ./data/")
    except Exception as e:
        print(f"⚠️  Kaggle download failed: {e}")
        print("   → Generating synthetic campus navigation dataset instead...")
        generate_synthetic_dataset()


# ─────────────────────────────────────────
#  STEP 2: SYNTHETIC DATASET FALLBACK
#  (Used if Kaggle is unavailable)
# ─────────────────────────────────────────
def generate_synthetic_dataset():
    """
    Generates a realistic synthetic dataset for campus indoor/outdoor navigation.
    Simulates WiFi signal strengths (RSSI) + GPS coordinates.
    Saves to ./data/trainingData.csv
    """
    print("\n🔧 Generating Synthetic Campus Navigation Dataset...")
    os.makedirs("./data", exist_ok=True)

    np.random.seed(42)
    n_samples = 3000
    n_wifi_access_points = 30  # WAP001 to WAP030

    # Simulated buildings and locations
    buildings = {
        0: "Admin Block",
        1: "Science Building",
        2: "Library",
        3: "Engineering Block",
        4: "Cafeteria",
        5: "Sports Complex"
    }

    floors = {0: "Ground Floor", 1: "First Floor", 2: "Second Floor"}

    locations = []
    for _ in range(n_samples):
        building_id = np.random.randint(0, 6)
        floor_id = np.random.randint(0, 3)

        # WiFi RSSI values: -100 (no signal) to 0 (strong)
        rssi = np.random.randint(-105, -20, size=n_wifi_access_points)
        # Some APs are undetected (value = 100 as per UJIIndoorLoc convention)
        mask = np.random.random(n_wifi_access_points) > 0.6
        rssi[mask] = 100  # 100 = undetected

        # Simulate GPS coordinates for outdoor (rough campus area)
        latitude = 14.5995 + building_id * 0.0005 + np.random.normal(0, 0.0001)
        longitude = 120.9842 + floor_id * 0.0005 + np.random.normal(0, 0.0001)

        row = list(rssi) + [latitude, longitude, floor_id, building_id,
                            floor_id, latitude, longitude,
                            np.random.randint(1, 5),  # SpaceID
                            np.random.randint(1, 3),  # RelativePosition
                            np.random.randint(1, 20), # UserID
                            np.random.randint(1, 5),  # PhoneID
                            1391379000 + np.random.randint(0, 100000)]  # Timestamp
        locations.append(row)

    # Column names matching UJIIndoorLoc format
    wap_cols = [f"WAP{str(i).zfill(3)}" for i in range(1, n_wifi_access_points + 1)]
    other_cols = ["LONGITUDE", "LATITUDE", "FLOOR", "BUILDINGID",
                  "SPACEID", "RELATIVEPOSITION", "USERID",
                  "PHONEID", "TIMESTAMP", "LONGITUDE2", "LATITUDE2"]

    # Fix column count
    all_cols = wap_cols + ["LONGITUDE", "LATITUDE", "FLOOR", "BUILDINGID",
                           "SPACEID", "RELATIVEPOSITION", "USERID",
                           "PHONEID", "TIMESTAMP"]

    df = pd.DataFrame(locations, columns=all_cols)
    df.to_csv("./data/trainingData.csv", index=False)
    print(f"✅ Synthetic dataset saved: {len(df)} samples, {len(wap_cols)} WiFi APs")

    # Save building metadata
    with open("./data/building_names.json", "w") as f:
        json.dump(buildings, f)
    with open("./data/floor_names.json", "w") as f:
        json.dump(floors, f)

    return df


# ─────────────────────────────────────────
#  STEP 3: LOAD AND PREPROCESS DATA
# ─────────────────────────────────────────
def load_and_preprocess(filepath="./data/trainingData.csv"):
    """
    Loads the UJIIndoorLoc dataset (real or synthetic).
    Preprocesses WiFi RSSI features + encodes labels.
    """
    print(f"\n📊 STEP 3: Loading Data from {filepath}...")

    df = pd.read_csv(filepath)
    print(f"   Shape: {df.shape}")
    print(f"   Columns: {list(df.columns[:5])} ... (+ more)")

    # Identify WAP columns (WiFi Access Points)
    wap_cols = [c for c in df.columns if c.startswith("WAP")]
    print(f"   WiFi APs detected: {len(wap_cols)}")

    # Replace 100 (undetected) with -105 (minimum signal)
    X = df[wap_cols].copy()
    X.replace(100, -105, inplace=True)

    # Normalize RSSI values to [0, 1] range
    X = (X + 105) / 85  # Scale from [-105, -20] → [0, 1]
    X = X.clip(0, 1)

    # Target variables
    y_building = df["BUILDINGID"].astype(int)
    y_floor = df["FLOOR"].astype(int)
    y_latitude = df["LATITUDE"].astype(float)
    y_longitude = df["LONGITUDE"].astype(float)

    print(f"   Buildings: {sorted(y_building.unique())}")
    print(f"   Floors: {sorted(y_floor.unique())}")

    return X, y_building, y_floor, y_latitude, y_longitude, wap_cols, df


# ─────────────────────────────────────────
#  STEP 4: TRAIN MODELS
# ─────────────────────────────────────────
def train_models(X, y_building, y_floor, y_latitude, y_longitude):
    """
    Trains three models:
      1. Building Classifier (which building you're in)
      2. Floor Classifier (which floor)
      3. Coordinate Regressor (lat/lon prediction)
    """
    print("\n🤖 STEP 4: Training Models...")

    X_train, X_test, yb_train, yb_test, yf_train, yf_test, \
    ylat_train, ylat_test, ylon_train, ylon_test = train_test_split(
        X, y_building, y_floor, y_latitude, y_longitude,
        test_size=0.2, random_state=42, stratify=y_building
    )

    results = {}

    # ── Model 1: Building Classifier ──
    print("\n   [1/3] Training Building Classifier (Random Forest)...")
    building_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_split=5,
        n_jobs=-1,
        random_state=42
    )
    building_model.fit(X_train, yb_train)
    yb_pred = building_model.predict(X_test)
    acc_b = accuracy_score(yb_test, yb_pred)
    print(f"   ✅ Building Accuracy: {acc_b:.4f} ({acc_b*100:.2f}%)")
    print(f"\n   Classification Report (Buildings):\n{classification_report(yb_test, yb_pred)}")
    results["building_accuracy"] = acc_b

    # ── Model 2: Floor Classifier ──
    print("\n   [2/3] Training Floor Classifier (Gradient Boosting)...")
    floor_model = GradientBoostingClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42
    )
    floor_model.fit(X_train, yf_train)
    yf_pred = floor_model.predict(X_test)
    acc_f = accuracy_score(yf_test, yf_pred)
    print(f"   ✅ Floor Accuracy: {acc_f:.4f} ({acc_f*100:.2f}%)")
    results["floor_accuracy"] = acc_f

    # ── Model 3: Coordinate Regressor ──
    print("\n   [3/3] Training Coordinate Regressor (Random Forest)...")
    from sklearn.ensemble import RandomForestRegressor
    coord_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        n_jobs=-1,
        random_state=42
    )
    # Combine lat/lon as multi-output
    y_coord_train = np.column_stack([ylat_train, ylon_train])
    y_coord_test = np.column_stack([ylat_test, ylon_test])
    coord_model.fit(X_train, y_coord_train)
    y_coord_pred = coord_model.predict(X_test)
    lat_err = np.mean(np.abs(y_coord_pred[:, 0] - y_coord_test[:, 0]))
    lon_err = np.mean(np.abs(y_coord_pred[:, 1] - y_coord_test[:, 1]))
    print(f"   ✅ Lat Error: {lat_err:.6f}° | Lon Error: {lon_err:.6f}°")
    results["lat_error"] = lat_err
    results["lon_error"] = lon_err

    return building_model, floor_model, coord_model, X_test, results


# ─────────────────────────────────────────
#  STEP 5: SAVE PICKLE FILES
# ─────────────────────────────────────────
def save_pickle_files(building_model, floor_model, coord_model,
                      wap_cols, scaler=None):
    """
    Saves all models and metadata into pickle files.
    These files are uploaded to GitHub and loaded by Streamlit.
    """
    print("\n💾 STEP 5: Saving Pickle Files...")
    os.makedirs("./models", exist_ok=True)

    # Building names mapping
    building_names = {
        0: "Admin Block",
        1: "Science Building",
        2: "Library",
        3: "Engineering Block",
        4: "Cafeteria",
        5: "Sports Complex"
    }

    floor_names = {
        0: "Ground Floor (G)",
        1: "1st Floor",
        2: "2nd Floor",
        3: "3rd Floor"
    }

    # ── Main model bundle ──
    model_bundle = {
        "building_model": building_model,
        "floor_model": floor_model,
        "coord_model": coord_model,
        "wap_columns": wap_cols,
        "building_names": building_names,
        "floor_names": floor_names,
        "feature_count": len(wap_cols),
        "version": "1.0.0",
        "project": "Campus Navigation System"
    }

    joblib.dump(model_bundle, "./models/campus_nav_model.pkl")
    print("   ✅ Saved: ./models/campus_nav_model.pkl")

    # ── Scaler (if used) ──
    if scaler:
        joblib.dump(scaler, "./models/scaler.pkl")
        print("   ✅ Saved: ./models/scaler.pkl")

    # ── Model metadata (human-readable) ──
    metadata = {
        "project": "Campus Navigation System",
        "model_type": "Random Forest + Gradient Boosting",
        "features": f"{len(wap_cols)} WiFi Access Points (RSSI)",
        "targets": ["Building ID", "Floor", "Latitude", "Longitude"],
        "buildings": building_names,
        "floors": floor_names,
        "dataset": "UJIIndoorLoc (Kaggle) or Synthetic Fallback",
        "pickle_files": [
            "campus_nav_model.pkl  → Main model bundle",
        ]
    }

    with open("./models/model_info.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print("   ✅ Saved: ./models/model_info.json")

    file_size = os.path.getsize("./models/campus_nav_model.pkl") / (1024 * 1024)
    print(f"\n   📦 Pickle size: {file_size:.2f} MB")

    if file_size > 100:
        print("   ⚠️  File >100MB. Consider Git LFS for GitHub upload.")
        print("      Run: git lfs track '*.pkl'")
    else:
        print("   ✅ File size OK for direct GitHub upload.")

    return "./models/campus_nav_model.pkl"


# ─────────────────────────────────────────
#  STEP 6: VERIFY PICKLE FILE
# ─────────────────────────────────────────
def verify_model(pkl_path="./models/campus_nav_model.pkl"):
    """
    Loads the saved pickle and runs a test prediction.
    Verifies the file is valid before uploading to GitHub.
    """
    print("\n🔍 STEP 6: Verifying Pickle File...")

    bundle = joblib.load(pkl_path)
    print(f"   Keys loaded: {list(bundle.keys())}")
    print(f"   WAP Features: {bundle['feature_count']}")
    print(f"   Version: {bundle['version']}")

    # Create dummy RSSI input
    dummy_rssi = np.full((1, bundle["feature_count"]), -80)
    dummy_rssi = (dummy_rssi + 105) / 85  # normalize

    building_pred = bundle["building_model"].predict(dummy_rssi)[0]
    floor_pred = bundle["floor_model"].predict(dummy_rssi)[0]
    coord_pred = bundle["coord_model"].predict(dummy_rssi)[0]

    building_name = bundle["building_names"].get(building_pred, f"Building {building_pred}")
    floor_name = bundle["floor_names"].get(floor_pred, f"Floor {floor_pred}")

    print(f"\n   🧪 Test Prediction:")
    print(f"      Building  : {building_name} (ID: {building_pred})")
    print(f"      Floor     : {floor_name}")
    print(f"      Latitude  : {coord_pred[0]:.6f}")
    print(f"      Longitude : {coord_pred[1]:.6f}")
    print("\n   ✅ Pickle file verified successfully!")


# ─────────────────────────────────────────
#  MAIN PIPELINE
# ─────────────────────────────────────────
def main():
    print("=" * 60)
    print("  CAMPUS NAVIGATION SYSTEM — MODEL TRAINING PIPELINE")
    print("=" * 60)

    # Step 1: Download dataset
    if not os.path.exists("./data/trainingData.csv"):
        download_dataset()
    else:
        print("\n📂 Found existing dataset at ./data/trainingData.csv")

    # Step 2: Load & preprocess
    X, y_building, y_floor, y_lat, y_lon, wap_cols, df = load_and_preprocess()

    # Step 3: Train models
    building_model, floor_model, coord_model, X_test, results = train_models(
        X, y_building, y_floor, y_lat, y_lon
    )

    # Step 4: Save pickle files
    pkl_path = save_pickle_files(building_model, floor_model, coord_model, wap_cols)

    # Step 5: Verify
    verify_model(pkl_path)

    # Final Summary
    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE — SUMMARY")
    print("=" * 60)
    print(f"  Building Classification Accuracy : {results['building_accuracy']*100:.2f}%")
    print(f"  Floor Classification Accuracy    : {results['floor_accuracy']*100:.2f}%")
    print(f"  Latitude Mean Absolute Error     : {results['lat_error']:.6f}°")
    print(f"  Longitude Mean Absolute Error    : {results['lon_error']:.6f}°")
    print(f"\n  📁 Files Ready for GitHub Upload:")
    print(f"     ./models/campus_nav_model.pkl")
    print(f"     ./models/model_info.json")
    print(f"\n  🚀 Next Step: Upload to GitHub, then deploy on Streamlit Cloud")
    print("=" * 60)


if __name__ == "__main__":
    main()
