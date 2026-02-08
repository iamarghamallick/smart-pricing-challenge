# 🚀 Getting Started - Smart Product Pricing Challenge

This guide will help you get the ML pipeline running in **under 5 minutes**.

---

## ⚡ Quick Start (TL;DR)

```bash
# 1. Setup
bash setup.sh

# 2. Activate environment
source venv/bin/activate  # Linux/Mac
# OR
venv\Scripts\activate  # Windows

# 3. Add your data
cp your_train.csv data/train.csv
cp your_test.csv data/test.csv

# 4. Run everything
python run_pipeline.py

# 5. Submit
# Your predictions are in test_out.csv
```

---

## 📋 Step-by-Step Guide

### Step 1: Clone/Download Project

```bash
# If using git
git clone <repository-url>
cd smart-pricing-challenge

# OR download and extract ZIP
cd smart-pricing-challenge
```

### Step 2: Install Dependencies

#### Option A: Automated Setup (Recommended)

```bash
bash setup.sh
```

This script will:
- Create virtual environment
- Install all dependencies
- Create necessary directories
- Verify installation

#### Option B: Manual Setup

```bash
# Create virtual environment
python3 -m venv venv

# Activate it
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 3: Prepare Your Data

Place your CSV files in the `data/` folder:

```bash
data/
├── train.csv  # Your training data (75k rows)
└── test.csv   # Your test data (75k rows)
```

**Required columns in train.csv:**
- `sample_id`: Unique identifier
- `catalog_content`: Product text (title + description)
- `image_link`: URL to product image
- `price`: Target variable (price in dollars)

**Required columns in test.csv:**
- `sample_id`: Unique identifier
- `catalog_content`: Product text
- `image_link`: URL to product image

### Step 4: Run Quick Test (Optional but Recommended)

Verify everything works with a small sample:

```bash
python quick_test.py
```

Expected output:
```
✓ Preprocessing test passed
✓ Feature extraction test passed
✓ Model training test passed
✓ Prediction test passed
✓ File operations test passed
ALL TESTS PASSED! ✓
```

### Step 5: Run Complete Pipeline

```bash
python run_pipeline.py
```

**What happens:**
1. **Preprocessing** (~10 min): Cleans text, downloads 75k images
2. **Feature Extraction** (~5 min GPU / ~30 min CPU): Extracts embeddings
3. **Model Training** (~15 min): Trains XGBoost and LightGBM
4. **Prediction** (~2 min): Generates test_out.csv

**Expected timeline**: 30-40 minutes (with GPU)

### Step 6: Check Results

```bash
# View model performance
cat models/metrics_summary.json

# Check predictions
head test_out.csv

# Expected format:
# sample_id,price
# 0,29.99
# 1,15.50
# ...
```

### Step 7: Submit

Submit `test_out.csv` to the competition!

---

## 🎛️ Advanced Options

### Run Specific Steps Only

```bash
# Skip preprocessing (use existing data)
python run_pipeline.py --skip-preprocessing

# Skip training (use existing model)
python run_pipeline.py --skip-training

# Skip image download (use existing images)
python run_pipeline.py --no-download

# Custom batch size
python run_pipeline.py --batch-size 16
```

### Use Different Models

```bash
# In Python
from src.model_train import PricePredictor

# XGBoost (default)
model = PricePredictor(model_type='xgboost')

# LightGBM (faster, often better)
model = PricePredictor(model_type='lightgbm')

# Random Forest
model = PricePredictor(model_type='rf')
```

### Custom Feature Models

```python
from src.feature_engineering import MultimodalFeatureExtractor

# Use better (but slower) models
extractor = MultimodalFeatureExtractor(
    text_model="sentence-transformers/all-mpnet-base-v2",  # Better
    image_model="efficientnet_b3",  # Larger
    device="cuda"
)
```

### CPU vs GPU

```bash
# Force CPU
export CUDA_VISIBLE_DEVICES=""
python run_pipeline.py

# Use specific GPU
export CUDA_VISIBLE_DEVICES=0
python run_pipeline.py
```

---

## 📊 Explore Your Data

Launch Jupyter to explore:

```bash
jupyter notebook notebooks/exploration.ipynb
```

The notebook shows:
- Price distributions
- Text analysis
- Image samples
- Model performance
- Error analysis

---

## 🔧 Common Issues & Solutions

### Issue 1: CUDA Out of Memory

```bash
# Solution: Reduce batch size
python run_pipeline.py --batch-size 16

# Or use CPU
export CUDA_VISIBLE_DEVICES=""
python run_pipeline.py
```

### Issue 2: Image Download Failures

Some images may fail to download (network issues, broken links). This is normal!