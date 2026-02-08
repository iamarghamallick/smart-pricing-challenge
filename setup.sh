#!/bin/bash

# Smart Product Pricing Challenge - Setup Script
# This script sets up the complete environment for the ML pipeline

echo "=========================================="
echo "Smart Product Pricing Challenge - Setup"
echo "=========================================="
echo ""

# Check Python version
echo "Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Found Python $python_version"

# Create virtual environment
echo ""
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate || . venv/Scripts/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo ""
echo "Installing dependencies..."
pip install -r requirements.txt

# Create directory structure
echo ""
echo "Creating directory structure..."
mkdir -p data/images
mkdir -p models
mkdir -p notebooks
mkdir -p logs
mkdir -p outputs

# Create __init__.py files
touch src/__init__.py

echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Activate the virtual environment:"
echo "   source venv/bin/activate  (Linux/Mac)"
echo "   venv\\Scripts\\activate  (Windows)"
echo ""
echo "2. Place your data files in the data/ directory:"
echo "   - data/train.csv"
echo "   - data/test.csv"
echo ""
echo "3. Run the complete pipeline:"
echo "   python run_pipeline.py"
echo ""
echo "4. Or run steps individually:"
echo "   python run_pipeline.py --skip-training  # Skip training"
echo "   python run_pipeline.py --no-download    # Use existing images"
echo ""
echo "5. Explore data in Jupyter:"
echo "   jupyter notebook notebooks/exploration.ipynb"
echo ""
echo "=========================================="