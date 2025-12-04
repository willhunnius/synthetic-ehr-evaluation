# Environment Setup Guide

Complete guide for setting up your development environment for this project.

---

## 🖥️ System Requirements

| Requirement | Minimum | Recommended |
|-------------|---------|-------------|
| Python | 3.9 | 3.10+ |
| RAM | 8 GB | 16 GB |
| Storage | 10 GB | 50 GB |
| GPU | Not required | Not required |

> **Note**: This project primarily uses LLM APIs, so GPU is not necessary.

---

## 🐍 Python Environment Setup

### Option 1: Virtual Environment (Recommended for Local)

```bash
# Navigate to project directory
cd "C:\Users\whunn\Desktop\Masters Program\DL4H_Final_Project"

# Create virtual environment
python -m venv venv

# Activate (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# Activate (Windows Command Prompt)
.\venv\Scripts\activate.bat

# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### Option 2: Conda Environment

```bash
# Create conda environment
conda create -n dl4h python=3.10 -y

# Activate
conda activate dl4h

# Install dependencies
pip install -r requirements.txt
```

### Option 3: Google Colab (Recommended for Cloud)

1. Upload project to Google Drive
2. Open notebooks in Colab
3. Mount drive and install dependencies:

```python
from google.colab import drive
drive.mount('/content/drive')

# Navigate to project
%cd /content/drive/MyDrive/DL4H_Final_Project

# Install dependencies
!pip install -r requirements.txt
```

---

## 🔑 API Configuration

### Step 1: Create Environment File

```bash
# Copy template
copy .env.example .env   # Windows
# or
cp .env.example .env     # Linux/Mac
```

### Step 2: Get OpenAI API Key (Required)

1. Go to [OpenAI Platform](https://platform.openai.com/)
2. Sign up or log in
3. Navigate to **API Keys** → **Create new secret key**
4. Copy the key (you won't see it again!)
5. Add to `.env`:
   ```
   OPENAI_API_KEY=sk-...your-key-here...
   ```

**Cost Estimation**:
| Model | Input (1M tokens) | Output (1M tokens) |
|-------|-------------------|---------------------|
| GPT-4 | $30 | $60 |
| GPT-4-Turbo | $10 | $30 |
| GPT-3.5-Turbo | $0.50 | $1.50 |

For 10,000 synthetic records with ~500 tokens each:
- Estimated cost: **$5-20** depending on model and retries

### Step 3: Get Claude API Key (Optional)

1. Go to [Anthropic Console](https://console.anthropic.com/)
2. Create account and add payment method
3. Generate API key
4. Add to `.env`:
   ```
   ANTHROPIC_API_KEY=sk-ant-...your-key-here...
   ```

### Step 4: Get Gemini API Key (Optional)

1. Go to [Google AI Studio](https://makersuite.google.com/)
2. Sign in with Google account
3. Click **Get API Key**
4. Add to `.env`:
   ```
   GOOGLE_API_KEY=...your-key-here...
   ```

---

## ✅ Verify Installation

Run this script to verify your setup:

```python
# verify_setup.py
import sys
print(f"Python version: {sys.version}")

# Check core packages
packages = [
    'numpy', 'pandas', 'scipy', 'sklearn',
    'xgboost', 'openai', 'langchain',
    'matplotlib', 'seaborn', 'tqdm'
]

for pkg in packages:
    try:
        __import__(pkg)
        print(f"✓ {pkg}")
    except ImportError:
        print(f"✗ {pkg} - NOT INSTALLED")

# Check API keys
import os
from dotenv import load_dotenv
load_dotenv()

api_keys = ['OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'GOOGLE_API_KEY']
for key in api_keys:
    if os.getenv(key):
        print(f"✓ {key} configured")
    else:
        print(f"○ {key} not set (optional)" if key != 'OPENAI_API_KEY' else f"✗ {key} REQUIRED")

print("\n✓ Setup verification complete!")
```

Run with:
```bash
python verify_setup.py
```

---

## 📁 Directory Initialization

Create the project directory structure:

```bash
# Windows PowerShell
$folders = @(
    "config",
    "config/prompts",
    "data/raw",
    "data/processed",
    "data/synthetic",
    "docs",
    "notebooks",
    "src",
    "src/data",
    "src/generation",
    "src/evaluation",
    "src/utils",
    "experiments",
    "experiments/configs",
    "results/figures",
    "results/tables",
    "results/logs",
    "tests",
    "pyhealth_contribution"
)

foreach ($folder in $folders) {
    New-Item -ItemType Directory -Force -Path $folder
}

# Create __init__.py files
$init_files = @(
    "src/__init__.py",
    "src/data/__init__.py",
    "src/generation/__init__.py",
    "src/evaluation/__init__.py",
    "src/utils/__init__.py"
)

foreach ($file in $init_files) {
    New-Item -ItemType File -Force -Path $file
}

# Create .gitkeep files for empty directories
$gitkeep = @(
    "data/raw/.gitkeep",
    "data/processed/.gitkeep",
    "data/synthetic/.gitkeep",
    "results/figures/.gitkeep",
    "results/tables/.gitkeep",
    "results/logs/.gitkeep"
)

foreach ($file in $gitkeep) {
    New-Item -ItemType File -Force -Path $file
}

Write-Host "✓ Directory structure created!"
```

---

## 🔧 IDE Setup

### VS Code (Recommended)

1. Install [Python extension](https://marketplace.visualstudio.com/items?itemName=ms-python.python)
2. Install [Jupyter extension](https://marketplace.visualstudio.com/items?itemName=ms-toolsai.jupyter)
3. Set Python interpreter: `Ctrl+Shift+P` → "Python: Select Interpreter" → Choose `venv`

**Recommended settings** (`.vscode/settings.json`):
```json
{
    "python.defaultInterpreterPath": "${workspaceFolder}/venv/Scripts/python.exe",
    "python.formatting.provider": "black",
    "python.linting.enabled": true,
    "python.linting.flake8Enabled": true,
    "editor.formatOnSave": true,
    "jupyter.widgetScriptSources": ["jsdelivr.com", "unpkg.com"]
}
```

### Cursor IDE

Same as VS Code - uses the same extension system.

---

## 🧪 Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=src --cov-report=html
```

---

## 🚨 Common Issues

### Issue: `pip install` fails on Windows

```bash
# Try upgrading pip first
python -m pip install --upgrade pip

# If SSL errors, try:
pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org -r requirements.txt
```

### Issue: OpenAI rate limits

The code includes automatic retry logic. If you hit rate limits:
1. Reduce batch size in config
2. Add delays between requests
3. Consider using GPT-3.5-Turbo for testing

### Issue: Memory errors with large datasets

1. Use chunked processing
2. Process in Google Colab (more RAM)
3. Reduce sample size for testing

---

## 📋 Setup Checklist

- [ ] Python 3.9+ installed
- [ ] Virtual environment created and activated
- [ ] Requirements installed
- [ ] `.env` file created with API keys
- [ ] OpenAI API key configured
- [ ] Directory structure created
- [ ] `verify_setup.py` runs successfully
- [ ] IDE configured with correct interpreter

---

## 🔗 Next Steps

After completing setup:

1. **Get Data Access**: See [DATA_ACCESS.md](DATA_ACCESS.md)
2. **Understand Methodology**: See [METHODOLOGY.md](METHODOLOGY.md)
3. **Start with Notebooks**: Open `notebooks/01_data_exploration.ipynb`

