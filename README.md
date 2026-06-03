# SeedScan Chatbot Evaluation Package

## Project Overview

The **SeedScan Chatbot Evaluation Package** contains the core inference engine, evaluation scripts, and model components required to run and test the SeedScan V7/V8 offline hybrid chatbot. It is built to provide accurate, science-based agricultural advice focused specifically on apple orchard health and disease diagnosis. This clean and self-contained package ensures reviewers and developers can evaluate the system's performance, diagnostic accuracy, and built-in out-of-scope (OOS) safety rails with minimal setup.

## Folder Structure

```
chatbot_evaluation_package/
├── model/                  # Contains the fine-tuned LoRA adapters (v6) for the SmolLM2-360M base model.
├── data/                   # Includes the master training dataset used for the project.
├── scripts/                # The main execution scripts:
│   └── cli_hybrid_chatbot.py     # Interactive terminal-based chat interface.
├── utils/                  # Core logic extensions, including the dynamic token manager.
├── requirements.txt        # Exact pinned dependencies to guarantee a reproducible environment.
└── README.md               # This documentation file.
```

## Execution Instructions

Follow the instructions below to set up your environment and run the chatbot.

### 1. Environment Setup (Recommended)

It is highly recommended to use a virtual environment or conda environment to avoid dependency conflicts. 

If using **Conda**:
```cmd
conda create -n seedscan_eval python=3.10 -y
conda activate seedscan_eval
```

If using **venv**:
```cmd
python -m venv venv
venv\Scripts\activate
```

### 2. Dependency Installation

First, install the correct version of PyTorch compatible with your CUDA version (CUDA 12.1 is recommended for this setup). 

```cmd
pip install torch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0 --index-url https://download.pytorch.org/whl/cu121
```

Next, install the required packages using the provided `requirements.txt` file. Navigate to the `chatbot_evaluation_package` directory in your terminal and run:

```cmd
pip install -r requirements.txt
```

### 3. Running the Chatbot

You can interact with the chatbot locally using the terminal interface. The script automatically handles loading the HuggingFace base model, attaching the local LoRA adapters, and applying the strict post-processing safety gates.

From the `chatbot_evaluation_package` directory, run:
```cmd
python scripts\cli_hybrid_chatbot.py
```

*Note: The first time you run this, it will automatically download the base model (`HuggingFaceTB/SmolLM2-360M-Instruct`) from Hugging Face.*


