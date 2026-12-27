
# Humanitarian Text Classification Using DAPT-BERTweet

A machine learning project for classifying humanitarian-related text into ten categories using BERTweet and Domain-Adaptive Pretraining BERTweet (DAPT-BERTweet).

## Project Overview

This project focuses on humanitarian text classification using Transformer-based language models.

Two models are implemented and compared:

1. **BERTweet** – A pretrained language model fine-tuned on the HumAID-all dataset.
2. **DAPT-BERTweet** – BERTweet further pretrained on CrisisLexT26 before being fine-tuned on HumAID-all.

The application allows users to enter English text and obtain classification predictions from both models.

## Classification Categories

The system supports ten humanitarian-related categories:

1. `caution_and_advice`
2. `displaced_people_and_evacuations`
3. `infrastructure_and_utility_damage`
4. `injured_or_dead_people`
5. `missing_or_found_people`
6. `not_humanitarian`
7. `other_relevant_information`
8. `requests_or_urgent_needs`
9. `rescue_volunteering_or_donation_effort`
10. `sympathy_and_support`

## Models

| Model | Description |
|---|---|
| BERTweet | Fine-tuned BERTweet model |
| DAPT-BERTweet | BERTweet adapted through domain-adaptive pretraining before fine-tuning |

The models are evaluated using Accuracy, Macro Precision, Macro Recall, Macro-F1, and other classification metrics.

## Dataset

This project uses:

- **HumAID-all** for supervised humanitarian text classification.
- **CrisisLexT26** for domain-adaptive pretraining.

Please refer to the original dataset sources and their respective licenses and usage conditions.

## Project Structure

```text
humanitarian-text-classification/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── src/
│   ├── __init__.py
│   └── predict.py
│
├── models/
│   ├── final/
│   │   ├── bertweet/
│   │   └── dapt_bertweet/
│   └── tokenizers/
│       ├── bertweet/
│       └── dapt_bertweet/
│
├── outputs/
│   └── reports/
│
└── data/
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/humanitarian-text-classification.git

cd humanitarian-text-classification
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

For GPU acceleration, install the PyTorch build compatible with your CUDA environment. Refer to the official PyTorch installation guide:

https://pytorch.org/get-started/locally/

### 4. Prepare model files

The trained model weights and tokenizer files are not included in this repository because of their size.

Place the model files in the following directories:

```text
models/
├── final/
│   ├── bertweet/
│   └── dapt_bertweet/
└── tokenizers/
    ├── bertweet/
    └── dapt_bertweet/
```

The directories must contain the corresponding Hugging Face model and tokenizer files.

## Running the Application

Run the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

Enter an English text and click **CLASSIFY TEXT** to obtain predictions from both models.

## Application Features

- Humanitarian text classification.
- BERTweet and DAPT-BERTweet prediction comparison.
- Confidence score display.
- Class probability details for all ten categories.
- GPU acceleration when CUDA is available.

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- Streamlit
- Scikit-learn

## Author

**Noviana Nur Aisyah**

Machine Learning II Project

## Acknowledgements

- BERTweet: https://github.com/VinAIResearch/BERTweet
- HumAID Dataset: https://huggingface.co/datasets/QCRI/HumAID-all/viewer/default/test
- Hugging Face: https://huggingface.co/
- Streamlit: https://streamlit.io/
