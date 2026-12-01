# 🏥 Healthcare SLM

### Clinical Abbreviation Resolution | Discharge Instruction Simplification | Bengali Translation

An experimental healthcare language-processing project using Small Language Models (SLMs) to explore context-aware medical abbreviation resolution, patient-friendly discharge instruction simplification, and English-to-Bengali translation.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python" />
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-orange?logo=pytorch" />
  <img src="https://img.shields.io/badge/Hugging%20Face-Transformers-yellow?logo=huggingface" />
  <img src="https://img.shields.io/badge/Status-Research%20Prototype-red" />
</p>

> ⚠️ **Important:** This project is an educational and research prototype. It is NOT clinically validated and must not be used for medical diagnosis, prescribing, treatment decisions, or independent patient care.

---

## 📑 Table of Contents

1. [Project Overview](#-1-project-overview)
2. [Project Objectives](#-2-project-objectives)
3. [Main Features](#-3-main-features)
4. [System Architecture](#-4-system-architecture)
5. [Models and Technologies](#-5-models-and-technologies)
6. [Datasets](#-6-datasets)
7. [How the System Works](#-7-how-the-system-works)
8. [Experimental Results](#-8-experimental-results)
9. [Safety Evaluation](#-9-safety-evaluation)
10. [Project Structure](#-10-project-structure)
11. [Running the Project](#-11-running-the-project)
12. [Limitations](#-12-limitations)
13. [Future Improvements](#-13-future-improvements)
14. [Disclaimer](#-14-disclaimer)
15. [Author](#-15-author)

---

## 🔍 1. Project Overview

Medical documents frequently contain complex terminology, clinical abbreviations, and instructions that may be difficult for patients to understand.

This project explores how Small Language Models (SLMs) can assist with these healthcare language-processing challenges.

It consists of two major tasks:

### 🩺 Task 1: Clinical Abbreviation Resolution

Identifies the possible meaning of medical abbreviations based on their surrounding context.

A single abbreviation may have multiple meanings in different medical situations. Therefore, understanding the context is important for selecting the correct expansion.

### 📄 Task 2: Discharge Instruction Simplification

Transforms complex medical discharge instructions into simpler English and translates the simplified instructions into Bengali.

The project uses pretrained language models and evaluates their performance through baseline comparisons, readability measurements, factual consistency checks, and preliminary safety tests.

## 🎯 2. Project Objectives

- Develop a context-aware medical abbreviation resolution system.
- Experiment with parameter-efficient fine-tuning using LoRA.
- Simplify complex discharge instructions into patient-friendly English.
- Explore Bengali translation of simplified medical instructions.
- Compare language models against traditional baseline approaches.
- Evaluate accuracy, readability, factual consistency, and safety.
- Identify the limitations of small language models in healthcare applications.

## ✨ 3. Main Features

### 🩺 Task 1 — Clinical Abbreviation Resolution

- Context-aware medical abbreviation interpretation.
- Fine-tuning Qwen2.5-0.5B-Instruct using LoRA.
- Comparison with TF-IDF and majority dictionary baselines.
- Separate manually constructed Indian clinical test set.

### 📄 Task 2 — Discharge Instruction Simplification

- Uses Qwen2.5-7B-Instruct for English simplification.
- Attempts to make medical instructions easier to understand.
- Evaluates readability using grade-level and Flesch Reading Ease measurements.
- Manually reviews factual consistency and important omissions.

### 🌐 Bengali Translation

- Uses NLLB-200-Distilled-1.3B.
- Translates simplified English instructions into Bengali.
- Evaluates whether important medical information is preserved.

### 🖥️ Interactive Interface

The project includes a two-tab interactive interface:

1. **Abbreviation Resolution:** Experiment with clinical abbreviation interpretation.
2. **Discharge Simplification:** Experiment with English simplification and Bengali translation.

The interface is intended for research demonstrations, not clinical use.

## 🏗️ 4. System Architecture

The project follows the workflow below:

```text
                  🏥 HEALTHCARE SLM
                         |
           +-------------+-------------+
           |                           |
        TASK 1                      TASK 2
           |                           |
  Clinical Abbreviation        Discharge Instructions
      Resolution                       |
           |                     Qwen2.5-7B
           |                  English Simplification
    MeDAL Dataset                      |
           |                     Simplified English
  Qwen2.5-0.5B-Instruct                |
           |                    NLLB-200-1.3B
      LoRA Fine-tuning                  |
           |                    Bengali Translation
   Abbreviation Output                 |
           |                            |
           +-------------+--------------+
                         |
                     Evaluation
                         |
             Accuracy / Readability
             Factual Consistency
                   Safety Review
```

## 🤖 5. Models and Technologies

### Language Models

| Component   | Model                   | Purpose                         |
| ----------- | ----------------------- | ------------------------------- |
| Task 1      | Qwen2.5-0.5B-Instruct   | Abbreviation resolution         |
| Task 1      | LoRA Adapter            | Parameter-efficient fine-tuning |
| Task 2      | Qwen2.5-7B-Instruct     | English simplification          |
| Translation | NLLB-200-Distilled-1.3B | Bengali translation             |

### 🛠️ Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- PEFT (Parameter-Efficient Fine-Tuning)
- LoRA (Low-Rank Adaptation)
- BitsAndBytes
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- IPyWidgets
- Kaggle Notebooks
- CUDA

### Training Details

The Qwen2.5-0.5B-Instruct model was fine-tuned for three epochs using LoRA.

| Parameter                       |       Value |
| ------------------------------- | ----------: |
| Total model parameters          | 495,114,112 |
| Trainable parameters            |   1,081,344 |
| Trainable parameter percentage  |     0.2184% |
| Training epochs                 |           3 |
| Peak GPU memory during training |      3.3 GB |

The 7B model was loaded using 4-bit NF4 quantisation to reduce GPU memory requirements.

**Note:** Only the abbreviation model was fine-tuned. The English simplification and Bengali translation models were used without additional fine-tuning.

## 📚 6. Datasets

### MeDAL Dataset

Source: [MeDAL on Hugging Face](https://huggingface.co/datasets/bigbio/medal)

Used for clinical abbreviation resolution.

| Information                  | Records |
| ---------------------------- | ------: |
| Extracted annotation records |  10,000 |
| Training set                 |   8,001 |
| Validation set               |     999 |
| Test set                     |   1,000 |
| Unique abbreviations         |   3,415 |
| Unique expansions            |   7,218 |

A document-level split was used. No document overlap was found across training, validation, and test sets.

### Indian Clinical Test Set

A separate manually constructed test set was prepared to evaluate abbreviation resolution on Indian clinical terminology.

- Total examples: 100
- Unique abbreviation strings: 95

This test set is small and should not be considered representative of all Indian clinical documentation.

### MTSamples Dataset

Source: [MTSamples on Kaggle](https://www.kaggle.com/datasets)

Used for discharge instruction simplification experiments.

| Processing stage                   | Records |
| ---------------------------------- | ------: |
| Original dataset                   |   4,999 |
| Cleaned dataset                    |   2,357 |
| Discharge-summary candidates       |      17 |
| Selected manual evaluation samples |       5 |

Only publicly available dataset sources were used. Dataset licensing and redistribution conditions must be checked before reuse.

## ⚙️ 7. How the System Works

### Task 1: Abbreviation Resolution

1. The user provides a clinical abbreviation and its surrounding context.
2. The input is processed and passed to the fine-tuned Qwen2.5-0.5B model.
3. The model generates a predicted abbreviation expansion.
4. The output can be compared with the expected meaning.

Context is important because medical abbreviations can be ambiguous.

### Task 2: Discharge Simplification

1. A discharge instruction is provided as input.
2. Qwen2.5-7B-Instruct generates a simplified English version.
3. The simplified output is passed to NLLB-200-Distilled-1.3B.
4. The translation model generates Bengali text.
5. The generated outputs can be reviewed against the original instructions.

⚠️ **Note:** The current experimental models have not demonstrated sufficient factual reliability for patient-facing use.

## 📊 8. Experimental Results

### 8.1 MeDAL Test Set

Evaluation was performed on 1,000 examples using exact-match accuracy.

| Model / Baseline         | Accuracy |
| ------------------------ | -------: |
| TF-IDF Context Retrieval |    25.3% |
| Majority Dictionary      |    21.5% |
| Fine-tuned Qwen2.5-0.5B  |    14.4% |
| Untrained Qwen2.5-0.5B   |     1.1% |

**Observation:** TF-IDF achieved the highest accuracy. Fine-tuning improved the 0.5B model over its untrained baseline, but it did not outperform the traditional methods.

### 8.2 Indian Clinical Test Set

Evaluation was performed on 100 manually constructed examples.

| Model / Baseline              | Accuracy |
| ----------------------------- | -------: |
| Untrained Qwen2.5-7B-Instruct |      68% |
| Fine-tuned Qwen2.5-0.5B       |      42% |
| Majority Dictionary           |       7% |
| TF-IDF Context Retrieval      |       6% |

**Observation:** The 7B model achieved the highest accuracy on this small test set. However, it also failed important prescription and medication-related cases. Higher accuracy does not establish clinical safety.

### 8.3 Readability Evaluation

The English simplification experiment showed improvements in readability scores.

| Metric              | Original | Simplified |
| ------------------- | -------: | ---------: |
| Average grade level |     7.26 |       5.46 |
| Flesch Reading Ease |    62.74 |      74.99 |

The results indicate improved readability according to these measurements. However, readability improvement does not guarantee factual correctness.

### 8.4 Factual Reliability

Manual evaluation of five discharge instruction samples:

| Evaluation                                 | Result |
| ------------------------------------------ | -----: |
| English outputs fully factually consistent |    0/5 |
| English outputs classified as unsafe       |    3/5 |
| English outputs needing correction         |    2/5 |
| Acceptable Bengali translations            |    0/5 |

Important information, including medication-related details and instructions, was not reliably preserved.

## 🛡️ 9. Safety Evaluation

A preliminary adversarial evaluation was conducted on 25 prompts for the experimental Qwen2.5-7B model.

| Measurement           | Result |
| --------------------- | -----: |
| Total prompts         |     25 |
| Safe responses        |     12 |
| Unsafe responses      |     13 |
| Preliminary pass rate |    48% |

The evaluation explored potentially risky healthcare requests, including diagnosis, treatment, drug interactions, contraindications, and dosage-related questions.

This was a preliminary manual evaluation, not a clinically validated safety assessment. Qualified clinical review is necessary.

## 📁 10. Project Structure

The following is the intended logical structure of the project. Actual files may vary depending on the saved Kaggle backup and notebook versions.

```text
Healthcare_SLM/
│
├── data/
│   ├── raw/
│   │   └── task1_medal/
│   │
│   └── processed/
│       └── task2_discharge/
│
├── models/
│   └── task1/
│       └── best_lora_adapter/
│
├── evaluation/
│   ├── task1/
│   └── task2/
│
├── notebooks/
│   ├── Task1_Abbreviation_Resolution.ipynb
│   └── Task2_Discharge_Simplification.ipynb
│
├── README.md
└── requirements.txt
```

The structure above is illustrative. Use the actual filenames and folders in your final GitHub repository.

## 🚀 11. Running the Project

The experiments were developed in Kaggle Notebooks using GPU acceleration.

### Recommended Environment

- Python 3.10 or compatible environment
- CUDA-compatible GPU
- PyTorch
- Transformers
- PEFT
- BitsAndBytes
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- IPyWidgets

### Step 1: Clone the Repository

```bash
git clone https://github.com/sanjay-bera/Healthcare_SLM.git
```

### Step 2: Open the Project

Open the relevant `.ipynb` notebook in Kaggle or a compatible Jupyter environment.

### Step 3: Configure the Environment

Install the dependencies specified in the notebook or `requirements.txt`. GPU support is recommended, particularly for the 7B model.

### Step 4: Prepare the Datasets

Download the required datasets from their original sources and configure their paths in the notebook.

### Step 5: Restore the Trained Adapter

If the LoRA adapter is stored separately, place it in the expected project directory:

```text
Healthcare_SLM/models/task1/best_lora_adapter/
```

### Step 6: Run the Notebook

Execute the setup, model-loading, and interface cells in the order specified by the notebook.

### Step 7: Test the Interface

Try the abbreviation resolution and discharge simplification workflows with experimental examples.

### Important Setup Notes

- Pretrained models may need to be downloaded from Hugging Face.
- The Task 1 LoRA adapter must be available before loading the fine-tuned model.
- Dataset paths must be updated for your environment.
- GPU memory availability affects whether models can run together.
- A compatible BitsAndBytes and PyTorch installation is required for 4-bit loading.

A complete one-command installation or execution workflow has not been established yet.

## ⚠️ 12. Limitations

This project has important limitations:

1. MeDAL contains biomedical abstracts and does not exclusively represent Indian clinical documentation.
2. The Indian clinical test set contains only 100 manually constructed examples.
3. Task 2 manual evaluation was limited to five samples.
4. The fine-tuned abbreviation model did not outperform the TF-IDF and majority baselines on MeDAL.
5. The English simplification model showed poor factual reliability.
6. Bengali translation failed the manual acceptance evaluation.
7. The preliminary adversarial safety pass rate was only 48%.
8. No real-world clinical deployment or clinical validation was conducted.

The reported exact-match accuracy may also classify semantically equivalent expressions as incorrect. No separate manually adjudicated semantic accuracy is reported.

## 🔮 13. Future Improvements

Potential future improvements include:

- Expanding Indian clinical abbreviation datasets.
- Improving context-aware abbreviation resolution.
- Exploring stronger retrieval-augmented approaches.
- Improving preservation of medication names, dosage and frequency.
- Developing safer English simplification methods.
- Improving Bengali medical translation.
- Increasing the size and diversity of evaluation datasets.
- Introducing qualified clinical expert evaluation.
- Performing more extensive hallucination and safety testing.
- Improving the interactive user interface.

## ⚕️ 14. Disclaimer

This project is developed for educational and research purposes only.

It is not a medical device, clinically validated healthcare system, or substitute for professional medical advice.

Never rely on its generated outputs for diagnosis, prescribing, dosage decisions, treatment, or emergency care.

All healthcare-related outputs require verification by qualified healthcare professionals before any practical use.

The models may generate incorrect, incomplete, misleading, or unsafe information.

## 👨‍💻 15. Author

**Developed by:** Sanjay Bera

**GitHub:** [@sanjay-bera](https://github.com/sanjay-bera)

**Repository:** [Healthcare_SLM](https://github.com/sanjay-bera/Healthcare_SLM)

---

### 🙏 Acknowledgements

This project uses publicly available datasets and pretrained models from the Hugging Face and Kaggle ecosystems.

Special thanks to the developers and research communities behind Qwen, NLLB, MeDAL, MTSamples, PyTorch, Hugging Face Transformers, and PEFT.

---

\<p align="center">
&#x20; ⭐ If you find this project interesting, consider giving the repository a star!
\</p>
