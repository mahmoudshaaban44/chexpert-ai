# CheXpertAI - chest X-ray finding detection

Educational project: a multi-label deep-learning model for chest X-rays (CheXpert-small) with a Streamlit
application (analysis, results, Grad-CAM heat-maps, AI assistant).
**Not a medical device. Not for diagnosis or any clinical decision.**

## Files

| File | Purpose |
|---|---|
| `01_CheXpert_EDA.ipynb` | Understand the data: label states, imbalance, uncertainty, leakage checks, label selection |
| `02_CheXpertAI_Training.ipynb` | Data preparation, training with validation, evaluation, heat-map check, input guard, delivery check |
| `app.py` | Streamlit GUI: X-ray Analysis, Prediction Results, Grad-CAM, AI Chatbot |
| `config.py` | Paths, labels, training defaults, plain-language label descriptions |
| `data.py` | CSV reading, label policies, patient-level splits, preprocessing, dataset |
| `model.py` | Network, checkpoint I/O, prediction, Grad-CAM, input check |
| `train.py` | Training loop and all metrics |
| `chatbot.py` | Groq assistant (talks about findings and the user's result only) |
| `check_setup.py` | Checks your installation before you start |
| `.env.example` | Template for the Groq key (keep it empty; put the key in `.env`) |

`checkpoints/` and `outputs/` are created by notebook 02.

## How the application behaves

* **Only chest X-rays are analysed.** Two checks run on every upload: a picture check (colour photos and white pages are rejected) and a feature check learned from real X-rays in notebook 02. A rejected image shows no disease; an "Analyse anyway" box exists for exceptions.
* **Findings have two levels.** *Likely*: a clear sign. *Possible*: a weaker sign, tuned to catch most real cases so a present finding is not reported as absent. Everything else is "not detected".
* **The assistant talks about diseases and the user's result**: what a finding is, causes, symptoms, how it looks, when to see a doctor. It does not discuss code, settings or technical details, never diagnoses, and answers in the user's language (Arabic or English).
* The GUI shows no technical details of the model.

## Results (AUROC)

| Finding | Internal test | `valid.csv` |
|---|---|---|
| Enlarged Cardiomediastinum | 0.667 | 0.596 |
| Cardiomegaly | 0.858 | 0.748 |
| Lung Opacity | 0.712 | 0.908 |
| Edema | 0.833 | 0.911 |
| Consolidation | 0.742 | 0.909 |
| Atelectasis | 0.689 | 0.707 |
| Pneumothorax | 0.833 | 0.830 |
| Pleural Effusion | 0.869 | 0.928 |
| **Mean** | **0.775** | **0.817** |

`valid.csv` is small, so its figures are less certain. Plots and full metrics are in [`results/`](results/). Sample X-ray images are left out because of the CheXpert data use terms.

![Precision-recall curves](results/pr_internal_test.png)

## Data decisions

| Problem | Treatment |
|---|---|
| "No Finding" is not a disease | Not trained; used to pick clean healthy images |
| Rare labels (Pleural Other, Lung Lesion, Fracture) | Not trained (notebook 01, section 10). 8 labels are trained: the ones in `DEFAULT_LABELS` |
| Uncertain (-1) entries | Masked: ignored in the loss and every metric |
| Blank entries | Treated as negative |
| Class imbalance | Default: all frontal images, no re-balancing. Options in `config.py`: `pos_weight`, `label_quota` |
| Several images per patient | All splits by patient; identical images across splits are removed |
| Lateral views | Frontal only |
| `valid.csv` is tiny | Used only as an expert-labelled check, never for training or tuning |
| Non-X-ray pictures | Input guard (notebook 02, section 9.7) |
| Decision levels | "Likely" and "Possible" cut-offs per label, chosen on a separate tuning split |

## Windows setup (Python 3.10)

1. Create an environment in a normal folder (not OneDrive):
   ```
   cd C:\Projects\CheXpertAI
   py -3.10 -m venv .venv
   .venv\Scripts\activate
   python -m pip install --upgrade pip
   ```
2. `nvidia-smi` must work. Install PyTorch with CUDA first (command from https://pytorch.org/get-started/locally/), e.g.
   `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`
3. `pip install -r requirements.txt`
4. Dataset folder (default `data\` inside the project, containing `train.csv`, `valid.csv`, `train\`, `valid\`). Other folder: edit `DATA_ROOT` in `config.py` or `set CHEXPERT_ROOT=E:\other\folder`.
5. `python check_setup.py` - every line should be `[ OK ]` (no checkpoint or key yet is fine).
6. Chatbot key: `copy .env.example .env`, write your key after `GROQ_API_KEY=`. The key is read only from `.env` or Streamlit secrets. If the default model is rejected, set `GROQ_MODEL=` in `.env`.

## Run

1. `jupyter notebook`, open `01_CheXpert_EDA.ipynb`, Run All.
2. Open `02_CheXpertAI_Training.ipynb`, edit only the settings cell if needed, Restart and Run All. Defaults: all frontal images, up to 15 epochs, Early Stopping after 3 epochs without improvement; batch size and workers are chosen from your GPU and CPU. An interrupted run resumes when the training cell is run again. "CUDA out of memory": lower `cfg.batch_size`. Windows multiprocessing errors: `cfg.num_workers = 0`.
3. Start the application with the Python of the environment, from the project folder:
   ```
   python -m streamlit run app.py
   ```
   Open http://localhost:8501. After re-training, refresh the page.

## What to hand in
The project folder without the dataset and without `.env`; with `checkpoints/best_model.pth` and `outputs/` after training.

## Tested and not tested

Tested on synthetic CheXpert-style data, CPU only: both notebooks run top to bottom; leakage assertions; masked loss; checkpoint save/load; the picture check and decision levels (unit checks); the GUI in a headless browser; the assistant's instructions and retrieved knowledge searched for technical words; model fallback and error messages with a mocked Groq client.

**Not tested - needs your machine:** real CheXpert images, GPU speed and memory, real accuracy figures (they come from notebook 02 after training), how often the input guard wrongly rejects real X-rays (notebook 02 section 9.7 measures it), and the real Groq model's answers.

## Limitations
* Training labels come from an automatic report labeler and contain noise; `valid.csv` is small.
* Grad-CAM shows where the network looked, not proof of where a disease is; notebook 02 checks how faithful it is.
* Results come from one dataset and do not generalise to other hospitals without validation.
* Some findings (e.g. Enlarged Cardiomediastinum, Lung Opacity) are recognised less reliably than others.
