"""Run once before the notebooks:  python check_setup.py
Checks packages, GPU, dataset folder, csv columns, a sample image, the Groq key (never printed) and the checkpoint."""
import importlib
import sys

ok_all = True


def report(ok, text, hint=""):
    global ok_all
    ok_all &= bool(ok)
    print(("[ OK ] " if ok else "[FAIL] ") + text + (f"\n         -> {hint}" if (hint and not ok) else ""))


print(f"Python {sys.version.split()[0]}")
for mod in ("torch", "torchvision", "numpy", "pandas", "PIL", "sklearn", "matplotlib", "tqdm", "psutil",
            "streamlit", "groq", "dotenv", "ipywidgets", "notebook"):
    try:
        importlib.import_module(mod)
        report(True, f"package {mod}")
    except ImportError:
        report(False, f"package {mod}", "pip install -r requirements.txt")

import torch  # noqa: E402

if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    report(True, f"GPU {p.name}, {p.total_memory / 2**30:.1f} GiB VRAM (CUDA {torch.version.cuda})")
else:
    report(False, "CUDA GPU not available (training would run on the CPU, very slowly)",
           "install the CUDA build of PyTorch first, see README step 3")

from config import ALL_LABELS, CHECKPOINT_PATH, DATA_ROOT  # noqa: E402
from data import resolve_path  # noqa: E402

report(DATA_ROOT.exists(), f"dataset folder {DATA_ROOT}", "edit DATA_ROOT in config.py or set the CHEXPERT_ROOT variable")
if DATA_ROOT.exists():
    import pandas as pd
    for name in ("train.csv", "valid.csv"):
        f = DATA_ROOT / name
        if not f.exists():
            report(False, f"{name} found", "the dataset folder must contain train.csv and valid.csv")
            continue
        df = pd.read_csv(f, nrows=50)
        missing = [c for c in ["Path", "Sex", "Age", "Frontal/Lateral", "AP/PA"] + ALL_LABELS if c not in df.columns]
        report(not missing, f"{name} has the expected columns", f"missing: {missing}")
        if name == "train.csv" and len(df):
            img = resolve_path(df["Path"].iloc[0])
            report(img.exists(), f"first image of train.csv is readable ({img})", "check that the image folders are next to the csv files")

from chatbot import get_api_key  # noqa: E402

print()
key = get_api_key()
print(("[ OK ] " if key else "[INFO] ") + ("Groq key found (value not shown)" if key else "no Groq key yet: the X-ray pages work, the chatbot needs .env (see README step 7)"))
print(("[ OK ] " if CHECKPOINT_PATH.exists() else "[INFO] ") + ("trained model found" if CHECKPOINT_PATH.exists() else "no trained model yet: run notebook 02 first"))
print("\nSetup looks good." if ok_all else "\nFix the [FAIL] items above, then run this script again.")
