"""Shared settings: paths, labels, preprocessing and training options (notebooks and GUI use the same values)."""
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Folder with train.csv, valid.csv and the image folders. Override: set CHEXPERT_ROOT=E:\other\folder
DATA_ROOT = Path(os.environ.get("CHEXPERT_ROOT", BASE_DIR / "data"))

CHECKPOINT_DIR = BASE_DIR / "checkpoints"
CHECKPOINT_PATH = CHECKPOINT_DIR / "best_model.pth"
RESUME_PATH = CHECKPOINT_DIR / "last_state.pth"
HISTORY_PATH = CHECKPOINT_DIR / "history.csv"
EVAL_SUMMARY_PATH = CHECKPOINT_DIR / "eval_summary.json"
OUTPUT_DIR = BASE_DIR / "outputs"

ARCH = "densenet121"
IMAGE_SIZE = 320
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

ALL_LABELS = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema",
    "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other",
    "Fracture", "Support Devices",
]
# Selected in 01_CheXpert_EDA.ipynb (section 10). Not trained: No Finding, Lung Lesion, Pleural Other, Fracture.
DEFAULT_LABELS = ["Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Edema", "Consolidation",
                  "Atelectasis", "Pneumothorax", "Pleural Effusion"]

# Pre-check on an uploaded picture: chest X-rays are grayscale and mostly dark or mid-grey.
MAX_SATURATION = 0.15     # mean colour saturation above this -> not an X-ray
MAX_WHITE = 0.50          # share of near-white pixels above this -> a page or screenshot, not an X-ray


@dataclass
class TrainConfig:
    labels: list = field(default_factory=lambda: list(DEFAULT_LABELS))
    frontal_only: bool = True
    uncertain_policy: str = "mask"       # "mask" | "ones" | "zeros"
    missing_policy: str = "zeros"        # "zeros" | "mask"
    tune_fraction: float = 0.05          # share of patients used for early stopping and decision levels
    test_fraction: float = 0.05          # share of patients kept as an internal test set
    max_tune_images: int = None          # None = the whole split
    max_test_images: int = None
    imbalance_mode: str = "none"         # "none" | "pos_weight" (all images) | "label_quota" (fixed images per label)
    images_per_label: int = 6000         # label_quota only
    healthy_images: int = 6000           # label_quota only
    pos_weight_clip: float = 10.0        # pos_weight only
    batch_size: int = 16
    num_workers: int = 2
    amp: bool = True
    epochs: int = 15
    lr: float = 1e-4
    weight_decay: float = 1e-4
    pretrained: bool = True
    resume: bool = True
    patience: int = 3
    min_delta: float = 1e-3
    seed: int = 42

    def as_dict(self):
        return asdict(self)


LABEL_INFO = {
    "No Finding": "No abnormality was reported for the study.",
    "Enlarged Cardiomediastinum": "A widened central chest shadow (heart and the space between the lungs).",
    "Cardiomegaly": "An enlarged heart.",
    "Lung Opacity": "An area of lung that looks whiter (denser) than normal; a broad finding with many possible causes.",
    "Lung Lesion": "A focal abnormality in the lung, such as a nodule or a mass.",
    "Edema": "Excess fluid in the lungs (pulmonary edema).",
    "Consolidation": "Lung air spaces filled with fluid, pus or other material, seen as a dense area.",
    "Pneumonia": "A lung infection suspected from the image.",
    "Atelectasis": "Partial collapse or incomplete expansion of part of the lung.",
    "Pneumothorax": "Air between the lung and the chest wall (a collapsed lung).",
    "Pleural Effusion": "Fluid between the lung and the chest wall.",
    "Pleural Other": "Other abnormalities of the pleura (the lining of the lung), such as thickening.",
    "Fracture": "A broken bone, for example a rib.",
    "Support Devices": "Medical devices such as tubes, lines or a pacemaker.",
}

# General educational background used by the assistant. Not advice for an individual.
LABEL_DETAILS = {
    "Enlarged Cardiomediastinum": {
        "what": "A widening of the central shadow of the chest, which holds the heart, the large blood vessels and the lymph nodes between the lungs.",
        "causes": "An enlarged heart, fluid around the heart, enlarged lymph nodes, problems of the main artery (aorta), masses, or simply how the X-ray was taken (lying down or a shallow breath can make it look wider).",
        "symptoms": "Depends on the cause: chest pain or breathlessness, or none at all.",
        "on_xray": "The area between the two lungs looks wider than usual.",
        "care": "A doctor usually compares with earlier images and may order a CT scan or heart tests.",
    },
    "Cardiomegaly": {
        "what": "An enlarged heart. On a frontal chest X-ray the heart shadow is wider than about half of the chest width.",
        "causes": "Long-standing high blood pressure, heart valve disease, heart muscle disease, coronary artery disease, heart failure, fluid around the heart, anaemia or thyroid disease. A lying-down X-ray can make a normal heart look larger.",
        "symptoms": "Breathlessness, tiredness, swollen legs, palpitations, or none at all.",
        "on_xray": "A large, wide heart shadow.",
        "care": "Doctors usually confirm it with an ultrasound of the heart (echocardiogram) and other heart tests.",
    },
    "Lung Opacity": {
        "what": "Any area of the lung that looks whiter (denser) than normal. It is a broad description, not a diagnosis.",
        "causes": "Infection such as pneumonia, fluid, bleeding, partial lung collapse, scarring, a mass or inflammation.",
        "symptoms": "Cough, fever, breathlessness, chest pain, or none at all.",
        "on_xray": "A hazy or solid white area within the lung.",
        "care": "A doctor interprets it together with symptoms and may repeat the X-ray or order a CT scan.",
    },
    "Edema": {
        "what": "Pulmonary edema: extra fluid in the air spaces and tissue of the lungs.",
        "causes": "Most often heart failure; also kidney failure, too much fluid in the body, severe infection, lung injury or high altitude.",
        "symptoms": "Breathlessness (often worse when lying flat), cough, sometimes frothy sputum, wheezing, tiredness.",
        "on_xray": "Hazy, fluffy whiteness spreading from the centre of both lungs, often with prominent blood vessels.",
        "care": "Sudden or severe breathlessness is an emergency; urgent medical care is needed.",
    },
    "Consolidation": {
        "what": "A part of the lung where air has been replaced by fluid, pus, blood or cells, so it looks solid.",
        "causes": "Most often pneumonia; also bleeding, inhaled stomach contents or other lung diseases.",
        "symptoms": "Fever, cough with sputum, chest pain when breathing, breathlessness.",
        "on_xray": "A dense white area, sometimes with dark branching airways visible inside it.",
        "care": "It needs a medical evaluation; treatment depends on the cause.",
    },
    "Pneumonia": {
        "what": "An infection of the lung tissue caused by bacteria, viruses or other germs.",
        "causes": "Infection with germs that reach the lungs; it is more serious in infants, older people and people with other illnesses.",
        "symptoms": "Fever, cough (often with phlegm), chest pain, breathlessness, tiredness.",
        "on_xray": "Usually a white patch in part of the lung, but the X-ray alone cannot confirm pneumonia.",
        "care": "A doctor decides using symptoms, examination and tests; treatment depends on the germ and severity.",
    },
    "Atelectasis": {
        "what": "Partial or complete collapse of part of the lung, so that area holds less air.",
        "causes": "A blocked airway (mucus plug, object, tumour), shallow breathing after surgery or when bedridden, or pressure from fluid or air around the lung.",
        "symptoms": "Often none when small; breathlessness or cough when large.",
        "on_xray": "A band-like or wedge-shaped white area, sometimes with nearby structures pulled toward it.",
        "care": "Often mild and temporary; a doctor decides whether treatment is needed.",
    },
    "Pneumothorax": {
        "what": "Air between the lung and the chest wall, which can make the lung partly or fully collapse.",
        "causes": "Chest injury, medical procedures, rupture of small air blisters in the lung (more common in tall young people and smokers) or lung disease.",
        "symptoms": "Sudden sharp chest pain and breathlessness.",
        "on_xray": "A dark area without lung markings at the edge of the chest, with the lung edge visible as a thin line.",
        "care": "A large or worsening pneumothorax is an emergency; urgent medical care is needed.",
    },
    "Pleural Effusion": {
        "what": "Fluid collected in the space between the lung and the chest wall.",
        "causes": "Heart failure, pneumonia, cancer, liver or kidney disease, a blood clot in the lung or inflammation.",
        "symptoms": "Breathlessness, chest pain when breathing in, dry cough; small amounts may cause none.",
        "on_xray": "A white area at the bottom of the chest with a curved upper edge that blunts the lower corner of the lung.",
        "care": "A doctor looks for the cause, sometimes with an ultrasound or by testing the fluid.",
    },
    "Support Devices": {
        "what": "Medical devices visible on the X-ray, such as breathing tubes, feeding tubes, central lines, chest drains, pacemakers or surgical clips. It is not a disease.",
        "causes": "A device usually means the person is being treated or monitored.",
        "symptoms": "Not applicable.",
        "on_xray": "Thin tubes, wires or small bright metal objects.",
        "care": "The care team checks that the device is in the right position.",
    },
    "Lung Lesion": {
        "what": "A focal abnormality in the lung such as a nodule or a mass.",
        "causes": "Old infection scars, benign growths, inflammation or cancer.",
        "symptoms": "Often none; sometimes cough, coughing blood or weight loss.",
        "on_xray": "A rounded white spot.",
        "care": "A doctor usually orders a CT scan to look at it more closely.",
    },
    "Fracture": {
        "what": "A broken bone visible on the X-ray, often a rib or the collarbone.",
        "causes": "Injury, a fall, an accident, severe coughing or weakened bones.",
        "symptoms": "Pain when breathing or moving, tenderness at the spot.",
        "on_xray": "A break or step in the outline of a bone. Many rib fractures are not visible on a chest X-ray.",
        "care": "A doctor examines the area and decides on further imaging or treatment.",
    },
    "Pleural Other": {
        "what": "Other abnormalities of the pleura (the thin lining around the lungs), such as thickening, scarring or calcified plaques.",
        "causes": "Past infection or inflammation, injury, or exposure to dust such as asbestos.",
        "symptoms": "Often none.",
        "on_xray": "Thickened or calcified lines along the edge of the lung.",
        "care": "A doctor decides whether further tests are needed.",
    },
}
