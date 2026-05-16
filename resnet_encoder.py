import argparse
import csv
import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from torchvision.transforms import v2
from PIL import Image

# Root folder for the archive-4 emotion dataset (CSV + DATASET/)
DATASET_ROOT = Path(__file__).resolve().parent / "archive-4"
CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
CLASSIFIER_CHECKPOINT = CHECKPOINT_DIR / "emotion_classifier.pt"
NUM_CLASSES = 7
NUM_EPOCHS = 10

# Device setup - works universally across CUDA, MPS, and CPU
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

# Larger batches use GPU memory well on Apple Silicon / CUDA; smaller on CPU-only.
BATCH_SIZE = 48 if device.type in ("mps", "cuda") else 24

# Throughput: Apple uses spawn; a modest worker count + persistence avoids per-epoch worker restart.
_NUM_LOADER_WORKERS = 0 if device.type == "cpu" else min(6, max(2, (os.cpu_count() or 6) - 1))
_TRAIN_DL_KWARGS: dict = {
    "batch_size": BATCH_SIZE,
    "shuffle": True,
    "pin_memory": device.type == "cuda",
    "drop_last": False,
}
_TEST_DL_KWARGS: dict = {
    "batch_size": BATCH_SIZE,
    "shuffle": False,
    "pin_memory": device.type == "cuda",
}
if _NUM_LOADER_WORKERS > 0:
    _TRAIN_DL_KWARGS.update(
        num_workers=_NUM_LOADER_WORKERS,
        persistent_workers=True,
        prefetch_factor=3,
    )
    _TEST_DL_KWARGS.update(
        num_workers=_NUM_LOADER_WORKERS,
        persistent_workers=True,
        prefetch_factor=3,
    )
else:
    _TRAIN_DL_KWARGS["num_workers"] = 0
    _TEST_DL_KWARGS["num_workers"] = 0

if device.type == "mps":
    torch.set_float32_matmul_precision("high")
elif device.type == "cuda":
    torch.backends.cudnn.benchmark = True


# CSV labels 1–7 follow RAF-DB basic emotions (same order as official 7-class split).
label_map = {
    1: "surprise",
    2: "fear",
    3: "disgust",
    4: "happy",
    5: "sad",
    6: "angry",
    7: "neutral",
}
# Model / CrossEntropy uses 0–6; map argmax output: idx_to_name[int(pred)]
idx_to_name = {i: label_map[i + 1] for i in range(NUM_CLASSES)}

train_transform = v2.Compose([
    v2.ToImage(),                                        # 1. always first
    v2.ToDtype(torch.uint8, scale=True),                 # 2. uint8 before spatial
    v2.RandomResizedCrop(size=(224, 224), antialias=True), # 3. augmentation
    v2.RandomHorizontalFlip(p=0.5),
    v2.RandomRotation(10),                      # 4. augmentation
    v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2), # 5. augmentation
    v2.ToDtype(torch.float32, scale=True),               # 6. float before normalize
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), # 7. always last
])

test_transform = v2.Compose([
    v2.ToImage(),                                        # 1. always first
    v2.ToDtype(torch.uint8, scale=True),                 # 2. uint8
    v2.Resize((224, 224), antialias=True),               # 3. resize
    v2.CenterCrop(224),                                  # 4. crop from center
    v2.ToDtype(torch.float32, scale=True),               # 5. float
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), # 6. normalize
])


class Archive4Dataset(Dataset):
    """Loads archive-4 from CSV labels and DATASET/{train|test}/{label}/ images."""

    def __init__(self, root: Path, split: str, transform):
        if split not in ("train", "test"):
            raise ValueError("split must be 'train' or 'test'")
        self.root = Path(root)
        self.split = split
        self.transform = transform
        csv_name = "train_labels.csv" if split == "train" else "test_labels.csv"
        csv_path = self.root / csv_name
        self.samples: list[tuple[Path, int]] = []
        with csv_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                name = row["image"].strip()
                label_csv = int(row["label"])
                img_path = self.root / "DATASET" / split / str(label_csv) / name
                self.samples.append((img_path, label_csv))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label_1_to_7 = self.samples[idx]
        image = Image.open(path).convert("RGB")
        image = self.transform(image)
        # CrossEntropyLoss expects class indices in [0, num_classes - 1]
        label = torch.tensor(label_1_to_7 - 1, dtype=torch.long)
        return image, label


train_dataset = Archive4Dataset(DATASET_ROOT, "train", train_transform)
test_dataset = Archive4Dataset(DATASET_ROOT, "test", test_transform)

train_loader = DataLoader(train_dataset, **_TRAIN_DL_KWARGS)
test_loader = DataLoader(test_dataset, **_TEST_DL_KWARGS)

class ResNet50Encoder(nn.Module):
    """ImageNet-pretrained ResNet-50 up to the global pool: [B, 3, 224, 224] -> [B, 2048]."""

    def __init__(self):
        super().__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        backbone.fc = nn.Identity()
        for p in backbone.parameters():
            p.requires_grad = False
        for p in backbone.layer4.parameters():
            p.requires_grad = True
        self.backbone = backbone
        self.to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

class EmotionClassifier(nn.Module):
    """Classifies emotions from ResNet-50 embeddings."""
    def __init__(self, NUM_CLASSES: int):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(2048,512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, NUM_CLASSES),
        )

    def forward(self,x):
        return self.head(x)


def save_classifier_checkpoint(
    encoder: nn.Module,
    classifier: nn.Module,
    path: Path,
    extra: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = {
        "encoder_state_dict": encoder.state_dict(),
        "classifier_state_dict": classifier.state_dict(),
        "num_classes": NUM_CLASSES,
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, path)
    print(f"Saved classifier weights to {path}", flush=True)


def load_classifier_checkpoint(
    encoder: nn.Module,classifier: nn.Module, path: Path, map_location: torch.device | str
) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"No checkpoint at {path}")
    payload = torch.load(path, map_location=map_location, weights_only=False)
    n = int(payload["num_classes"])
    if n != NUM_CLASSES:
        raise ValueError(f"Checkpoint num_classes={n} but NUM_CLASSES={NUM_CLASSES}")
    if "encoder_state_dict" in payload:
         encoder.load_state_dict(payload["encoder_state_dict"])

    classifier.load_state_dict(payload["classifier_state_dict"])
    return payload.get("extra", {})


@torch.no_grad()
def evaluate_loader(
    encoder: nn.Module,
    classifier: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> tuple[float, float, torch.Tensor]:
    """Returns mean cross-entropy loss, accuracy (%), confusion matrix [true, pred]."""
    encoder.eval()
    classifier.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).view(-1)
        embeddings = encoder(x)
        logits = classifier(embeddings)
        loss = criterion(logits, y)
        bs = y.size(0)
        total_loss += loss.item() * bs
        pred = logits.argmax(dim=1)
        correct += int((pred == y).sum().item())
        total += bs
        for ti, pi in zip(y.view(-1).tolist(), pred.tolist()):
            cm[ti, pi] += 1
    avg_loss = total_loss / max(total, 1)
    accuracy = 100.0 * correct / max(total, 1)
    return avg_loss, accuracy, cm


def format_confusion_matrix(cm: torch.Tensor, names: list[str]) -> str:
    c = cm.shape[0]
    col_w = max(7, max(len(n) for n in names) + 1)
    lines = []
    header = "true\\pred".ljust(col_w) + "".join(f"{names[j][:6]:>8}" for j in range(c))
    lines.append(header)
    lines.append("-" * len(header))
    for i in range(c):
        row = names[i][: col_w - 1].ljust(col_w) + "".join(f"{int(cm[i, j]):>8}" for j in range(c))
        lines.append(row)
    return "\n".join(lines)


@torch.no_grad()
def predict_image_path(
    image_path: Path,
    encoder: nn.Module,
    classifier: nn.Module,
    device: torch.device,
) -> tuple[int, str, torch.Tensor]:
    image = Image.open(image_path).convert("RGB")
    x = test_transform(image).unsqueeze(0).to(device)
    logits = classifier(encoder(x))
    probs = torch.softmax(logits[0], dim=0)
    pred_idx = int(probs.argmax().item())
    return pred_idx, idx_to_name[pred_idx], probs


def run_training(
    encoder: nn.Module,
    classifier: nn.Module,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> dict:
    n_train_batches = len(train_loader)
    log_every = max(1, n_train_batches // 12)
    last_epoch_stats: dict = {}

    for epoch in range(NUM_EPOCHS):
        encoder.eval()
        encoder.backbone.layer4.train()
        classifier.train()

        running_loss = 0.0
        n_batches = 0
        correct = 0
        total = 0
        for batch_idx, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).view(-1)

            optimizer.zero_grad(set_to_none=True)

            
            embeddings = encoder(x)
            outputs = classifier(embeddings)

            loss = criterion(outputs, y)
            with torch.no_grad():
                preds = outputs.argmax(dim=1)
                correct += int((preds == y).sum().item())
                total += int(y.size(0))
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            n_batches += 1

            if batch_idx == 1 or batch_idx % log_every == 0 or batch_idx == n_train_batches:
                avg_so_far = running_loss / n_batches
                acc_so_far = 100.0 * correct / max(total, 1)
                print(
                    f"Epoch {epoch + 1}/{NUM_EPOCHS} "
                    f"[{batch_idx}/{n_train_batches}] "
                    f"loss {avg_so_far:.4f} | acc {acc_so_far:.2f}%",
                    flush=True,
                )

        avg_loss = running_loss / max(n_batches, 1)
        accuracy = 100.0 * correct / max(total, 1)
        last_epoch_stats = {"train_loss": avg_loss, "train_accuracy": accuracy, "epoch": epoch + 1}
        print(
            f"--- Epoch {epoch + 1}/{NUM_EPOCHS} done: "
            f"train loss {avg_loss:.4f} | train accuracy {accuracy:.2f}% ---\n",
            flush=True,
        )
    return last_epoch_stats


def run_test_report(encoder: nn.Module, classifier: nn.Module) -> None:
    criterion = nn.CrossEntropyLoss()
    class_names = [idx_to_name[i] for i in range(NUM_CLASSES)]
    test_loss, test_acc, cm = evaluate_loader(
        encoder, classifier, test_loader, criterion, device, NUM_CLASSES
    )
    print(
        f"Test set — loss: {test_loss:.4f} | accuracy: {test_acc:.2f}%",
        flush=True,
    )
    print("Confusion matrix (rows=true, cols=predicted):", flush=True)
    print(format_confusion_matrix(cm, class_names), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train or evaluate emotion classifier (frozen ResNet-50 + head).",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Run full training (slow). Without this, a checkpoint skips training.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Load weights and run test metrics only (implies no training).",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Optional image path: print predicted emotion and probabilities.",
    )
    args = parser.parse_args()

    if args.train and args.eval_only:
        parser.error("Choose either --train or --eval-only, not both.")
    if args.eval_only and not CLASSIFIER_CHECKPOINT.is_file():
        parser.error(
            f"--eval-only requires {CLASSIFIER_CHECKPOINT} (train once or copy weights there)."
        )
    if (
        args.image is not None
        and not args.train
        and not CLASSIFIER_CHECKPOINT.is_file()
    ):
        parser.error(
            f"Missing {CLASSIFIER_CHECKPOINT}; run once with --train, or pass --train with --image."
        )

    n_train_batches = len(train_loader)
    print(
        f"Device: {device} | batch_size={BATCH_SIZE} | "
        f"loader_workers={_NUM_LOADER_WORKERS} | train batches/epoch={n_train_batches}",
        flush=True,
    )

    do_train = args.train
    if args.eval_only:
        do_train = False
    elif not CLASSIFIER_CHECKPOINT.is_file():
        print("No checkpoint found; will train then save.", flush=True)
        do_train = True
    elif not args.train:
        print(
            f"Found checkpoint {CLASSIFIER_CHECKPOINT}; skipping training. "
            "Use --train to retrain.",
            flush=True,
        )
        do_train = False

    print("Loading ResNet-50 (first run may download weights)...", flush=True)
    encoder = ResNet50Encoder().to(device)
    classifier = EmotionClassifier(NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()

    if do_train:
        optimizer = torch.optim.Adam([
            {"params": encoder.backbone.layer4.parameters(), "lr": 1e-5},
            {"params": classifier.parameters(), "lr": 1e-4},
        ])
        last = run_training(encoder, classifier, criterion, optimizer)
        save_classifier_checkpoint(encoder,classifier, CLASSIFIER_CHECKPOINT, extra=last)
    else:
        load_classifier_checkpoint(encoder,classifier, CLASSIFIER_CHECKPOINT, device)
        print(f"Loaded classifier from {CLASSIFIER_CHECKPOINT}", flush=True)

    run_test_report(encoder, classifier)

    if args.image is not None:
        p = args.image.expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(p)
        idx, name, probs = predict_image_path(p, encoder, classifier, device)
        print(f"\nImage: {p}", flush=True)
        print(f"Predicted: {name} (class index {idx})", flush=True)
        order = probs.argsort(descending=True).tolist()
        print("Top probabilities:", flush=True)
        for j in order:
            print(f"  {idx_to_name[j]:12} {probs[j].item():.4f}", flush=True)