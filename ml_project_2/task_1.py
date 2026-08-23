import torch
import torch.nn as nn
from torchvision import models, transforms
import numpy as np
from sklearn.metrics import accuracy_score
import os
import pickle
import random
import timm
from torch.utils.data import Dataset, DataLoader

# ── Paths ─────────────────────────────────────────────────
dataset_paths = [os.path.expanduser(f"~/all_important_files/pp/ml_mini_2/dataset/part_one_dataset/train_data/{i}_train_data.tar.pth") for i in range(1, 11)]
heldout_paths = [os.path.expanduser(f"~/all_important_files/pp/ml_mini_2/dataset/part_one_dataset/eval_data/{i}_eval_data.tar.pth") for i in range(1, 11)]

# ── Feature extractor (DINOv2) ────────────────────────────
def get_feature_extractor():
    model = timm.create_model('vit_base_patch14_dinov2', pretrained=True, num_classes=0)
    model.eval()
    return model

# ── Transform ─────────────────────────────────────────────
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((518, 518), interpolation=transforms.InterpolationMode.LANCZOS),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ── Load dataset ──────────────────────────────────────────
def load_dataset(path):
    data = torch.load(path, weights_only=False)
    images_key = 'data'
    labels_key = 'targets'
    if images_key not in data:
        raise KeyError(f"'{images_key}' key not found. Available keys: {data.keys()}")
    images = data[images_key]
    labels = data.get(labels_key, None)
    return images, labels

# ── Dataset wrapper ───────────────────────────────────────
class ImageDataset(Dataset):
    def __init__(self, images, transform):
        self.images = images
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.transform(self.images[idx])

# ── Feature extraction ────────────────────────────────────
def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def extract_features_in_batches(model, images, batch_size, device, seed=42):
    dataset = ImageDataset(images, transform)
    g = torch.Generator()
    g.manual_seed(seed)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=4,
        prefetch_factor=2,
        worker_init_fn=seed_worker,
        generator=g
    )
    features = []
    with torch.no_grad():
        for batch in dataloader:
            batch = batch.to(device, non_blocking=True)
            features.append(model(batch).cpu())
    return torch.cat(features)

# ── Compute prototypes (for D1, labeled) ─────────────────
def compute_prototypes(features, labels):
    prototypes = {}

    for label in torch.unique(labels):
        label = label.item()
        class_features = features[labels == label]
        prototypes[label] = class_features.mean(dim=0)

    # Pooled within-class covariance Σ
    N = len(features)
    D = features.shape[1]
    shared_cov = torch.zeros(D, D)

    for label, proto in prototypes.items():
        class_features = features[labels == label]
        diff = class_features - proto       # [n_k, D]
        shared_cov += diff.T @ diff         # [D, D]

    shared_cov /= (N - len(prototypes))     # unbiased estimate
    shared_cov += 1e-4 * torch.eye(D)      # regularization

    sigma_inv = torch.linalg.inv(shared_cov)
    return prototypes, sigma_inv

# ── Predict labels (Mahalanobis distance) ─────────────────
def predict_labels(features, prototypes, sigma_inv):
    predictions = []
    sigma_inv = sigma_inv.to(features.device)

    for feature in features:
        distances = {}
        for label, proto in prototypes.items():
            proto = proto.to(feature.device)
            diff = feature - proto
            dist = diff @ sigma_inv @ diff      # Mahalanobis
            distances[label] = dist.item()
        predictions.append(min(distances, key=distances.get))

    return torch.tensor(predictions)

# ── Update prototypes (for D2..D10, unlabeled) ────────────
def update_prototypes(old_prototypes, new_features, new_labels, alpha=0.5):
    # EMA update of prototype means
    for label in torch.unique(new_labels):
        label = label.item()
        class_features = new_features[new_labels == label]
        new_proto = class_features.mean(dim=0)
        if label in old_prototypes:
            old_prototypes[label] = alpha * old_prototypes[label] + (1 - alpha) * new_proto
        else:
            old_prototypes[label] = new_proto

    # Recompute covariance from new data only (can't use old data per problem rules)
    N = len(new_features)
    D = new_features.shape[1]
    shared_cov = torch.zeros(D, D)
    unique_labels = torch.unique(new_labels)

    for label in unique_labels:
        label = label.item()
        class_features = new_features[new_labels == label]
        proto = old_prototypes[label]
        diff = class_features - proto
        shared_cov += diff.T @ diff

    shared_cov /= max(N - len(unique_labels), 1)
    shared_cov += 1e-4 * torch.eye(D)

    # EMA update of covariance too
    if hasattr(update_prototypes, 'old_cov'):
        shared_cov = alpha * update_prototypes.old_cov + (1 - alpha) * shared_cov
    update_prototypes.old_cov = shared_cov

    # Use diagonal inverse (faster, avoids full inversion on updated cov)
    sigma_inv = torch.diag(1.0 / torch.diag(shared_cov))
    return old_prototypes, sigma_inv

# ── Evaluate ──────────────────────────────────────────────
def evaluate_model(features, labels, prototypes, sigma_inv):
    predictions = predict_labels(features, prototypes, sigma_inv)
    return accuracy_score(labels.cpu(), predictions.cpu())

# ── Main ──────────────────────────────────────────────────
def main():
    # ── Reproducibility ───────────────────────────────────
    SEED = 42
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    feature_extractor = get_feature_extractor().to(device)
    feature_extractor.eval()

    batch_size = 32
    accuracies = np.zeros((10, 10))     # accuracies[i, j] = f_{i+1} on D̂_{j+1}
    models_prototypes = []              # snapshots of f1..f10

    # ── Pre-extract ALL heldout features once (avoids re-extracting in inner loop) ──
    print("Pre-extracting all heldout features...")
    all_heldout_features = []
    all_heldout_labels   = []
    for j, hpath in enumerate(heldout_paths):
        try:
            heldout_images, heldout_labels = load_dataset(hpath)
        except KeyError as e:
            print(f"Error loading heldout {hpath}: {e}")
            return
        if heldout_labels is None:
            raise ValueError(f"Labels missing in heldout dataset {hpath}.")
        feats = extract_features_in_batches(feature_extractor, heldout_images, batch_size, device, SEED)
        all_heldout_features.append(feats)
        all_heldout_labels.append(torch.tensor(heldout_labels))
        print(f"  Heldout {j+1}/10 extracted.")

    # ── Main training loop ────────────────────────────────
    print("\nTraining started...")
    for i, dataset_path in enumerate(dataset_paths):
        print(f"\n--- Dataset D{i+1} ---")

        try:
            images, labels = load_dataset(dataset_path)
        except KeyError as e:
            print(f"Error loading dataset {dataset_path}: {e}")
            return

        # Extract features for current training dataset
        features = extract_features_in_batches(feature_extractor, images, batch_size, device, SEED)

        if i == 0:
            # D1 is labeled — compute prototypes directly
            if labels is None:
                raise ValueError("Labels are required for D1.")
            labels = torch.tensor(labels).to(features.device)
            prototypes, sigma_inv = compute_prototypes(features, labels)
            print(f"  f1 trained on D1 (labeled).")
        else:
            # D2..D10 are unlabeled — pseudo-label then update
            pseudo_labels = predict_labels(features, prototypes, sigma_inv)
            prototypes, sigma_inv = update_prototypes(prototypes, features, pseudo_labels, alpha=0.5)
            print(f"  f{i+1} updated from f{i} using pseudo-labels on D{i+1}.")

        # Snapshot current model
        models_prototypes.append(prototypes)

        # ── Evaluate f_{i+1} on D̂_1 ... D̂_{i+1} ─────────
        # Uses pre-cached features — no redundant re-extraction
        for j in range(i + 1):
            acc = evaluate_model(
                all_heldout_features[j],
                all_heldout_labels[j],
                prototypes,
                sigma_inv
            )
            accuracies[i, j] = acc
            print(f"  f{i+1} on D̂{j+1}: {acc:.4f}")

    # ── Save model (f10 = final prototypes + sigma_inv) ───
    save_path = os.path.expanduser('~/all_important_files/pp/ml_mini_2')

    model_state = {
        'prototypes': prototypes,
        'sigma_inv': sigma_inv,
        'all_snapshots': models_prototypes,   # f1..f10 snapshots
    }
    with open(os.path.join(save_path, 'plwp_model_task_1_final.pkl'), 'wb') as f:
        pickle.dump(model_state, f)
    print("\nModel (f10) saved.")

    # ── Save accuracy matrix ───────────────────────────────
    print("\nAccuracy Matrix (rows=f1..f10, cols=D̂1..D̂10):")
    print(accuracies)
    with open(os.path.join(save_path, 'vision_accuracies_task1_dinov2_plwp.pkl'), 'wb') as f:
        pickle.dump(accuracies, f)
    print("Accuracy matrix saved.")

if __name__ == "__main__":
    main()
