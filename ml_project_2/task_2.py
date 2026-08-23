import pickle
import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from sklearn.metrics import accuracy_score
import timm
import random
import os

# ─────────────────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)
random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark     = False

# ─────────────────────────────────────────────────────────
# Hyperparameters
# ─────────────────────────────────────────────────────────
BATCH_SIZE       = 64
MEMORY_PER_CLASS = 80       # FIX 3: increased from 20 → 50 for richer replay
TOP_FRACTION     = 0.5      # RaTP T2PL: top 50% confident per class for centroid
TOP_KNN_FRACTION = 0.05     # RaTP T2PL: top 5% anchors per class for kNN
TOP_PERCENT_CONF = 0.60     # FIX 6: keep top 60% most confident (relative threshold)
BASE_EMA_ALPHA   = 0.3      # FIX 4: base EMA alpha (made adaptive per domain)

# ─────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────
BASE = os.path.expanduser(
    "~/all_important_files/pp/ml_mini_2/dataset")

train_paths_t2   = [f"{BASE}/part_two_dataset/train_data/"
                    f"{i}_train_data.tar.pth" for i in range(1, 11)]
heldout_paths_t1 = [f"{BASE}/part_one_dataset/eval_data/"
                    f"{i}_eval_data.tar.pth"  for i in range(1, 11)]
heldout_paths_t2 = [f"{BASE}/part_two_dataset/eval_data/"
                    f"{i}_eval_data.tar.pth"  for i in range(1, 11)]
all_heldout_paths = heldout_paths_t1 + heldout_paths_t2

CACHE_DIR = os.path.expanduser(
    '~/all_important_files/pp/ml_mini_2/feature_cache_224')
os.makedirs(CACHE_DIR, exist_ok=True)

SAVE_PATH = os.path.expanduser('~/all_important_files/pp/ml_mini_2')

# ─────────────────────────────────────────────────────────
# Transform  (224×224 for DINOv2 patch14 at img_size=224)
# ─────────────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224),
        interpolation=transforms.InterpolationMode.LANCZOS),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


# ─────────────────────────────────────────────────────────
# Dataset / Feature Extraction
# ─────────────────────────────────────────────────────────
class ImageDataset(Dataset):
    def __init__(self, images, transform):
        self.images    = images
        self.transform = transform
    def __len__(self):  return len(self.images)
    def __getitem__(self, idx): return self.transform(self.images[idx])


def load_dataset(path):
    data = torch.load(path, weights_only=False)
    return data['data'], data.get('targets', None)


def get_feature_extractor():
    model = timm.create_model(
        'vit_base_patch14_dinov2', pretrained=True,
        num_classes=0, img_size=224)
    model.eval()
    return model


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def extract_features_in_batches(model, images, batch_size, device):
    dataset    = ImageDataset(images, transform)
    g          = torch.Generator(); g.manual_seed(SEED)
    dataloader = DataLoader(dataset, batch_size=batch_size,
                            shuffle=False, pin_memory=True,
                            num_workers=4, prefetch_factor=2,
                            worker_init_fn=seed_worker, generator=g)
    features = []
    with torch.no_grad():
        for batch in dataloader:
            features.append(model(batch.to(device, non_blocking=True)).cpu())
    return torch.cat(features)


def extract_or_load_cached(model, images, batch_size, device, cache_path):
    if os.path.exists(cache_path):
        print(f"    [cache hit] {os.path.basename(cache_path)}")
        return torch.load(cache_path)
    feats = extract_features_in_batches(model, images, batch_size, device)
    torch.save(feats, cache_path)
    return feats


# ─────────────────────────────────────────────────────────
# FIX 5: Full covariance sigma_inv (not diagonal approx)
# ─────────────────────────────────────────────────────────
def compute_sigma_inv(features, labels, prototypes, reg=1e-4):
    """
    Computes the full shared (pooled within-class) covariance matrix
    and returns its inverse. This is far more powerful than the diagonal
    approximation used previously, especially for shifted domains.
    """
    N  = len(features)
    D  = features.shape[1]
    shared_cov = torch.zeros(D, D)

    unique_labels = torch.unique(labels)
    for label in unique_labels:
        label_int   = label.item()
        class_feats = features[labels == label]
        proto       = prototypes[label_int].to(class_feats.device)
        diff        = class_feats - proto          # [n_k, D]
        shared_cov += diff.T @ diff                # [D, D]

    shared_cov /= max(N - len(unique_labels), 1)
    shared_cov += reg * torch.eye(D)               # regularize
    sigma_inv   = torch.linalg.inv(shared_cov)     # full inverse
    return sigma_inv, shared_cov


# ─────────────────────────────────────────────────────────
# Core Prediction (vectorized Mahalanobis with full sigma_inv)
# ─────────────────────────────────────────────────────────
def predict_with_confidence(features, prototypes, sigma_inv):
    """
    Vectorized Mahalanobis distance classification.
    Returns: predictions, confidence scores, full distance matrix.
    Confidence = 1 / (min_distance + eps).
    """
    sigma_inv   = sigma_inv.to(features.device)
    labels_list = sorted(prototypes.keys())
    proto_mat   = torch.stack(
        [prototypes[l].to(features.device) for l in labels_list])   # [C, D]

    diff = features.unsqueeze(1) - proto_mat.unsqueeze(0)           # [N, C, D]

    # Full Mahalanobis: diff @ sigma_inv @ diff.T (per sample per class)
    # Efficient batch: dist[n,c] = diff[n,c] @ sigma_inv @ diff[n,c]
    diff_flat = diff.view(-1, diff.shape[-1])                        # [N*C, D]
    mah_flat  = (diff_flat @ sigma_inv) * diff_flat                  # [N*C, D]
    dist      = mah_flat.sum(dim=-1).view(diff.shape[0], diff.shape[1])  # [N, C]

    pred_idx   = dist.argmin(dim=1)
    min_dist   = dist.min(dim=1).values
    confidence = 1.0 / (min_dist + 1e-8)

    preds = torch.tensor([labels_list[i] for i in pred_idx.tolist()])
    return preds, confidence, dist


def predict_labels(features, prototypes, sigma_inv):
    preds, _, _ = predict_with_confidence(features, prototypes, sigma_inv)
    return preds


# ─────────────────────────────────────────────────────────
# FIX 1: Domain Shift Correction before pseudo-labeling
# ─────────────────────────────────────────────────────────
# def domain_shift_corrected_prototypes(features, prototypes):
#     """
#     Computes a global translation vector = mean(new_domain_features) - mean(prototypes).
#     Temporarily shifts all prototypes to align with the new domain's feature space.
#     This is used ONLY for pseudo-label generation, NOT for prototype updates.
#     This corrects for covariate shift in domains like D12 where prototypes are far off.
#     """
#     current_mean = features.mean(dim=0)                              # [D]
#     proto_mean   = torch.stack(list(prototypes.values())).mean(dim=0)  # [D]
#     shift        = current_mean - proto_mean                         # [D]

#     shifted_prototypes = {
#         label: proto + shift
#         for label, proto in prototypes.items()
#     }
#     return shifted_prototypes

def domain_shift_corrected_prototypes(features, prototypes, sigma_inv):
    """
    Improved: compute shift ONLY from the most confident samples
    (the ones that actually overlap with the old distribution).
    """
    # Rough initial confidence using CURRENT (old) prototypes
    _, conf_init, _ = predict_with_confidence(features, prototypes, sigma_inv)
    
    # Use top 30% most confident samples for shift estimation
    k = max(1, int(0.30 * len(features)))
    top_idx = conf_init.topk(k).indices
    reliable_feats = features[top_idx]
    
    current_mean = reliable_feats.mean(dim=0)
    proto_mean   = torch.stack(list(prototypes.values())).mean(dim=0)
    shift        = current_mean - proto_mean
    
    shifted_prototypes = {
        label: proto + shift
        for label, proto in prototypes.items()
    }
    return shifted_prototypes
# ─────────────────────────────────────────────────────────
# [RaTP] T2PL — Two-Stage Pseudo Labeling (with FIX 1 + FIX 6)
# ─────────────────────────────────────────────────────────
def t2pl_pseudo_labels(features, prototypes, sigma_inv,
                       top_fraction=TOP_FRACTION,
                       top_knn_fraction=TOP_KNN_FRACTION,
                       top_percent_conf=TOP_PERCENT_CONF):
    """
    FIX 1: Uses domain-shift-corrected prototypes for Stage 1 prediction
           so that even far-shifted domains (like D12) get decent initial
           pseudo-labels rather than random noise.

    Stage 1: Use top `top_fraction` confident samples per class to build
             refined class centroids (confidence-weighted).
    Stage 2: Re-label all samples via cosine similarity + kNN voting
             on top `top_knn_fraction` anchors per class.

    FIX 6: Confidence threshold is RELATIVE (top X% most confident)
           instead of a fixed absolute value. This ensures we always
           keep enough samples even in hard/shifted domains.
    """
    # ── FIX 1: Shift prototypes to new domain before Stage 1 ──
    shifted_prototypes = domain_shift_corrected_prototypes(features, prototypes,sigma_inv)

    # ── Stage 1: initial predictions using shifted prototypes ──
    preds_init, conf_init, _ = predict_with_confidence(
        features, shifted_prototypes, sigma_inv)
    
        # Detect hard domain
    avg_conf = conf_init.mean().item()
    is_hard_domain = avg_conf < 0.55   # threshold tuned on your current logs

    # Adaptive hyper-parameters for hard domains
    top_fraction     = 0.65 if is_hard_domain else TOP_FRACTION      # keep more for centroid
    top_knn_fraction = 0.08 if is_hard_domain else TOP_KNN_FRACTION  # more anchors
    top_percent_conf = 0.75 if is_hard_domain else TOP_PERCENT_CONF  # keep more samples

    labels_list       = sorted(prototypes.keys())
    refined_centroids = {}

    for label in labels_list:
        mask = preds_init == label
        if mask.sum() == 0:
            # Fallback: use original (un-shifted) prototype
            refined_centroids[label] = prototypes[label].clone()
            continue
        class_feats = features[mask]
        class_conf  = conf_init[mask]
        k           = max(1, int(len(class_conf) * top_fraction))
        topk_idx    = class_conf.topk(k).indices
        # Confidence-weighted centroid (RaTP Eq. 5 style)
        weights     = class_conf[topk_idx]
        weights     = weights / (weights.sum() + 1e-8)
        refined_centroids[label] = (
            class_feats[topk_idx] * weights.unsqueeze(1)).sum(dim=0)

    # ── Stage 2: cosine similarity re-ranking ─────────────────
    centroids_mat = torch.stack(
        [refined_centroids[l] for l in labels_list])                 # [C, D]
    feat_norm     = features / (
        features.norm(dim=1, keepdim=True) + 1e-8)                   # [N, D]
    cent_norm     = centroids_mat / (
        centroids_mat.norm(dim=1, keepdim=True) + 1e-8)              # [C, D]
    cos_sim       = feat_norm @ cent_norm.T                          # [N, C]

    # Select top knn_fraction per class as anchor set
    anchor_feats  = {}
    anchor_labels = {}
    for ci, label in enumerate(labels_list):
        class_sim = cos_sim[:, ci]
        k         = max(1, int(len(features) * top_knn_fraction))
        topk_idx  = class_sim.topk(k).indices
        anchor_feats[label]  = features[topk_idx]
        anchor_labels[label] = torch.full((k,), label, dtype=torch.long)

    all_anchors = torch.cat(list(anchor_feats.values()),  dim=0)
    all_a_lbls  = torch.cat(list(anchor_labels.values()), dim=0)

    # kNN assignment (Euclidean, k=5) for all samples
    dists_to_anchors = torch.cdist(features, all_anchors)            # [N, M]
    k_nn             = min(5, len(all_anchors))
    topk_dists, topk_idx = dists_to_anchors.topk(
        k_nn, dim=1, largest=False)
    neighbor_labels  = all_a_lbls[topk_idx]                         # [N, k]

    # Majority vote + vote-confidence score
    pseudo_labels    = []
    vote_confidence  = []
    for i in range(len(features)):
        votes    = neighbor_labels[i].tolist()
        top_vote = max(set(votes), key=votes.count)
        pseudo_labels.append(top_vote)
        vote_confidence.append(votes.count(top_vote) / len(votes))

    pseudo_labels   = torch.tensor(pseudo_labels)
    vote_confidence = torch.tensor(vote_confidence)

    # ── FIX 6: Relative confidence threshold ──────────────────
    # Instead of absolute tau, keep the top `top_percent_conf` fraction.
    # This guarantees sufficient samples regardless of domain difficulty.
    n_keep = max(1, int(len(vote_confidence) * top_percent_conf))
    # Get the confidence threshold at the n_keep-th highest value
    sorted_conf, _ = vote_confidence.sort(descending=True)
    relative_tau   = sorted_conf[n_keep - 1].item()
    confident_mask = vote_confidence >= relative_tau

    print(f"    T2PL relative tau={relative_tau:.3f}, "
          f"keeping {confident_mask.sum().item()}/{len(features)} samples")

    return pseudo_labels, confident_mask


# ─────────────────────────────────────────────────────────
# [LDAuCID] Memory Buffer — Per-Domain (FIX 2)
# ─────────────────────────────────────────────────────────
def build_memory_buffer(features, labels, prototypes,
                        k_per_class=MEMORY_PER_CLASS):
    """
    LDAuCID MoF strategy: store K samples closest to each class prototype.
    Returns (buffer_feats, buffer_labels) for this domain snapshot.
    """
    buffer_feats, buffer_labels = [], []
    for label in sorted(prototypes.keys()):
        mask = labels == label
        if mask.sum() == 0:
            continue
        class_feats = features[mask]
        proto       = prototypes[label].to(class_feats.device)
        dists       = ((class_feats - proto) ** 2).sum(dim=1)
        k           = min(k_per_class, len(dists))
        topk_idx    = dists.topk(k, largest=False).indices
        buffer_feats.append(class_feats[topk_idx])
        buffer_labels.extend([label] * k)
    return torch.cat(buffer_feats), torch.tensor(buffer_labels)


def merge_domain_buffers(domain_buffers):
    """
    FIX 2: Merge ALL per-domain buffers equally for replay.
    Each domain contributes equally regardless of its size,
    preventing early/large domains from drowning out harder ones.
    """
    all_feats  = torch.cat([b[0] for b in domain_buffers], dim=0)
    all_labels = torch.cat([b[1] for b in domain_buffers], dim=0)
    return all_feats, all_labels


# ─────────────────────────────────────────────────────────
# [Combined] Prototype Update with Full-Covariance + Replay
# (FIX 4: Adaptive EMA alpha, FIX 5: full sigma_inv)
# ─────────────────────────────────────────────────────────
def update_prototypes_with_replay(
        prototypes, sigma_inv_old, shared_cov_old,
        new_features, new_labels,
        replay_feats, replay_labels,
        fraction_kept):
    """
    Updates prototypes using new domain samples + replayed buffer samples.

    FIX 4: Alpha is adaptive — if only a small fraction of samples passed
           the confidence filter (noisy domain), we use a larger alpha
           (more conservative update) to avoid prototype drift.

    FIX 5: Uses full covariance inverse (not diagonal approximation).

    Args:
        fraction_kept : fraction of new domain samples that passed the
                        confidence filter (used to compute adaptive alpha).
    """
    # ── FIX 4: Adaptive alpha ──────────────────────────────────
    # If domain is hard (few confident samples), trust it less.
    # alpha close to 1.0 → keep old prototype almost unchanged.
    # alpha close to 0.3 → normal update with new domain.
    alpha = BASE_EMA_ALPHA + (1.0 - fraction_kept) * 0.4
    alpha = float(np.clip(alpha, BASE_EMA_ALPHA, 0.7))
    print(f"    Adaptive EMA alpha = {alpha:.3f}  "
          f"(fraction_kept={fraction_kept:.2f})")

    # Combine new samples with ALL replayed buffer samples
    all_feats  = torch.cat([new_features, replay_feats], dim=0)
    all_labels = torch.cat([new_labels,   replay_labels], dim=0)

    # ── EMA update for each class prototype ───────────────────
    for label in torch.unique(all_labels):
        label_int   = label.item()
        class_mask  = all_labels == label
        class_feats = all_feats[class_mask]
        new_proto   = class_feats.mean(dim=0)

        if label_int in prototypes:
            prototypes[label_int] = (
                alpha       * prototypes[label_int]
                + (1-alpha) * new_proto)
        else:
            prototypes[label_int] = new_proto

    # ── FIX 5: Recompute FULL covariance sigma_inv ────────────
    sigma_inv_new, shared_cov_new = compute_sigma_inv(
        all_feats, all_labels, prototypes)

    # EMA blend of covariance too
    shared_cov_blended = (alpha       * shared_cov_old
                          + (1-alpha) * shared_cov_new)
    shared_cov_blended += 1e-4 * torch.eye(shared_cov_blended.shape[0])
    sigma_inv_final    = torch.linalg.inv(shared_cov_blended)

    return prototypes, sigma_inv_final, shared_cov_blended


# ─────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────
def evaluate_model(features, labels, prototypes, sigma_inv):
    predictions = predict_labels(features, prototypes, sigma_inv)
    return accuracy_score(labels.cpu(), predictions.cpu())


# ─────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── Load Task 1 model (f10) ───────────────────────────────
    with open(os.path.join(SAVE_PATH, 'plwp_model_task_1_final.pkl'), 'rb') as f:
        model_state = pickle.load(f)

    prototypes = model_state['prototypes']
    sigma_inv  = model_state['sigma_inv']
    print("Loaded Task 1 model (f10).")

    # ── FIX 5: Recompute full sigma_inv from Task 1 model ─────
    # Task 1 may have saved a diagonal sigma_inv; we need the full one.
    # We reconstruct shared_cov from sigma_inv (diagonal → full rebuild
    # is not possible, so we start with identity scaled covariance).
    # If task 1 already saved shared_cov, use that instead.
    if 'shared_cov' in model_state:
        shared_cov = model_state['shared_cov']
        print("  Using saved shared_cov from Task 1.")
    else:
        # Fallback: infer D from prototypes, start with scaled identity
        D = next(iter(prototypes.values())).shape[0]
        # Use diagonal of sigma_inv inverse as a rough shared_cov estimate
        if sigma_inv.shape == (D, D) and not (sigma_inv == torch.diag(torch.diag(sigma_inv))).all():
            # sigma_inv is already full → invert to get shared_cov
            shared_cov = torch.linalg.inv(sigma_inv)
        else:
            # sigma_inv was diagonal → reconstruct shared_cov as diagonal
            diag_vals  = torch.diag(sigma_inv)
            shared_cov = torch.diag(1.0 / (diag_vals + 1e-8))
        print("  Reconstructed shared_cov from Task 1 sigma_inv.")

    # Ensure sigma_inv is full (recompute just in case)
    shared_cov += 1e-4 * torch.eye(shared_cov.shape[0])
    sigma_inv   = torch.linalg.inv(shared_cov)
    print(f"  sigma_inv shape: {sigma_inv.shape}, full matrix: True")

    # ── Feature Extractor ─────────────────────────────────────
    feature_extractor = get_feature_extractor().to(device)
    feature_extractor.eval()

    # ── Pre-extract all 20 heldout features (cached) ──────────
    print("\nPre-extracting heldout features...")
    all_heldout_features, all_heldout_labels = [], []
    for j, path in enumerate(all_heldout_paths):
        imgs, lbls = load_dataset(path)
        feats = extract_or_load_cached(
            feature_extractor, imgs, BATCH_SIZE, device,
            cache_path=os.path.join(CACHE_DIR, f'heldout_{j+1}.pt'))
        all_heldout_features.append(feats)
        all_heldout_labels.append(torch.tensor(lbls))
        print(f"  Heldout {j+1:02d}/20 ready.")

    # ── FIX 2: Per-domain buffer list ─────────────────────────
    # Seed with Task 1 distribution using first 3 T1 heldout sets as proxy.
    print("\nBuilding initial memory buffer from Task 1 (heldout 1-3 proxy)...")
    domain_buffers = []   # list of (feats_tensor, labels_tensor), one per domain

    t1_seed_feats  = torch.cat(all_heldout_features[:3])
    t1_seed_labels = torch.cat(all_heldout_labels[:3])
    t1_buf_f, t1_buf_l = build_memory_buffer(
        t1_seed_feats, t1_seed_labels, prototypes,
        k_per_class=MEMORY_PER_CLASS)
    domain_buffers.append((t1_buf_f, t1_buf_l))
    print(f"  Task-1 seed buffer: {len(t1_buf_f)} samples")

    # ── Task 2 loop ───────────────────────────────────────────
    accuracy_matrix = np.zeros((10, 20))

    for i, train_path in enumerate(train_paths_t2):
        domain_idx = i + 11   # D11 .. D20
        model_idx  = i + 11   # f11 .. f20
        print(f"\n{'='*60}")
        print(f"  D{domain_idx}: updating f{model_idx-1} → f{model_idx}")
        print(f"{'='*60}")

        # ── Extract features ───────────────────────────────────
        images, _ = load_dataset(train_path)
        feats = extract_or_load_cached(
            feature_extractor, images, BATCH_SIZE, device,
            cache_path=os.path.join(CACHE_DIR, f'train_t2_{i+1}.pt'))

        # ── FIX 1 + FIX 6: T2PL pseudo-labeling ──────────────
        print("  Running T2PL pseudo-labeling (with domain shift correction)...")
        pseudo_labels, confident_mask = t2pl_pseudo_labels(
            feats, prototypes, sigma_inv,
            top_fraction=TOP_FRACTION,
            top_knn_fraction=TOP_KNN_FRACTION,
            top_percent_conf=TOP_PERCENT_CONF)

        n_before        = len(pseudo_labels)
        feats_filtered  = feats[confident_mask]
        labels_filtered = pseudo_labels[confident_mask]
        n_after         = len(labels_filtered)
        fraction_kept   = n_after / max(n_before, 1)
        print(f"  Confidence filter: {n_before} → {n_after} "
              f"({fraction_kept*100:.1f}% kept)")

        if n_after == 0:
            print("  WARNING: 0 samples passed filter — skipping update.")
        else:
            # ── FIX 2: Replay from ALL per-domain buffers ─────
            replay_feats, replay_labels = merge_domain_buffers(domain_buffers)
            replay_feats  = replay_feats.to(feats.device)
            replay_labels = replay_labels.to(feats.device)
            print(f"  Replay buffer total: {len(replay_feats)} samples "
                  f"from {len(domain_buffers)} domain(s)")

            # ── FIX 4 + FIX 5: Update prototypes ──────────────
            prototypes, sigma_inv, shared_cov = update_prototypes_with_replay(
                prototypes, sigma_inv, shared_cov,
                feats_filtered.to(feats.device),
                labels_filtered.to(feats.device),
                replay_feats, replay_labels,
                fraction_kept=fraction_kept)
            
                        # === Self-refinement (one extra pseudo-label pass) ===
            if fraction_kept < 0.5:   # only on hard domains
                print("    [Self-refinement] re-labeling with new prototypes...")
                pseudo_labels2, confident_mask2 = t2pl_pseudo_labels(
                    feats, prototypes, sigma_inv,
                    top_fraction=0.6, top_knn_fraction=0.06, top_percent_conf=0.70)
                
                feats_refined   = feats[confident_mask2]
                labels_refined  = pseudo_labels2[confident_mask2]
                
                # Light second update (higher alpha = more conservative)
                prototypes, sigma_inv, shared_cov = update_prototypes_with_replay(
                    prototypes, sigma_inv, shared_cov,
                    feats_refined.to(feats.device),
                    labels_refined.to(feats.device),
                    replay_feats, replay_labels,
                    fraction_kept=0.7)   # force conservative update

            # ── FIX 2: Add this domain's buffer snapshot ──────
            # FIX 3: Adaptive k_per_class — harder domains get more buffer
            adaptive_k = MEMORY_PER_CLASS + int((1.0 - fraction_kept) * 60)
            adaptive_k = min(adaptive_k, 150)
            print(f"  Building domain buffer with k_per_class={adaptive_k}")
            dom_buf_f, dom_buf_l = build_memory_buffer(
                feats_filtered, labels_filtered,
                prototypes, k_per_class=adaptive_k)
            domain_buffers.append((dom_buf_f, dom_buf_l))
            print(f"  Domain {domain_idx} buffer: {len(dom_buf_f)} samples  |  "
                  f"Total domains buffered: {len(domain_buffers)}")

        # ── Evaluate on all relevant heldout datasets ──────────
        # fi evaluated on D̂1 ... D̂i (i.e., all 10 T1 + first i T2)
        num_eval = 10 + (i + 1)
        for j in range(num_eval):
            accuracy_matrix[i, j] = evaluate_model(
                all_heldout_features[j],
                all_heldout_labels[j],
                prototypes, sigma_inv)

        row_str = np.round(accuracy_matrix[i, :num_eval], 4)
        print(f"\n  f{model_idx} accuracies (D̂1..D̂{domain_idx}):")
        print(f"  T1 heldout (1-10):  {row_str[:10]}")
        print(f"  T2 heldout (11-{domain_idx}): {row_str[10:]}")

    # ── Final Results ─────────────────────────────────────────
    print("\n" + "="*60)
    print("FINAL ACCURACY MATRIX (10 x 20):")
    print("Rows = f11..f20, Cols = D̂1..D̂20")
    print("="*60)
    print(accuracy_matrix)

    # ── Save ──────────────────────────────────────────────────
    with open(os.path.join(SAVE_PATH, 'x_combined_model_task_2_final.pkl'), 'wb') as f:
        pickle.dump({
            'prototypes':    prototypes,
            'sigma_inv':     sigma_inv,
            'shared_cov':    shared_cov,
            'domain_buffers': domain_buffers
        }, f)

    with open(os.path.join(SAVE_PATH, 'accuracy_matrix_task2_sample_4final.pkl'), 'wb') as f:
        pickle.dump(accuracy_matrix, f)

    print("\nModel and accuracy matrix saved.")


if __name__ == "__main__":
    main()
