import torch
import torch.nn as nn
from torchvision import models, transforms
import numpy as np
from sklearn.metrics import accuracy_score

# Paths for datasets and held-out datasets
dataset_paths = [f"C://Users//AK ENTERPRISES//Desktop//ML miniproject data set//dataset//part_one_dataset//train_data//{i}_train_data.tar.pth" for i in range(1, 11)]
heldout_paths = [f"C://Users//AK ENTERPRISES//Desktop//ML miniproject data set//dataset//part_one_dataset//eval_data//{i}_eval_data.tar.pth" for i in range(1, 11)]

# Feature extraction model using ConvNeXt Large
def get_feature_extractor():
    from torchvision.models import ConvNeXt_Large_Weights
    weights = ConvNeXt_Large_Weights.DEFAULT
    model = models.convnext_large(weights=weights)
    model.classifier = nn.Identity()  # Remove the classifier layer
    return model

# Load dataset from .pth file
def load_dataset(path):
    data = torch.load(path)  # Load the .pth file
    images_key = 'data'  # Key for the image data
    labels_key = 'targets'  # Key for the labels

    if images_key not in data:
        raise KeyError(f"'{images_key}' key not found in the dataset file. Available keys: {data.keys()}")
    
    images = data[images_key]
    labels = data.get(labels_key, None)  # Use None if labels are not available
    return images, labels

# Normalize images
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((224, 224)),  # ConvNeXt requires 224x224 input size
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Compute prototypes for labeled data
def compute_prototypes(features, labels):
    prototypes = {}
    for label in torch.unique(labels):
        label = label.item()
        class_features = features[labels == label]
        prototypes[label] = class_features.mean(dim=0)
    return prototypes

# Predict labels based on prototypes using Euclidean distance
def predict_labels(features, prototypes):
    predictions = []
    for feature in features:
        distances = {label: torch.norm(feature - proto) for label, proto in prototypes.items()}
        predicted_label = min(distances, key=distances.get)
        predictions.append(predicted_label)
    return torch.tensor(predictions)

# Update prototypes
def update_prototypes(old_prototypes, new_features, new_labels, alpha=0.5):
    for label in torch.unique(new_labels):
        label = label.item()
        class_features = new_features[new_labels == label]
        new_proto = class_features.mean(dim=0)
        if label in old_prototypes:
            old_prototypes[label] = alpha * old_prototypes[label] + (1 - alpha) * new_proto
        else:
            old_prototypes[label] = new_proto
    return old_prototypes

# Extract features in batches to avoid memory issues
def extract_features_in_batches(model, images, batch_size, device):
    features = []
    for i in range(0, len(images), batch_size):
        batch = images[i:i + batch_size]
        batch = torch.stack([transform(img) for img in batch]).to(device)
        with torch.no_grad():
            batch_features = model(batch).cpu()
        features.append(batch_features)
    return torch.cat(features)

# Evaluate model on a held-out dataset
def evaluate_model(features, labels, prototypes):
    predictions = predict_labels(features, prototypes)
    return accuracy_score(labels.cpu(), predictions.cpu())

# Main iterative process
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feature_extractor = get_feature_extractor().to(device)
    feature_extractor.eval()
    
    models_prototypes = []  # List to store prototypes for models f1, f2, ..., f10
    accuracies = np.zeros((10, 10))  # Accuracy matrix
    batch_size = 32  # Adjust this batch size as per your system's memory

    for i, dataset_path in enumerate(dataset_paths):
        # Load dataset
        try:
            images, labels = load_dataset(dataset_path)
        except KeyError as e:
            print(f"Error loading dataset {dataset_path}: {e}")
            return
        
        # Extract features in batches
        features = extract_features_in_batches(feature_extractor, images, batch_size, device)
        
        if i == 0:
            # Train f1 using D1
            if labels is None:
                raise ValueError("Labels are required for D1 (the first dataset).")
            labels = torch.tensor(labels).to(features.device)
            prototypes = compute_prototypes(features, labels)
        else:
            # Predict labels for Di using current model
            pseudo_labels = predict_labels(features, prototypes)
            # Update model using Di
            prototypes = update_prototypes(prototypes, features, pseudo_labels)

        # Save current prototypes as model fi
        models_prototypes.append(prototypes)

        # Evaluate on held-out datasets
        for j in range(i + 1):
            try:
                heldout_images, heldout_labels = load_dataset(heldout_paths[j])
            except KeyError as e:
                print(f"Error loading held-out dataset {heldout_paths[j]}: {e}")
                return

            # Extract held-out features in batches
            heldout_features = extract_features_in_batches(feature_extractor, heldout_images, batch_size, device)

            if heldout_labels is None:
                raise ValueError(f"Labels are required for held-out dataset {heldout_paths[j]}.")
            heldout_labels = torch.tensor(heldout_labels).to(features.device)

            accuracies[i, j] = evaluate_model(heldout_features, heldout_labels, prototypes)

    # Display the accuracy matrix
    print("Accuracy Matrix:")
    print(accuracies)

if __name__ == "__main__":
    main()
