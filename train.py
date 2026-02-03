import os
import numpy as np
import pandas as pd
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import Wav2Vec2Model, Wav2Vec2Processor
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import seaborn as sns
from tqdm.auto import tqdm
import warnings
import random
warnings.filterwarnings('ignore')

# Set random seeds
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Configuration
DATA_ROOT = '/content/lexical-pronunciation'
BATCH_SIZE = 1024  # Tăng batch size cho contrastive learning
NUM_WORKERS = 2
TARGET_SR = 16000
MAX_DURATION = 5.0
NUM_EPOCHS = 20
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 2
GRADIENT_CLIP = 1.0
TSNE_SAMPLE_SIZE = 500

# Contrastive Learning hyperparameters
TEMPERATURE = 0.07  # Temperature for contrastive loss
PROJECTION_DIM = 128  # Dimension of projection head
CONTRASTIVE_WEIGHT = 0.5  # Weight for contrastive loss (0.5 means equal weight with CE)

# Tone mapping
TONE_MAPPING = {
    'sắc': 0,
    'hỏi': 1,
    'huyền': 2,
    'ngã': 3,
    'nặng': 4,
    'ngang': 5,
    'punc': 6,
}

LABEL_TO_TONE = {v: k for k, v in TONE_MAPPING.items()}
NUM_CLASSES = len(TONE_MAPPING)

# Colors for visualization
TONE_COLORS = {
    0: '#e74c3c',  # sắc - Red
    1: '#3498db',  # hỏi - Blue
    2: '#2ecc71',  # huyền - Green
    3: '#f39c12',  # ngã - Orange
    4: '#9b59b6',  # nặng - Purple
    5: '#1abc9c',  # ngang - Teal
    6: '#e67e22',  # punc - Dark orange
}


def is_valid_audio(file_path, min_duration=0.1):
    """Check if audio file is valid"""
    try:
        waveform, sr = librosa.load(file_path, sr=16000, duration=0.5)
        if len(waveform) < int(min_duration * sr):
            return False
        if np.abs(waveform).max() < 1e-6:
            return False
        return True
    except:
        return False


class VietnameseToneDataset(Dataset):
    """Dataset for Vietnamese tone pronunciation"""

    def __init__(self, root_dir, target_sr=16000, max_duration=3.0, split='train', test_size=0.2):
        self.root_dir = root_dir
        self.target_sr = target_sr
        self.max_duration = max_duration
        self.max_length = int(target_sr * max_duration)

        # Collect all samples
        self.samples = []
        self._collect_samples()

        # Split train/val
        if len(self.samples) > 0:
            train_samples, val_samples = train_test_split(
                self.samples,
                test_size=test_size,
                random_state=42,
                stratify=[s['label'] for s in self.samples]
            )

            if split == 'train':
                self.samples = train_samples
            else:
                self.samples = val_samples

        print(f"{split.upper()} set: {len(self.samples)} samples")
        self._print_distribution()

    def _collect_samples(self):
        """Collect all valid audio files"""
        print("Collecting and validating audio files...")
        invalid_count = 0

        for tone_folder in os.listdir(self.root_dir):
            folder_path = os.path.join(self.root_dir, tone_folder)

            if not os.path.isdir(folder_path):
                continue

            # Map folder to label
            if tone_folder == 'không dấu':
                label = TONE_MAPPING['ngang']
            elif tone_folder in TONE_MAPPING:
                label = TONE_MAPPING[tone_folder]
            else:
                continue

            # Collect .wav files
            for filename in os.listdir(folder_path):
                if filename.endswith('.wav'):
                    file_path = os.path.join(folder_path, filename)

                    if is_valid_audio(file_path):
                        self.samples.append({
                            'path': file_path,
                            'label': label,
                            'tone': LABEL_TO_TONE[label],
                            'filename': filename
                        })
                    else:
                        invalid_count += 1

        print(f"Found {len(self.samples)} valid samples, skipped {invalid_count} invalid files")

    def _print_distribution(self):
        """Print label distribution"""
        label_counts = {}
        for sample in self.samples:
            tone = sample['tone']
            label_counts[tone] = label_counts.get(tone, 0) + 1

        print("Label Distribution:")
        total = len(self.samples)
        for tone, count in sorted(label_counts.items()):
            percentage = count / total * 100
            print(f"  {tone:10s}: {count:4d} ({percentage:5.1f}%)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        try:
            # Load audio
            waveform, sr = librosa.load(sample['path'], sr=self.target_sr)

            # Pad or truncate
            if len(waveform) < self.max_length:
                waveform = np.pad(waveform, (0, self.max_length - len(waveform)))
            else:
                waveform = waveform[:self.max_length]

            return {
                'waveform': torch.FloatTensor(waveform),
                'label': sample['label'],
                'tone': sample['tone'],
                'filename': sample['filename']
            }

        except Exception as e:
            return {
                'waveform': torch.zeros(self.max_length),
                'label': sample['label'],
                'tone': sample['tone'],
                'filename': sample['filename']
            }


class SupervisedContrastiveLoss(nn.Module):
    """
    Supervised Contrastive Loss
    Cùng class (cùng thanh điệu) = positive pairs
    Khác class (khác thanh điệu) = negative pairs
    """
    def __init__(self, temperature=0.07):
        super(SupervisedContrastiveLoss, self).__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        """
        Args:
            features: [batch_size, projection_dim] - normalized embeddings
            labels: [batch_size] - class labels
        """
        batch_size = features.shape[0]

        # Normalize features
        features = F.normalize(features, dim=1)

        # Compute similarity matrix: [batch_size, batch_size]
        similarity_matrix = torch.matmul(features, features.T) / self.temperature

        # Create mask for positive pairs (same class)
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(features.device)

        # Mask out diagonal (self-similarity)
        logits_mask = torch.ones_like(mask).scatter_(1,
            torch.arange(batch_size).view(-1, 1).to(features.device), 0)
        mask = mask * logits_mask

        # Compute log probabilities
        exp_logits = torch.exp(similarity_matrix) * logits_mask
        log_prob = similarity_matrix - torch.log(exp_logits.sum(1, keepdim=True))

        # Compute mean of log-likelihood over positive pairs
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-6)

        # Loss is negative log-likelihood
        loss = -mean_log_prob_pos
        loss = loss.mean()

        return loss


class Wav2Vec2ContrastiveClassifier(nn.Module):
    """
    Wav2Vec2 model with Contrastive Learning
    - Encoder: Wav2Vec2 backbone
    - Projection head: For contrastive learning
    - Classification head: For supervised classification
    """

    def __init__(self, model_name='facebook/wav2vec2-base', num_classes=7,
                 projection_dim=128, freeze_feature_extractor=False):
        super(Wav2Vec2ContrastiveClassifier, self).__init__()

        # Load Wav2Vec2 model
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(model_name)

        if freeze_feature_extractor:
            self.wav2vec2.feature_extractor._freeze_parameters()
            print("Feature extractor frozen")

        hidden_size = self.wav2vec2.config.hidden_size

        # Encoder projection (shared representation)
        self.encoder = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        # Projection head for contrastive learning
        self.projection_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, projection_dim)
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

    def forward(self, input_values, return_all=False):
        # Extract Wav2Vec2 features
        outputs = self.wav2vec2(input_values)
        hidden_states = outputs.last_hidden_state

        # Average pooling
        pooled = hidden_states.mean(dim=1)  # [batch_size, hidden_dim]

        # Shared encoder
        encoded = self.encoder(pooled)  # [batch_size, 512]

        # Projection for contrastive learning
        projected = self.projection_head(encoded)  # [batch_size, projection_dim]

        # Classification logits
        logits = self.classifier(encoded)  # [batch_size, num_classes]

        if return_all:
            return logits, projected, encoded
        return logits, projected


def get_class_weights(dataset, num_classes):
    """Compute class weights for imbalanced dataset"""
    labels = np.array([sample['label'] for sample in dataset.samples])
    unique_labels = np.unique(labels)

    present_class_weights = compute_class_weight(
        class_weight='balanced',
        classes=unique_labels,
        y=labels
    )

    class_weights = np.ones(num_classes)
    for idx, label in enumerate(unique_labels):
        class_weights[label] = present_class_weights[idx]

    missing_classes = set(range(num_classes)) - set(unique_labels)
    if missing_classes:
        mean_weight = present_class_weights.mean()
        for label in missing_classes:
            class_weights[label] = mean_weight

    return torch.FloatTensor(class_weights)


def extract_features_for_tsne(model, dataloader, sample_size=None, device='cpu'):
    """Extract features for t-SNE visualization"""
    model.eval()
    all_features = []
    all_labels = []
    all_tones = []

    with torch.no_grad():
        for batch in dataloader:
            waveforms = batch['waveform'].to(device)
            labels = batch['label'].numpy()
            tones = batch['tone']

            # Extract encoded features (before projection/classification)
            _, _, features = model(waveforms, return_all=True)
            all_features.append(features.cpu().numpy())
            all_labels.extend(labels)
            all_tones.extend(tones)

            if sample_size and len(all_labels) >= sample_size:
                break

    features = np.vstack(all_features)

    if sample_size and len(all_labels) > sample_size:
        indices = np.random.choice(len(all_labels), sample_size, replace=False)
        features = features[indices]
        all_labels = [all_labels[i] for i in indices]
        all_tones = [all_tones[i] for i in indices]

    return features, all_labels, all_tones


def plot_tsne(features, labels, epoch, save_path, title_suffix=""):
    """Plot t-SNE visualization"""
    print(f"  Running t-SNE on {len(labels)} samples...")

    perplexity = min(30, (len(labels) - 1) // 3)
    tsne = TSNE(n_components=2, perplexity=perplexity, n_iter=300,
                random_state=42, verbose=0)
    features_2d = tsne.fit_transform(features)

    fig, ax = plt.subplots(figsize=(12, 10))

    for label in range(NUM_CLASSES):
        mask = np.array(labels) == label
        if mask.sum() > 0:
            tone_name = LABEL_TO_TONE[label]
            color = TONE_COLORS[label]

            ax.scatter(
                features_2d[mask, 0],
                features_2d[mask, 1],
                c=color,
                label=f"{tone_name} ({mask.sum()})",
                alpha=0.6,
                s=60,
                edgecolors='white',
                linewidth=0.5
            )

    ax.set_title(f't-SNE Visualization (Contrastive) - Epoch {epoch} {title_suffix}',
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('t-SNE Dimension 1', fontsize=11)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=11)
    ax.legend(title='Thanh điệu', fontsize=9, title_fontsize=10, loc='best')
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()

    print(f"  t-SNE saved to: {save_path}")


def get_lr(optimizer):
    """Get current learning rate"""
    for param_group in optimizer.param_groups:
        return param_group['lr']


def train_epoch(model, dataloader, ce_criterion, contrastive_criterion,
                optimizer, device, epoch, contrastive_weight=0.5):
    """
    Train for one epoch with combined loss
    Loss = (1 - α) * CrossEntropy + α * ContrastiveLoss
    """
    model.train()
    total_loss = 0
    total_ce_loss = 0
    total_cont_loss = 0
    all_preds = []
    all_labels = []

    pbar = tqdm(dataloader, desc=f"Training Epoch {epoch}")
    for batch_idx, batch in enumerate(pbar):
        waveforms = batch['waveform'].to(device)
        labels = batch['label'].to(device)

        optimizer.zero_grad()

        # Forward pass
        logits, projected = model(waveforms)

        # Cross-Entropy Loss
        ce_loss = ce_criterion(logits, labels)

        # Contrastive Loss
        cont_loss = contrastive_criterion(projected, labels)

        # Combined loss
        loss = (1 - contrastive_weight) * ce_loss + contrastive_weight * cont_loss

        # Backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
        optimizer.step()

        # Metrics
        total_loss += loss.item()
        total_ce_loss += ce_loss.item()
        total_cont_loss += cont_loss.item()

        preds = torch.argmax(logits, dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

        # Update progress bar
        current_lr = get_lr(optimizer)
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'ce': f'{ce_loss.item():.4f}',
            'cont': f'{cont_loss.item():.4f}',
            'lr': f'{current_lr:.2e}'
        })

    avg_loss = total_loss / len(dataloader)
    avg_ce_loss = total_ce_loss / len(dataloader)
    avg_cont_loss = total_cont_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)

    return avg_loss, avg_ce_loss, avg_cont_loss, accuracy


def validate(model, dataloader, ce_criterion, contrastive_criterion, device,
             contrastive_weight=0.5):
    """Validate model"""
    model.eval()
    total_loss = 0
    total_ce_loss = 0
    total_cont_loss = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validation", leave=False):
            waveforms = batch['waveform'].to(device)
            labels = batch['label'].to(device)

            logits, projected = model(waveforms)

            ce_loss = ce_criterion(logits, labels)
            cont_loss = contrastive_criterion(projected, labels)
            loss = (1 - contrastive_weight) * ce_loss + contrastive_weight * cont_loss

            total_loss += loss.item()
            total_ce_loss += ce_loss.item()
            total_cont_loss += cont_loss.item()

            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    avg_ce_loss = total_ce_loss / len(dataloader)
    avg_cont_loss = total_cont_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)

    return avg_loss, avg_ce_loss, avg_cont_loss, accuracy, all_preds, all_labels


def main():
    print("="*70)
    print("Contrastive Learning Vietnamese Tone Classification with Wav2Vec2")
    print("="*70)

    # Create output directories
    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('tsne_plots', exist_ok=True)
    os.makedirs('results', exist_ok=True)

    # Load datasets
    print("\nLoading datasets...")
    train_dataset = VietnameseToneDataset(DATA_ROOT, split='train', test_size=0.2)
    val_dataset = VietnameseToneDataset(DATA_ROOT, split='val', test_size=0.2)

    # Compute class weights
    print("\nComputing class weights...")
    class_weights = get_class_weights(train_dataset, NUM_CLASSES).to(device)
    print("Class weights:", class_weights.cpu().numpy())

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True if torch.cuda.is_available() else False,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True if torch.cuda.is_available() else False
    )

    # Initialize model
    print("\nInitializing Contrastive Wav2Vec2 model...")
    model = Wav2Vec2ContrastiveClassifier(
        model_name='facebook/wav2vec2-base',
        num_classes=NUM_CLASSES,
        projection_dim=PROJECTION_DIM,
        freeze_feature_extractor=False
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Model parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Projection dimension: {PROJECTION_DIM}")
    print(f"Temperature: {TEMPERATURE}")
    print(f"Contrastive weight: {CONTRASTIVE_WEIGHT}")

    # Loss functions
    ce_criterion = nn.CrossEntropyLoss(weight=class_weights)
    contrastive_criterion = SupervisedContrastiveLoss(temperature=TEMPERATURE)

    # Optimizer
    optimizer = optim.AdamW([
        {'params': model.wav2vec2.parameters(), 'lr': LEARNING_RATE * 0.1},
        {'params': model.encoder.parameters(), 'lr': LEARNING_RATE},
        {'params': model.projection_head.parameters(), 'lr': LEARNING_RATE},
        {'params': model.classifier.parameters(), 'lr': LEARNING_RATE}
    ], weight_decay=WEIGHT_DECAY)

    # Scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS, eta_min=1e-6
    )

    # Training history
    history = {
        'train_loss': [],
        'train_ce_loss': [],
        'train_cont_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_ce_loss': [],
        'val_cont_loss': [],
        'val_acc': [],
        'learning_rate': []
    }

    best_val_acc = 0.0
    patience = 0
    max_patience = 5

    print("\n" + "="*70)
    print("Starting Contrastive Training")
    print("="*70)

    # Training loop
    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{NUM_EPOCHS}")
        print("-" * 70)

        # Train
        train_loss, train_ce, train_cont, train_acc = train_epoch(
            model, train_loader, ce_criterion, contrastive_criterion,
            optimizer, device, epoch, CONTRASTIVE_WEIGHT
        )

        # Validate
        val_loss, val_ce, val_cont, val_acc, val_preds, val_labels = validate(
            model, val_loader, ce_criterion, contrastive_criterion,
            device, CONTRASTIVE_WEIGHT
        )

        # Update scheduler
        scheduler.step()
        current_lr = get_lr(optimizer)

        # Save history
        history['train_loss'].append(train_loss)
        history['train_ce_loss'].append(train_ce)
        history['train_cont_loss'].append(train_cont)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_ce_loss'].append(val_ce)
        history['val_cont_loss'].append(val_cont)
        history['val_acc'].append(val_acc)
        history['learning_rate'].append(current_lr)

        # Print metrics
        print(f"\nEpoch {epoch} Results:")
        print(f"  Train Loss: {train_loss:.4f} (CE: {train_ce:.4f}, Cont: {train_cont:.4f}) | Acc: {train_acc:.4f}")
        print(f"  Val Loss:   {val_loss:.4f} (CE: {val_ce:.4f}, Cont: {val_cont:.4f}) | Acc: {val_acc:.4f}")
        print(f"  Learning Rate: {current_lr:.2e}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
            }, 'checkpoints/best_contrastive_model.pt')
            print(f"  ✓ Best model saved! (Val Acc: {val_acc:.4f})")
        else:
            patience += 1
            print(f"  Patience: {patience}/{max_patience}")

        # Early stopping
        if patience >= max_patience:
            print(f"\n⚠ Early stopping triggered at epoch {epoch}")
            break

        # t-SNE visualization
        if epoch % 3 == 0 or epoch == 1:
            print(f"\nGenerating t-SNE visualization for epoch {epoch}...")
            features, labels, tones = extract_features_for_tsne(
                model, val_loader, sample_size=TSNE_SAMPLE_SIZE, device=device
            )
            plot_tsne(
                features, labels, epoch,
                f'tsne_plots/tsne_contrastive_epoch_{epoch:02d}.png',
                title_suffix=f"(Sampled {TSNE_SAMPLE_SIZE})"
            )

    print("\n" + "="*70)
    print("Training Completed!")
    print("="*70)

    # Load best model
    print("\nLoading best model for final evaluation...")
    checkpoint = torch.load('checkpoints/best_contrastive_model.pt')
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Best model from epoch {checkpoint['epoch']} loaded (Val Acc: {checkpoint['val_acc']:.4f})")

    # Final evaluation
    print("\nFinal evaluation on validation set...")
    val_loss, val_ce, val_cont, val_acc, val_preds, val_labels = validate(
        model, val_loader, ce_criterion, contrastive_criterion, device, CONTRASTIVE_WEIGHT
    )

    # Classification report
    unique_labels = sorted(set(val_labels))
    target_names = [LABEL_TO_TONE[i] for i in unique_labels]

    print("\n" + "="*70)
    print("Classification Report:")
    print("="*70)
    print(classification_report(val_labels, val_preds, labels=unique_labels,
                                target_names=target_names, zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(val_labels, val_preds, labels=unique_labels)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names)
    plt.title('Confusion Matrix (Contrastive Learning)', fontsize=14, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('results/confusion_matrix_contrastive.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("\nConfusion matrix saved to: results/confusion_matrix_contrastive.png")

    # Final t-SNE with full validation dataset
    print("\n" + "="*70)
    print("Generating FINAL t-SNE with FULL validation dataset...")
    print("="*70)
    features, labels, tones = extract_features_for_tsne(
        model, val_loader, sample_size=None, device=device
    )

    print(f"Running t-SNE on full dataset ({len(labels)} samples)...")
    perplexity = min(30, (len(labels) - 1) // 3)
    tsne = TSNE(n_components=2, perplexity=perplexity, n_iter=1000,
                random_state=42, verbose=1)
    features_2d = tsne.fit_transform(features)

    # Plot final t-SNE
    fig, ax = plt.subplots(figsize=(16, 12))

    for label in range(NUM_CLASSES):
        mask = np.array(labels) == label
        if mask.sum() > 0:
            tone_name = LABEL_TO_TONE[label]
            color = TONE_COLORS[label]

            ax.scatter(
                features_2d[mask, 0],
                features_2d[mask, 1],
                c=color,
                label=f"{tone_name} ({mask.sum()})",
                alpha=0.6,
                s=80,
                edgecolors='white',
                linewidth=0.5
            )

    ax.set_title('Final t-SNE Visualization - Contrastive Learning\nFull Validation Set',
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('t-SNE Dimension 1', fontsize=13)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=13)
    ax.legend(title='Thanh điệu (count)', fontsize=11, title_fontsize=12,
              loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig('results/final_tsne_contrastive_full.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\n✓ Final t-SNE saved to: results/final_tsne_contrastive_full.png")

    # Save coordinates
    df_tsne = pd.DataFrame({
        'tone': [LABEL_TO_TONE[l] for l in labels],
        'label': labels,
        'tsne_x': features_2d[:, 0],
        'tsne_y': features_2d[:, 1]
    })
    df_tsne.to_csv('results/final_tsne_contrastive_coordinates.csv', index=False)

    # Plot training curves
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    epochs_range = range(1, len(history['train_loss']) + 1)

    # Total Loss
    axes[0, 0].plot(epochs_range, history['train_loss'], 'b-', label='Train', linewidth=2)
    axes[0, 0].plot(epochs_range, history['val_loss'], 'r-', label='Val', linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Total Loss')
    axes[0, 0].set_title('Total Loss (CE + Contrastive)', fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # CE Loss
    axes[0, 1].plot(epochs_range, history['train_ce_loss'], 'b-', label='Train CE', linewidth=2)
    axes[0, 1].plot(epochs_range, history['val_ce_loss'], 'r-', label='Val CE', linewidth=2)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Cross-Entropy Loss')
    axes[0, 1].set_title('Cross-Entropy Loss', fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Contrastive Loss
    axes[1, 0].plot(epochs_range, history['train_cont_loss'], 'b-', label='Train Cont', linewidth=2)
    axes[1, 0].plot(epochs_range, history['val_cont_loss'], 'r-', label='Val Cont', linewidth=2)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Contrastive Loss')
    axes[1, 0].set_title('Contrastive Loss', fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Accuracy
    axes[1, 1].plot(epochs_range, history['train_acc'], 'b-', label='Train Acc', linewidth=2)
    axes[1, 1].plot(epochs_range, history['val_acc'], 'r-', label='Val Acc', linewidth=2)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].set_title('Accuracy', fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/training_curves_contrastive.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Save history
    df_history = pd.DataFrame(history)
    df_history.to_csv('results/training_history_contrastive.csv', index=False)

    print("\n" + "="*70)
    print("All Results Summary:")
    print("="*70)
    print(f"Best Validation Accuracy: {best_val_acc:.4f}")
    print(f"Final Validation Accuracy: {val_acc:.4f}")
    print(f"Total epochs trained: {len(history['train_loss'])}")
    print(f"\nContrastive Learning Hyperparameters:")
    print(f"  - Temperature: {TEMPERATURE}")
    print(f"  - Projection Dim: {PROJECTION_DIM}")
    print(f"  - Contrastive Weight: {CONTRASTIVE_WEIGHT}")
    print(f"\nFiles generated:")
    print(f"  - checkpoints/best_contrastive_model.pt")
    print(f"  - results/final_tsne_contrastive_full.png")
    print(f"  - results/confusion_matrix_contrastive.png")
    print(f"  - results/training_curves_contrastive.png")
    print("="*70)


if __name__ == '__main__':
    main()