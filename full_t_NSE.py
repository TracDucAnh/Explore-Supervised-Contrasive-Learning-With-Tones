import os
import numpy as np
import pandas as pd
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import Wav2Vec2Model
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split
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
CHECKPOINT_PATH = 'checkpoints/best_contrastive_model.pt'
OUTPUT_DIR = 'tsne_full_dataset_wav2vec2'
BATCH_SIZE = 32  # Lower batch size for feature extraction
NUM_WORKERS = 2
TARGET_SR = 16000
MAX_DURATION = 5.0
PROJECTION_DIM = 128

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

# Enhanced color palette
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

    def __init__(self, root_dir, target_sr=16000, max_duration=3.0, split='train', test_size=0.2, use_full_dataset=False):
        self.root_dir = root_dir
        self.target_sr = target_sr
        self.max_duration = max_duration
        self.max_length = int(target_sr * max_duration)

        # Collect all samples
        self.samples = []
        self._collect_samples()

        # Split train/val hoặc sử dụng toàn bộ dataset
        if use_full_dataset:
            # Sử dụng TOÀN BỘ dataset (train + val)
            print(f"FULL DATASET (train + val combined): {len(self.samples)} samples")
        elif len(self.samples) > 0:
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
            for param in self.wav2vec2.feature_extractor.parameters():
                param.requires_grad = False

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
        pooled = hidden_states.mean(dim=1)

        # Shared encoder
        encoded = self.encoder(pooled)

        # Projection for contrastive learning
        projected = self.projection_head(encoded)

        # Classification logits
        logits = self.classifier(encoded)

        if return_all:
            return logits, projected, encoded
        return logits, projected


def extract_all_features(model, dataloader, device='cpu'):
    """Extract features from entire dataset"""
    print("\nExtracting features from full dataset...")
    model.eval()

    all_features = []
    all_projected = []
    all_logits = []
    all_labels = []
    all_tones = []
    all_filenames = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting features"):
            waveforms = batch['waveform'].to(device)
            labels = batch['label'].numpy()
            tones = batch['tone']
            filenames = batch['filename']

            # Extract all representations
            logits, projected, encoded = model(waveforms, return_all=True)

            all_features.append(encoded.cpu().numpy())
            all_projected.append(projected.cpu().numpy())
            all_logits.append(logits.cpu().numpy())
            all_labels.extend(labels)
            all_tones.extend(tones)
            all_filenames.extend(filenames)

    features = np.vstack(all_features)
    projected = np.vstack(all_projected)
    logits = np.vstack(all_logits)

    print(f"Extracted features from {len(all_labels)} samples")
    print(f"  Encoded features shape: {features.shape}")
    print(f"  Projected features shape: {projected.shape}")
    print(f"  Logits shape: {logits.shape}")

    return {
        'features': features,
        'projected': projected,
        'logits': logits,
        'labels': all_labels,
        'tones': all_tones,
        'filenames': all_filenames
    }


def run_tsne_analysis(features, labels, perplexity=30, n_iter=1000):
    """Run t-SNE dimensionality reduction"""
    print(f"\nRunning t-SNE analysis...")
    print(f"  Input shape: {features.shape}")
    print(f"  Perplexity: {perplexity}")
    print(f"  Iterations: {n_iter}")

    # Adjust perplexity if needed
    n_samples = features.shape[0]
    perplexity = min(perplexity, (n_samples - 1) // 3)

    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        n_iter=n_iter,
        random_state=42,
        verbose=1,
        n_jobs=-1
    )

    features_2d = tsne.fit_transform(features)
    print(f"  Output shape: {features_2d.shape}")

    return features_2d


def plot_tsne_basic(features_2d, labels, save_path):
    """Basic t-SNE visualization with all points"""
    print(f"\n  Creating basic t-SNE visualization...")

    fig, ax = plt.subplots(figsize=(20, 16))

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
                s=100,
                edgecolors='white',
                linewidth=0.8
            )

    ax.set_title('t-SNE Visualization - Wav2Vec2 + Contrastive Learning\nFull Dataset (Train + Validation)',
                 fontsize=20, fontweight='bold', pad=20)
    ax.set_xlabel('t-SNE Dimension 1', fontsize=16, fontweight='bold')
    ax.set_ylabel('t-SNE Dimension 2', fontsize=16, fontweight='bold')
    ax.legend(title='Thanh điệu (count)', fontsize=14, title_fontsize=16,
              loc='best', framealpha=0.95, edgecolor='black', fancybox=True)
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)

    # Add info box
    n_samples = len(labels)
    info_text = f'Total samples: {n_samples}\nDataset: Full (Train + Val)\nModel: Wav2Vec2 + Contrastive'
    ax.text(0.02, 0.98, info_text, transform=ax.transAxes,
           fontsize=12, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7, edgecolor='black'))

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"  ✓ Saved to: {save_path}")


def plot_tsne_density(features_2d, labels, save_path):
    """t-SNE visualization with density contours"""
    print(f"\n  Creating density t-SNE visualization...")

    fig, axes = plt.subplots(2, 4, figsize=(28, 14))
    axes = axes.flatten()

    for idx, label in enumerate(range(NUM_CLASSES)):
        ax = axes[idx]
        mask = np.array(labels) == label

        if mask.sum() > 0:
            tone_name = LABEL_TO_TONE[label]
            color = TONE_COLORS[label]

            # Plot all points in gray
            ax.scatter(features_2d[:, 0], features_2d[:, 1],
                      c='lightgray', alpha=0.3, s=30, edgecolors='none')

            # Highlight current tone
            ax.scatter(features_2d[mask, 0], features_2d[mask, 1],
                      c=color, alpha=0.7, s=100,
                      edgecolors='white', linewidth=0.5,
                      label=f"{tone_name} ({mask.sum()})")

            # Add density contour
            try:
                from scipy.stats import gaussian_kde
                xy = features_2d[mask]
                if len(xy) > 3:
                    kde = gaussian_kde(xy.T)
                    x_min, x_max = features_2d[:, 0].min(), features_2d[:, 0].max()
                    y_min, y_max = features_2d[:, 1].min(), features_2d[:, 1].max()
                    xx, yy = np.mgrid[x_min:x_max:100j, y_min:y_max:100j]
                    positions = np.vstack([xx.ravel(), yy.ravel()])
                    density = np.reshape(kde(positions).T, xx.shape)
                    ax.contour(xx, yy, density, levels=3, colors=color, alpha=0.5, linewidths=2)
            except:
                pass

            ax.set_title(f'{tone_name} (n={mask.sum()})', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.set_xlabel('t-SNE Dim 1', fontsize=10)
            ax.set_ylabel('t-SNE Dim 2', fontsize=10)

    # Remove extra subplot
    if NUM_CLASSES < 8:
        fig.delaxes(axes[7])

    plt.suptitle('t-SNE Visualization by Tone - Individual Density Maps',
                fontsize=18, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"  ✓ Saved to: {save_path}")


def plot_tsne_with_centroids(features_2d, labels, save_path):
    """t-SNE visualization with class centroids"""
    print(f"\n  Creating t-SNE with centroids...")

    fig, ax = plt.subplots(figsize=(20, 16))

    centroids = {}

    for label in range(NUM_CLASSES):
        mask = np.array(labels) == label
        if mask.sum() > 0:
            tone_name = LABEL_TO_TONE[label]
            color = TONE_COLORS[label]

            # Plot points
            ax.scatter(
                features_2d[mask, 0],
                features_2d[mask, 1],
                c=color,
                label=f"{tone_name} ({mask.sum()})",
                alpha=0.5,
                s=100,
                edgecolors='white',
                linewidth=0.8
            )

            # Calculate and plot centroid
            centroid = features_2d[mask].mean(axis=0)
            centroids[tone_name] = centroid

            ax.scatter(centroid[0], centroid[1],
                      c=color, s=500, marker='*',
                      edgecolors='black', linewidth=2,
                      zorder=10)

            # Add centroid label
            ax.annotate(f'{tone_name}\ncentroid',
                       (centroid[0], centroid[1]),
                       xytext=(15, 15), textcoords='offset points',
                       fontsize=11, fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.5', facecolor=color, alpha=0.7, edgecolor='black'),
                       arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0', lw=2))

    ax.set_title('t-SNE Visualization with Class Centroids\nWav2Vec2 + Contrastive Learning',
                 fontsize=20, fontweight='bold', pad=20)
    ax.set_xlabel('t-SNE Dimension 1', fontsize=16, fontweight='bold')
    ax.set_ylabel('t-SNE Dimension 2', fontsize=16, fontweight='bold')
    ax.legend(title='Thanh điệu (count)', fontsize=14, title_fontsize=16,
              loc='best', framealpha=0.95, edgecolor='black')
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"  ✓ Saved to: {save_path}")

    return centroids


def plot_comparison_encoded_vs_projected(encoded_2d, projected_2d, labels, save_path):
    """Compare t-SNE of encoded features vs projected features"""
    print(f"\n  Creating comparison visualization...")

    fig, axes = plt.subplots(1, 2, figsize=(32, 14))

    titles = [
        'Encoded Features (512D → 2D)',
        'Projected Features (128D → 2D)'
    ]

    for ax, features_2d, title in zip(axes, [encoded_2d, projected_2d], titles):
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
                    s=100,
                    edgecolors='white',
                    linewidth=0.8
                )

        ax.set_title(title, fontsize=16, fontweight='bold', pad=15)
        ax.set_xlabel('t-SNE Dimension 1', fontsize=14, fontweight='bold')
        ax.set_ylabel('t-SNE Dimension 2', fontsize=14, fontweight='bold')
        ax.legend(title='Thanh điệu', fontsize=12, title_fontsize=14,
                 loc='best', framealpha=0.9, edgecolor='black')
        ax.grid(True, alpha=0.3, linestyle='--')

    plt.suptitle('Comparison: Encoded vs Projected Feature Spaces',
                fontsize=20, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"  ✓ Saved to: {save_path}")


def calculate_cluster_metrics(features_2d, labels):
    """Calculate clustering metrics"""
    from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

    print("\nCalculating cluster quality metrics...")

    # Only calculate if we have multiple classes
    unique_labels = np.unique(labels)
    if len(unique_labels) > 1:
        silhouette = silhouette_score(features_2d, labels)
        calinski = calinski_harabasz_score(features_2d, labels)
        davies_bouldin = davies_bouldin_score(features_2d, labels)

        print(f"  Silhouette Score: {silhouette:.4f} (higher is better, range: -1 to 1)")
        print(f"  Calinski-Harabasz Score: {calinski:.2f} (higher is better)")
        print(f"  Davies-Bouldin Score: {davies_bouldin:.4f} (lower is better)")

        return {
            'silhouette': silhouette,
            'calinski_harabasz': calinski,
            'davies_bouldin': davies_bouldin
        }
    return None


def main():
    print("="*80)
    print("Full Dataset t-SNE Visualization for Wav2Vec2 Contrastive Model")
    print("="*80)

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"\nOutput directory: {OUTPUT_DIR}")

    # Check checkpoint exists
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"\n❌ ERROR: Checkpoint not found at {CHECKPOINT_PATH}")
        print("Please train the model first or update CHECKPOINT_PATH")
        return

    print(f"\n✓ Found checkpoint: {CHECKPOINT_PATH}")

    # Load dataset
    print("\n" + "="*80)
    print("Loading FULL Dataset (Train + Validation Combined)")
    print("="*80)
    full_dataset = VietnameseToneDataset(
        DATA_ROOT,
        split='train',  # split parameter bị ignore khi use_full_dataset=True
        test_size=0.2,
        use_full_dataset=True  # Load toàn bộ dataset
    )

    full_loader = DataLoader(
        full_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True if torch.cuda.is_available() else False
    )

    # Load model
    print("\n" + "="*80)
    print("Loading Trained Model")
    print("="*80)
    model = Wav2Vec2ContrastiveClassifier(
        model_name='facebook/wav2vec2-base',
        num_classes=NUM_CLASSES,
        projection_dim=PROJECTION_DIM,
        freeze_feature_extractor=False
    ).to(device)

    # Load checkpoint
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"✓ Model loaded successfully")
    print(f"  Checkpoint epoch: {checkpoint['epoch']}")
    print(f"  Validation accuracy: {checkpoint['val_acc']:.4f}")

    # Extract features
    print("\n" + "="*80)
    print("Feature Extraction from FULL Dataset")
    print("="*80)
    data = extract_all_features(model, full_loader, device)

    # Run t-SNE on encoded features
    print("\n" + "="*80)
    print("t-SNE Analysis on Encoded Features (512D)")
    print("="*80)
    encoded_2d = run_tsne_analysis(data['features'], data['labels'], perplexity=30, n_iter=1000)

    # Run t-SNE on projected features
    print("\n" + "="*80)
    print("t-SNE Analysis on Projected Features (128D)")
    print("="*80)
    projected_2d = run_tsne_analysis(data['projected'], data['labels'], perplexity=30, n_iter=1000)

    # Save coordinates
    print("\n" + "="*80)
    print("Saving Coordinates")
    print("="*80)

    df_encoded = pd.DataFrame({
        'filename': data['filenames'],
        'tone': [LABEL_TO_TONE[l] for l in data['labels']],
        'label': data['labels'],
        'tsne_x': encoded_2d[:, 0],
        'tsne_y': encoded_2d[:, 1]
    })
    encoded_csv = os.path.join(OUTPUT_DIR, 'tsne_encoded_coordinates.csv')
    df_encoded.to_csv(encoded_csv, index=False, encoding='utf-8-sig')
    print(f"✓ Saved encoded features t-SNE: {encoded_csv}")

    df_projected = pd.DataFrame({
        'filename': data['filenames'],
        'tone': [LABEL_TO_TONE[l] for l in data['labels']],
        'label': data['labels'],
        'tsne_x': projected_2d[:, 0],
        'tsne_y': projected_2d[:, 1]
    })
    projected_csv = os.path.join(OUTPUT_DIR, 'tsne_projected_coordinates.csv')
    df_projected.to_csv(projected_csv, index=False, encoding='utf-8-sig')
    print(f"✓ Saved projected features t-SNE: {projected_csv}")

    # Generate visualizations
    print("\n" + "="*80)
    print("Generating Visualizations")
    print("="*80)

    # 1. Basic t-SNE (encoded features)
    plot_tsne_basic(
        encoded_2d, data['labels'],
        os.path.join(OUTPUT_DIR, '01_tsne_basic_encoded.png')
    )

    # 2. Basic t-SNE (projected features)
    plot_tsne_basic(
        projected_2d, data['labels'],
        os.path.join(OUTPUT_DIR, '02_tsne_basic_projected.png')
    )

    # 3. Density plots (encoded features)
    plot_tsne_density(
        encoded_2d, data['labels'],
        os.path.join(OUTPUT_DIR, '03_tsne_density_encoded.png')
    )

    # 4. With centroids (encoded features)
    centroids = plot_tsne_with_centroids(
        encoded_2d, data['labels'],
        os.path.join(OUTPUT_DIR, '04_tsne_centroids_encoded.png')
    )

    # 5. Comparison plot
    plot_comparison_encoded_vs_projected(
        encoded_2d, projected_2d, data['labels'],
        os.path.join(OUTPUT_DIR, '05_comparison_encoded_vs_projected.png')
    )

    # Calculate metrics
    print("\n" + "="*80)
    print("Cluster Quality Metrics")
    print("="*80)

    print("\nEncoded Features (512D → 2D):")
    metrics_encoded = calculate_cluster_metrics(encoded_2d, data['labels'])

    print("\nProjected Features (128D → 2D):")
    metrics_projected = calculate_cluster_metrics(projected_2d, data['labels'])

    # Save metrics
    if metrics_encoded and metrics_projected:
        metrics_df = pd.DataFrame({
            'Feature Type': ['Encoded (512D)', 'Projected (128D)'],
            'Silhouette Score': [metrics_encoded['silhouette'], metrics_projected['silhouette']],
            'Calinski-Harabasz Score': [metrics_encoded['calinski_harabasz'], metrics_projected['calinski_harabasz']],
            'Davies-Bouldin Score': [metrics_encoded['davies_bouldin'], metrics_projected['davies_bouldin']]
        })
        metrics_csv = os.path.join(OUTPUT_DIR, 'cluster_metrics.csv')
        metrics_df.to_csv(metrics_csv, index=False)
        print(f"\n✓ Saved metrics to: {metrics_csv}")

    # Print summary
    print("\n" + "="*80)
    print("Summary")
    print("="*80)
    print(f"Total samples processed: {len(data['labels'])} (FULL dataset: train + validation)")
    print(f"Number of classes: {NUM_CLASSES}")
    print(f"\nGenerated files in '{OUTPUT_DIR}':")
    print("  1. 01_tsne_basic_encoded.png - Basic t-SNE (encoded 512D features)")
    print("  2. 02_tsne_basic_projected.png - Basic t-SNE (projected 128D features)")
    print("  3. 03_tsne_density_encoded.png - Density maps by tone")
    print("  4. 04_tsne_centroids_encoded.png - t-SNE with class centroids")
    print("  5. 05_comparison_encoded_vs_projected.png - Side-by-side comparison")
    print("  6. tsne_encoded_coordinates.csv - t-SNE coordinates (encoded)")
    print("  7. tsne_projected_coordinates.csv - t-SNE coordinates (projected)")
    print("  8. cluster_metrics.csv - Clustering quality metrics")
    print("="*80)
    print("\n✅ All visualizations completed successfully!")
    print("="*80)


if __name__ == '__main__':
    main()