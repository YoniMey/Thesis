"""
Combined Difficulty Predictor: Structural Features + Entity Embeddings

Two-branch architecture with auxiliary losses:
- Structural branch: selected features → MLP → struct_pred
- Embedding branch: two towers (entity A & B context) → interaction → emb_pred
- Fusion: concat(struct_hidden, emb_hidden) → final_pred
- Loss: MSE(final, y) + λ_struct * MSE(struct, y) + λ_emb * MSE(emb, y)
"""

import re
import pickle
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, confusion_matrix
from sentence_transformers import SentenceTransformer

from tre.domain.entities import Entity, Event, Timex, EventInstance
from tre.domain.document import Document
from tre.difficulty.pair.feature_extraction import extract_pair_features
from tre.difficulty.pair.difficulty_scorer import PairKey
from tre.difficulty.pair.analysis import build_feature_difficulty_matrix


# =============================================================================
# Entity Embedder
# =============================================================================

class EntityEmbedder:
    """
    Embeds entity text with surrounding sentence context using a sentence transformer.
    Caches embeddings by (doc_name, entity_id) for efficiency.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.emb_dim = self.model.get_sentence_embedding_dimension()
        self.cache: Dict[Tuple[str, str], np.ndarray] = {}

    def get_context_text(self, entity: Entity, document: Document, window: int = 100) -> str:
        """
        Extract entity text with surrounding context.

        Finds the sentence containing the entity by looking for sentence boundaries
        within a character window around the entity offsets.

        Args:
            entity: The entity to get context for.
            document: The document containing the entity.
            window: Character window around entity for context extraction.

        Returns:
            Context string like "... words before [entity_text] words after ..."
        """
        text = document.text
        if entity.offsets is None or text is None:
            return entity.text or ""

        start, end = entity.offsets

        # Expand to sentence boundaries within window
        ctx_start = max(0, start - window)
        ctx_end = min(len(text), end + window)

        # Try to snap to sentence boundaries
        before = text[ctx_start:start]
        after = text[end:ctx_end]

        # Find last sentence boundary before entity
        sent_start_match = list(re.finditer(r'[.!?]\s+', before))
        if sent_start_match:
            ctx_start = start - len(before) + sent_start_match[-1].end()

        # Find first sentence boundary after entity
        sent_end_match = re.search(r'[.!?]\s+', after)
        if sent_end_match:
            ctx_end = end + sent_end_match.end()

        context = text[ctx_start:ctx_end].strip()
        return context

    def embed_entity(self, entity: Entity, document: Document) -> np.ndarray:
        """Embed entity with caching."""
        key = (document.name, entity.id)
        if key not in self.cache:
            context = self.get_context_text(entity, document)
            embedding = self.model.encode(context, show_progress_bar=False)
            self.cache[key] = embedding
        return self.cache[key]

    def precompute_all(
        self,
        docs: List[Document],
        difficulty_scores: Dict[PairKey, float],
    ) -> None:
        """
        Batch-embed all entities that appear in scored pairs.
        Much faster than one-by-one embedding.
        """
        # Collect unique entities and their contexts
        entities_to_embed: Dict[Tuple[str, str], str] = {}

        for doc in docs:
            for tlink in doc.tlink_closure.get_tlinks(relation_mode="all"):
                src = tlink.source.event if isinstance(tlink.source, EventInstance) else tlink.source
                tgt = tlink.target.event if isinstance(tlink.target, EventInstance) else tlink.target
                key = (doc.name, src.format_str(), tgt.format_str())
                if key not in difficulty_scores:
                    continue

                src_key = (doc.name, src.id)
                tgt_key = (doc.name, tgt.id)
                if src_key not in entities_to_embed:
                    entities_to_embed[src_key] = self.get_context_text(src, doc)
                if tgt_key not in entities_to_embed:
                    entities_to_embed[tgt_key] = self.get_context_text(tgt, doc)

        # Batch encode
        keys = list(entities_to_embed.keys())
        texts = [entities_to_embed[k] for k in keys]

        print(f"Embedding {len(texts)} unique entities...")
        embeddings = self.model.encode(texts, show_progress_bar=True, batch_size=128)

        for k, emb in zip(keys, embeddings):
            self.cache[k] = emb

        print(f"Cached {len(self.cache)} entity embeddings (dim={self.emb_dim})")


# =============================================================================
# Dataset
# =============================================================================

class DifficultyDataset(Dataset):
    """PyTorch dataset for combined difficulty prediction."""

    def __init__(self, emb_a: np.ndarray, emb_b: np.ndarray,
                 struct_features: np.ndarray, difficulty: np.ndarray):
        self.emb_a = torch.FloatTensor(emb_a)
        self.emb_b = torch.FloatTensor(emb_b)
        self.struct_features = torch.FloatTensor(struct_features)
        self.difficulty = torch.FloatTensor(difficulty).unsqueeze(1)

    def __len__(self):
        return len(self.difficulty)

    def __getitem__(self, idx):
        return (self.emb_a[idx], self.emb_b[idx],
                self.struct_features[idx], self.difficulty[idx])


# =============================================================================
# Combined Model
# =============================================================================

class CombinedDifficultyModel(nn.Module):
    """
    Two-branch difficulty predictor with auxiliary losses.

    Structural branch: selected features → Linear → hidden → pred
    Embedding branch: two towers with interaction features → hidden → pred
    Fusion: concat(struct_hidden, emb_hidden) → final pred
    """

    def __init__(self, n_struct_features: int = 22, emb_dim: int = 384,
                 hidden: int = 32, dropout: float = 0.3):
        super().__init__()

        # Structural branch
        self.struct_net = nn.Sequential(
            nn.Linear(n_struct_features, hidden),
            nn.ReLU(),
        )
        self.struct_head = nn.Sequential(
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

        # Embedding towers (separate weights)
        self.tower_a = nn.Sequential(nn.Linear(emb_dim, hidden), nn.ReLU())
        self.tower_b = nn.Sequential(nn.Linear(emb_dim, hidden), nn.ReLU())

        # Embedding interaction: concat(a,b) + |a-b| + a*b = 4 * hidden
        self.emb_interaction = nn.Sequential(
            nn.Linear(hidden * 4, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.emb_head = nn.Sequential(
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, emb_a, emb_b, struct_features):
        # Structural branch
        struct_h = self.struct_net(struct_features)
        struct_pred = self.struct_head(struct_h)

        # Embedding branch - two towers
        a_h = self.tower_a(emb_a)
        b_h = self.tower_b(emb_b)

        # Interaction features
        diff = torch.abs(a_h - b_h)
        product = a_h * b_h
        interaction = torch.cat([a_h, b_h, diff, product], dim=1)
        emb_h = self.emb_interaction(interaction)
        emb_pred = self.emb_head(emb_h)

        # Fusion
        fused = torch.cat([struct_h, emb_h], dim=1)
        final_pred = self.fusion(fused)

        return final_pred, struct_pred, emb_pred


# =============================================================================
# Training
# =============================================================================

def _build_paired_data(
    docs: List[Document],
    difficulty_scores: Dict[PairKey, float],
    embedder: EntityEmbedder,
    selected_features: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build aligned arrays: emb_a, emb_b, struct_features, difficulty.

    Returns:
        (emb_a, emb_b, struct_features, difficulty) all as numpy arrays.
    """
    emb_a_list, emb_b_list, struct_list, diff_list = [], [], [], []

    for doc in docs:
        for tlink in doc.tlink_closure.get_tlinks(relation_mode="all"):
            src = tlink.source.event if isinstance(tlink.source, EventInstance) else tlink.source
            tgt = tlink.target.event if isinstance(tlink.target, EventInstance) else tlink.target
            key = (doc.name, src.format_str(), tgt.format_str())

            score = difficulty_scores.get(key)
            if score is None:
                continue

            # Structural features
            features = extract_pair_features(src, tgt, doc)
            vector = features.to_feature_vector()
            struct_vec = [vector.get(f, 0.0) for f in selected_features]

            # Embeddings (from cache)
            ea = embedder.cache.get((doc.name, src.id))
            eb = embedder.cache.get((doc.name, tgt.id))
            if ea is None or eb is None:
                continue

            emb_a_list.append(ea)
            emb_b_list.append(eb)
            struct_list.append(struct_vec)
            diff_list.append(score)

    return (
        np.array(emb_a_list, dtype=np.float32),
        np.array(emb_b_list, dtype=np.float32),
        np.array(struct_list, dtype=np.float32),
        np.array(diff_list, dtype=np.float32),
    )


def _precision_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int, easy_threshold: float = 0.33) -> float:
    """
    Precision@k for easiest-pair selection.

    Picks the k pairs with lowest predicted difficulty and checks
    what fraction are truly easy (y_true < easy_threshold).
    """
    if k > len(y_true):
        k = len(y_true)
    # Indices of k lowest predicted scores (predicted easiest)
    top_k_idx = np.argsort(y_pred)[:k]
    truly_easy = np.sum(y_true[top_k_idx] < easy_threshold)
    return float(truly_easy / k)


def _evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, label: str = "",
                          precision_ks: List[int] = None) -> Dict:
    """Compute evaluation metrics for predictions."""
    if precision_ks is None:
        precision_ks = [10, 50, 100]

    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    spearman_rho, spearman_p = stats.spearmanr(y_true, y_pred)

    def to_bucket(scores):
        return np.where(scores < 0.33, 0, np.where(scores < 0.67, 1, 2))

    y_buckets = to_bucket(y_true)
    pred_buckets = to_bucket(y_pred)
    cm = confusion_matrix(y_buckets, pred_buckets, labels=[0, 1, 2])
    bucket_acc = np.mean(y_buckets == pred_buckets)

    # Precision@k — how many of the k predicted-easiest pairs are truly easy
    p_at_k = {k: _precision_at_k(y_true, y_pred, k) for k in precision_ks if k <= len(y_true)}

    # Baseline: fraction of truly easy pairs (random selection precision)
    easy_fraction = float(np.mean(y_true < 0.33))

    return {
        "label": label,
        "mse": mse,
        "mae": mae,
        "r2": r2,
        "spearman_rho": spearman_rho,
        "spearman_p": spearman_p,
        "bucket_accuracy": bucket_acc,
        "bucket_confusion_matrix": cm,
        "bucket_labels": ["Easy", "Medium", "Hard"],
        "n_samples": len(y_true),
        "precision_at_k": p_at_k,
        "easy_fraction": easy_fraction,
    }


def train_combined_model(
    train_docs: List[Document],
    difficulty_scores: Dict[PairKey, float],
    selected_features: List[str],
    test_docs: List[Document] = None,
    embedding_model: str = "all-MiniLM-L6-v2",
    epochs: int = 100,
    lr: float = 1e-3,
    batch_size: int = 256,
    lambda_struct: float = 0.3,
    lambda_emb: float = 0.3,
    patience: int = 10,
    random_state: int = 42,
    save_path: str = None,
) -> Dict:
    """
    End-to-end training of the combined difficulty model.

    Args:
        train_docs: Training documents with TLinks and difficulty scores.
        difficulty_scores: Pre-computed difficulty scores.
        selected_features: List of structural feature names to use.
        test_docs: Test documents. If None, uses last 30% of train_docs.
        embedding_model: Sentence transformer model name.
        epochs: Maximum training epochs.
        lr: Learning rate.
        batch_size: Training batch size.
        lambda_struct: Auxiliary loss weight for structural branch.
        lambda_emb: Auxiliary loss weight for embedding branch.
        patience: Early stopping patience (epochs without improvement).
        random_state: Random seed.
        save_path: Optional path to save model checkpoint.

    Returns:
        Dict with model, embedder, metrics, and training history.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Combine all docs for embedding and pair extraction
    if test_docs is not None:
        all_docs = list({d.name: d for d in train_docs + test_docs}.values())
    else:
        all_docs = train_docs

    # 1. Precompute embeddings for all docs
    embedder = EntityEmbedder(model_name=embedding_model)
    embedder.precompute_all(all_docs, difficulty_scores)

    # 2. Build paired data from ALL docs, then split at pair level
    print("Building paired data...")
    all_emb_a, all_emb_b, all_struct, all_diff = _build_paired_data(
        all_docs, difficulty_scores, embedder, selected_features
    )
    print(f"Total pairs with difficulty scores: {len(all_diff)}")
    print(f"Struct features: {all_struct.shape[1]}, Emb dim: {all_emb_a.shape[1]}")

    # Pair-level stratified split (consistent with structural baseline)
    def _to_bucket(scores):
        return np.where(scores < 0.33, 0, np.where(scores < 0.67, 1, 2))

    buckets = _to_bucket(all_diff)
    indices = np.arange(len(all_diff))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.2, random_state=random_state, stratify=buckets
    )

    train_emb_a, test_emb_a = all_emb_a[train_idx], all_emb_a[test_idx]
    train_emb_b, test_emb_b = all_emb_b[train_idx], all_emb_b[test_idx]
    train_struct, test_struct = all_struct[train_idx], all_struct[test_idx]
    train_diff, test_diff = all_diff[train_idx], all_diff[test_idx]

    print(f"Train: {len(train_diff)} pairs, Test: {len(test_diff)} pairs")

    # 3. Create datasets
    train_dataset = DifficultyDataset(train_emb_a, train_emb_b, train_struct, train_diff)
    test_dataset = DifficultyDataset(test_emb_a, test_emb_b, test_struct, test_diff)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    print(f"Train: {len(train_dataset)}, Test: {len(test_dataset)}")

    # 4. Create model
    model = CombinedDifficultyModel(
        n_struct_features=train_struct.shape[1],
        emb_dim=train_emb_a.shape[1],
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )
    mse_loss = nn.MSELoss()

    # 5. Training loop
    best_val_loss = float("inf")
    best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    epochs_without_improvement = 0
    history = {"train_loss": [], "val_loss": [], "val_spearman": []}

    print(f"\nTraining (epochs={epochs}, lr={lr}, λ_struct={lambda_struct}, λ_emb={lambda_emb})")
    print("-" * 70)

    for epoch in range(epochs):
        # Train
        model.train()
        train_losses = []
        for batch_emb_a, batch_emb_b, batch_struct, batch_y in train_loader:
            batch_emb_a = batch_emb_a.to(device)
            batch_emb_b = batch_emb_b.to(device)
            batch_struct = batch_struct.to(device)
            batch_y = batch_y.to(device)

            final_pred, struct_pred, emb_pred = model(batch_emb_a, batch_emb_b, batch_struct)

            loss_final = mse_loss(final_pred, batch_y)
            loss_struct = mse_loss(struct_pred, batch_y)
            loss_emb = mse_loss(emb_pred, batch_y)
            loss = loss_final + lambda_struct * loss_struct + lambda_emb * loss_emb

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        avg_train_loss = np.mean(train_losses)

        # Validate
        model.eval()
        val_losses = []
        val_preds_final, val_preds_struct, val_preds_emb, val_targets = [], [], [], []

        with torch.no_grad():
            for batch_emb_a, batch_emb_b, batch_struct, batch_y in test_loader:
                batch_emb_a = batch_emb_a.to(device)
                batch_emb_b = batch_emb_b.to(device)
                batch_struct = batch_struct.to(device)
                batch_y = batch_y.to(device)

                final_pred, struct_pred, emb_pred = model(batch_emb_a, batch_emb_b, batch_struct)

                loss_final = mse_loss(final_pred, batch_y)
                loss_struct = mse_loss(struct_pred, batch_y)
                loss_emb = mse_loss(emb_pred, batch_y)
                loss = loss_final + lambda_struct * loss_struct + lambda_emb * loss_emb

                val_losses.append(loss.item())
                val_preds_final.extend(final_pred.cpu().numpy().flatten())
                val_preds_struct.extend(struct_pred.cpu().numpy().flatten())
                val_preds_emb.extend(emb_pred.cpu().numpy().flatten())
                val_targets.extend(batch_y.cpu().numpy().flatten())

        avg_val_loss = np.mean(val_losses)
        val_targets_arr = np.array(val_targets)
        val_spearman = stats.spearmanr(val_targets_arr, np.array(val_preds_final))[0]

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_spearman"].append(val_spearman)

        scheduler.step(avg_val_loss)

        # Early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            current_lr = optimizer.param_groups[0]["lr"]
            print(f"  Epoch {epoch+1:3d} | train={avg_train_loss:.4f} val={avg_val_loss:.4f} "
                  f"spearman={val_spearman:.4f} lr={current_lr:.1e}")

        if epochs_without_improvement >= patience:
            print(f"  Early stopping at epoch {epoch+1} (patience={patience})")
            break

    # 6. Load best model
    model.load_state_dict(best_model_state)
    model.eval()

    # 7. Final evaluation on test set
    print(f"\n{'=' * 70}")
    print("FINAL EVALUATION (best model)")
    print(f"{'=' * 70}")

    val_preds_final, val_preds_struct, val_preds_emb, val_targets = [], [], [], []
    with torch.no_grad():
        for batch_emb_a, batch_emb_b, batch_struct, batch_y in test_loader:
            batch_emb_a = batch_emb_a.to(device)
            batch_emb_b = batch_emb_b.to(device)
            batch_struct = batch_struct.to(device)
            batch_y = batch_y.to(device)

            final_pred, struct_pred, emb_pred = model(batch_emb_a, batch_emb_b, batch_struct)
            val_preds_final.extend(final_pred.cpu().numpy().flatten())
            val_preds_struct.extend(struct_pred.cpu().numpy().flatten())
            val_preds_emb.extend(emb_pred.cpu().numpy().flatten())
            val_targets.extend(batch_y.cpu().numpy().flatten())

    y_test = np.array(val_targets)
    metrics_final = _evaluate_predictions(y_test, np.array(val_preds_final), "Combined (final)")
    metrics_struct = _evaluate_predictions(y_test, np.array(val_preds_struct), "Structural branch")
    metrics_emb = _evaluate_predictions(y_test, np.array(val_preds_emb), "Embedding branch")

    for m in [metrics_final, metrics_struct, metrics_emb]:
        print(f"\n  --- {m['label']} ---")
        print(f"  MSE={m['mse']:.4f}  MAE={m['mae']:.4f}  R²={m['r2']:.4f}  "
              f"Spearman={m['spearman_rho']:.4f}  BucketAcc={m['bucket_accuracy']:.4f}")
        cm = m["bucket_confusion_matrix"]
        labels = m["bucket_labels"]
        print(f"  Confusion:  {''.join(f'{l:>8}' for l in labels)}")
        for i, label in enumerate(labels):
            row = "".join(f"{cm[i, j]:>8}" for j in range(3))
            print(f"    {label:<8}{row}")

    # 8. Save
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "selected_features": selected_features,
            "embedding_model_name": embedding_model,
            "emb_dim": train_emb_a.shape[1],
            "n_struct_features": train_struct.shape[1],
            "history": history,
            "metrics": {
                "final": metrics_final,
                "structural": metrics_struct,
                "embedding": metrics_emb,
            },
        }
        torch.save(checkpoint, save_path)
        print(f"\nModel saved to {save_path}")

    return {
        "model": model,
        "embedder": embedder,
        "test_metrics": metrics_final,
        "struct_test_metrics": metrics_struct,
        "emb_test_metrics": metrics_emb,
        "history": history,
    }


def load_combined_model(
    path: str,
    device: str = None,
) -> Tuple["CombinedDifficultyModel", Dict]:
    """
    Load a saved combined model checkpoint.

    Returns:
        (model, checkpoint_dict)
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    state = checkpoint["model_state_dict"]
    n_struct = checkpoint.get("n_struct_features") or state["struct_net.0.weight"].shape[1]
    emb_dim = checkpoint.get("emb_dim") or state["tower_a.0.weight"].shape[1]
    model = CombinedDifficultyModel(
        n_struct_features=n_struct,
        emb_dim=emb_dim,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def predict_pair_difficulty(
    entity_a: Entity,
    entity_b: Entity,
    document: Document,
    model: CombinedDifficultyModel,
    embedder: EntityEmbedder,
    selected_features: List[str],
) -> float:
    """
    Predict difficulty for a single entity pair.

    Args:
        entity_a, entity_b: The entity pair.
        document: Document containing the entities.
        model: Trained CombinedDifficultyModel.
        embedder: EntityEmbedder with loaded sentence transformer.
        selected_features: Feature names matching training.

    Returns:
        Predicted difficulty score (0.0 = easy, 1.0 = hard).
    """
    # Structural features
    features = extract_pair_features(entity_a, entity_b, document)
    vector = features.to_feature_vector()
    struct_vec = [vector.get(f, 0.0) for f in selected_features]

    # Embeddings
    emb_a = embedder.embed_entity(entity_a, document)
    emb_b = embedder.embed_entity(entity_b, document)

    # To tensors
    t_emb_a = torch.FloatTensor(emb_a).unsqueeze(0)
    t_emb_b = torch.FloatTensor(emb_b).unsqueeze(0)
    t_struct = torch.FloatTensor(struct_vec).unsqueeze(0)

    model.eval()
    with torch.no_grad():
        final_pred, _, _ = model(t_emb_a, t_emb_b, t_struct)

    return float(final_pred.item())
