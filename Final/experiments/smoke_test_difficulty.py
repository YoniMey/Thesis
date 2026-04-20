"""
Smoke test for difficulty batch mode.
Task 4: Verify extraction completes and first batch is ordered by ascending difficulty.

Note: We create an empty closure (entities only, no gold tlinks) to simulate
the actual extraction scenario where pairs start unlabeled.
"""
import sys
sys.path.insert(0, ".")

from tre.difficulty import load_combined_model, EntityEmbedder, DifficultyStrategy
from tre.utils.data_utils import load_dataset, split_dataset
from tre.difficulty.pair.precompute import precompute_difficulty_scores
from tre.domain.tlink_closure import TlinkClosure

# ── 1. Load difficulty model ──────────────────────────────────────
print("Loading difficulty model...")
model, ckpt = load_combined_model("experiments/results/difficulty_scores/combined_model.pt")
selected_features = ckpt["selected_features"]
embedding_model_name = ckpt["embedding_model_name"]
print(f"  Model loaded. Features: {len(selected_features)}, Embedding: {embedding_model_name}")

# ── 2. Create embedder ───────────────────────────────────────────
print("Creating entity embedder...")
embedder = EntityEmbedder(model_name=embedding_model_name)

# ── 3. Load 1 small doc ──────────────────────────────────────────
print("Loading dataset...")
docs = load_dataset("data/_deprecated/timebankNT_start_point_docs_cleaned_2.pkl")
splits = split_dataset(docs)
doc = splits["small_test"][0]
print(f"  Using doc: {doc.name} ({len(doc.entities)} entities)")

# ── 4. Precompute difficulty scores ──────────────────────────────
# Create empty closure (no gold tlinks) — this is what the extractor does
print("\n=== Testing precompute_difficulty_scores ===")
closure = TlinkClosure(doc.entities, tlinks=set(), start_point=doc.start_point)
print(f"  Empty closure: {len(closure.unlabeled_pairs)} unlabeled pairs")

scores = precompute_difficulty_scores(closure, doc, model, embedder, selected_features)
print(f"  Scores computed: {len(scores)} entries ({len(scores)//2} unique pairs)")

# Show top 10 easiest pairs
sorted_pairs = sorted(set((min(k), max(k)) for k in scores.keys()), key=lambda p: scores[p])
print("\n=== First 10 pairs by ascending difficulty ===")
for rank, (i, j) in enumerate(sorted_pairs[:10], 1):
    ea = closure.idx_to_entity[i]
    eb = closure.idx_to_entity[j]
    print(f"  {rank}. ({ea.id}, {eb.id}) score={scores[(i,j)]:.4f}")

# ── 5. Verify first batch from get_next_batch ────────────────────
print("\n=== Testing get_next_batch(mode='difficulty') ===")
closure2 = TlinkClosure(doc.entities, tlinks=set(), start_point=doc.start_point)
scorer = DifficultyStrategy(mode="model", model=model, embedder=embedder, features=selected_features, document=doc)
closure2.set_difficulty_scorer(scorer)
batch = closure2.get_next_batch(batch_size=10, mode="difficulty")
print(f"  Batch size: {len(batch)}")
print("  First batch pairs (should be easiest first):")
for rank, (ea, eb) in enumerate(batch, 1):
    i = closure2.entity_to_idx[ea]
    j = closure2.entity_to_idx[eb]
    score = scores.get((i, j), scores.get((j, i), None))
    print(f"  {rank}. ({ea.id}, {eb.id}) difficulty={score:.4f}" if score is not None else f"  {rank}. ({ea.id}, {eb.id}) difficulty=N/A")

# Verify ascending order
batch_scores = []
for ea, eb in batch:
    i = closure2.entity_to_idx[ea]
    j = closure2.entity_to_idx[eb]
    s = scores.get((i, j), scores.get((j, i), None))
    if s is not None:
        batch_scores.append(s)

if not batch_scores:
    print("\n  ERROR: No batch scores — batch was empty")
    sys.exit(1)

is_sorted = all(batch_scores[k] <= batch_scores[k+1] for k in range(len(batch_scores)-1))
print(f"\n  Batch scores ascending? {'YES' if is_sorted else 'NO'}")
print(f"  Score range: {min(batch_scores):.4f} - {max(batch_scores):.4f}")

if is_sorted:
    print("\n=== Smoke test PASSED ===")
else:
    print("\n=== Smoke test FAILED — batch not in ascending difficulty order ===")
