
import pandas as pd
import numpy as np
import ast
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
movies = pd.read_pickle(BASE_DIR / "models" / "movies.pkl")
original = pd.read_csv(BASE_DIR / "data" / "tmdb_5000_movies.csv")

# Extract genres
def extract_genres(value):
    try:
        return {g["name"].lower() for g in ast.literal_eval(value)}
    except (ValueError, TypeError):
        return set()

original["genres"] = original["genres"].apply(extract_genres)
genre_map = original.set_index("id")["genres"]
movies["genres"] = movies["id"].map(genre_map).apply(
    lambda x: x if isinstance(x, set) else set()
)

# Calculate movie similarity
vectors = np.vstack(movies["combined_vector"].values)
similarity = cosine_similarity(vectors)
print("Similarity matrix:", similarity.shape)

# Build genre similarity matrix using Jaccard similarity
all_genres = sorted(set().union(*movies["genres"]))
genre_index = {g: i for i, g in enumerate(all_genres)}

genre_matrix = np.zeros((len(movies), len(all_genres)), dtype=np.float32)

for i, genres in enumerate(movies["genres"]):
    for genre in genres:
        genre_matrix[i, genre_index[genre]] = 1

intersection = genre_matrix @ genre_matrix.T
counts = genre_matrix.sum(axis=1)
union = counts[:, None] + counts[None, :] - intersection

genre_similarity = np.divide(
    intersection, union,
    out=np.zeros_like(intersection),
    where=union != 0
)

# NDCG helper
def dcg(relevance):
    return np.sum(
        (2 ** relevance - 1) /
        np.log2(np.arange(2, len(relevance) + 2))
    )

# Evaluate recommendations
def evaluate(k=5, threshold=0.5):
    n = len(movies)
    precision, recall, ndcg, diversity = [], [], [], []
    recommended = set()

    for i in range(n):
        scores = similarity[i].copy()
        scores[i] = -np.inf
        top = np.argsort(scores)[::-1][:k]
        recommended.update(top)

        relevance = genre_similarity[i].copy()
        relevance[i] = 0

        relevant_count = np.sum(relevance >= threshold)
        top_relevance = relevance[top]
        binary = top_relevance >= threshold

        precision.append(np.mean(binary))
        recall.append(
            np.sum(binary) / relevant_count if relevant_count else 0
        )

        ideal = np.sort(relevance)[::-1][:k]
        ideal_dcg = dcg(ideal)
        ndcg.append(dcg(top_relevance) / ideal_dcg if ideal_dcg else 0)

        pair_scores = genre_similarity[np.ix_(top, top)]
        diversity.append(1 - np.mean(pair_scores[np.triu_indices(k, 1)]))

        if (i + 1) % 500 == 0:
            print(f"Evaluated {i + 1}/{n} movies")

    return {
        f"Precision@{k}": np.mean(precision),
        f"Recall@{k}": np.mean(recall),
        f"NDCG@{k}": np.mean(ndcg),
        "Catalog Coverage": len(recommended) / n,
        f"Intra-list Diversity@{k}": np.mean(diversity)
    }

# Results
if __name__ == "__main__":
    results = evaluate(k=5, threshold=0.5)

    print("\n======= EVALUATION RESULTS =======")
    for metric, value in results.items():
        print(f"{metric:<28}: {value:.4f}")
