import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from scipy.stats import mode

# Paths and data
input_files = {
    '2x2': 'features_2x2.csv',
    '3x3': 'features_3x3.csv',
    '4x4': 'features_4x4.csv',
    '5x5': 'features_5x5.csv'
}
output_dir = "clustering_results"
os.makedirs(output_dir, exist_ok=True)

# Clustering algorithms
clustering_algos = {
    'KMeans': lambda n: KMeans(n_clusters=n, random_state=42),
    'Hierarchical': lambda n: AgglomerativeClustering(n_clusters=n),
    'DBSCAN': lambda _: DBSCAN(eps=3, min_samples=5)  # DBSCAN does not use n_clusters. I tried with 3 y 5, 1 10, 0.5 y 30, 2 y 15...
}

# Process for each dataset
for name, path in input_files.items():
    df = pd.read_csv(path)
    X = df.drop('label', axis=1)
    y_true = df['label']
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_true)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Cross validation
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    for algo_name, algo_func in clustering_algos.items():
        all_preds = []
        all_labels = []

        for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X_scaled, y_encoded)):
            X_fold = X_scaled[test_idx]
            y_fold = y_encoded[test_idx]

            if algo_name == 'DBSCAN':
                cluster_model = algo_func(None)
            else:
                cluster_model = algo_func(26)

            try:
                preds = cluster_model.fit_predict(X_fold)

                # Asignar cada cluster a la etiqueta más frecuente
                labels_map = {}
                for cluster in np.unique(preds):
                    mask = preds == cluster
                    if np.any(mask):
                        majority_label = mode(y_fold[mask], keepdims=True).mode[0]
                        labels_map[cluster] = majority_label
                assigned = np.array([labels_map.get(c, -1) for c in preds])

                all_preds.extend(assigned)
                all_labels.extend(y_fold)

            except Exception as e:
                print(f"Error in fold {fold_idx} with {algo_name} on {name}: {e}")

        # Evaluation
        acc = accuracy_score(all_labels, all_preds)
        cm = confusion_matrix(all_labels, all_preds)

        print(f"[{name}] {algo_name} Accuracy: {acc:.2f}")

        # Save the confusion matrix
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', xticklabels=le.classes_, yticklabels=le.classes_)
        plt.title(f'{algo_name} Confusion Matrix - {name}')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/{algo_name}_{name}_conf_matrix.png')
        plt.close()

        # PCA Visualization
        try:
            X_reduced = PCA(n_components=2).fit_transform(X_scaled)
            preds_viz = algo_func(len(np.unique(y_encoded))).fit_predict(X_scaled)
            plt.figure(figsize=(8, 6))
            plt.scatter(X_reduced[:, 0], X_reduced[:, 1], c=preds_viz, cmap='tab20', s=10)
            plt.title(f'{algo_name} Clustering Visualization - {name} (PCA)')
            plt.savefig(f'{output_dir}/{algo_name}_{name}_PCA.png')
            plt.close()
        except:
            pass

        # t-SNE Visualization
        try:
            X_tsne = TSNE(n_components=2, random_state=42).fit_transform(X_scaled)
            preds_tsne = algo_func(len(np.unique(y_encoded))).fit_predict(X_scaled)
            plt.figure(figsize=(8, 6))
            plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=preds_tsne, cmap='tab20', s=10)
            plt.title(f'{algo_name} Clustering Visualization - {name} (t-SNE)')
            plt.savefig(f'{output_dir}/{algo_name}_{name}_TSNE.png')
            plt.close()
        except:
            pass
