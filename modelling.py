import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
from minisom import MiniSom

import warnings
warnings.filterwarnings("ignore")


# Load preprocessed data
food_data_scaled = pd.read_csv('CSV/food_data_scaled.csv')
food_data = pd.read_csv('CSV/food_data_processed.csv')
X = food_data_scaled.values


# Elbow plot for K-Means
inertia_kmeans = []
for k in range(2, 26):
    kmeans = KMeans(n_clusters=k, random_state=0, n_init=10).fit(X)
    inertia_kmeans.append(kmeans.inertia_)

plt.figure(figsize=(10, 6))
plt.plot(range(2, 26), inertia_kmeans, marker='o')
plt.xlabel('Number of clusters')
plt.ylabel('K-means inertia')
plt.title('Elbow plot for K-Means')
plt.tight_layout()
plt.show()


# K-Means, clustering method
CHOSEN_K = 5

km_final = KMeans(n_clusters=CHOSEN_K, random_state=0, n_init=10).fit(X)
food_data['cluster_kmeans'] = km_final.labels_

print(food_data['cluster_kmeans'].value_counts().sort_index())
print(f'K-Means silhouette score: {silhouette_score(X, km_final.labels_):.4f}')
print(f'K-Means Davies-Bouldin score: {davies_bouldin_score(X, km_final.labels_):.4f}')

cluster_name_map = {
    0: "Moderately Dense Mixed Foods",
    1: "Low Calorie, Low Density Foods",
    2: "Extreme High-Calorie Dense Foods",
    3: "High Density Concentrated Foods",
    4: "Mid-Range Mixed Foods"
}

cluster_description_map = {
    0: "Foods with moderate calories and moderate nutrient density, mixing several food types without a single dominant pattern.",
    1: "The lightest cluster overall, with low calories, low fat, and low nutritional density.",
    2: "A very extreme cluster with exceptionally high calories, fat, and density values.",
    3: "A highly concentrated cluster with strong calorie and density values, but lower fat than the extreme outlier group.",
    4: "An intermediate group of mixed foods with mid-range caloric and nutritional intensity."
}

food_data['cluster_name'] = food_data['cluster_kmeans'].map(cluster_name_map)
food_data['cluster_description'] = food_data['cluster_kmeans'].map(cluster_description_map)


# PCA, dimensionality reduction method
pca = PCA(n_components=2, random_state=0)
pca_components = pca.fit_transform(X)

pca_df = pd.DataFrame(pca_components, columns=['PC1', 'PC2'])
pca_df['cluster_kmeans'] = km_final.labels_
pca_df['cluster_name'] = pca_df['cluster_kmeans'].map(cluster_name_map)
pca_df['cluster_description'] = pca_df['cluster_kmeans'].map(cluster_description_map)
pca_df['food'] = food_data['food'].values

print(f'PCA explained variance ratio: {pca.explained_variance_ratio_}')

plt.figure(figsize=(11, 7))
colors = plt.cm.tab10(np.linspace(0, 1, 10))

for cluster_id, cluster_name in cluster_name_map.items():
    cluster_mask = pca_df['cluster_kmeans'] == cluster_id
    plt.scatter(
        pca_df.loc[cluster_mask, 'PC1'],
        pca_df.loc[cluster_mask, 'PC2'],
        label=cluster_name,
        color=colors[cluster_id],
        s=45,
        alpha=0.75,
        edgecolors='none'
    )

plt.xlabel('Principal Component 1 (PC1)')
plt.ylabel('Principal Component 2 (PC2)')
plt.title('PCA Projection of Food Clusters (Cleaned Data)')
plt.legend(title="Nutritional Clusters", bbox_to_anchor=(1.02, 1), loc='upper left')
plt.grid(True, linestyle='--', alpha=0.3)
plt.tight_layout()
plt.show()

# SOM, dimensionality reduction and topology-preserving method
n_samples = X.shape[0]
total_neurons = int(5 * np.sqrt(n_samples))

som_x = 10
som_y = 20

print(f'SOM grid: {som_x} x {som_y} = {som_x * som_y} neurons')
print(f'Rule-of-thumb total neurons: {total_neurons}')

som = MiniSom(
    x=som_x,
    y=som_y,
    input_len=X.shape[1],
    sigma=1.5,
    learning_rate=0.5,
    neighborhood_function='gaussian',
    random_seed=42
)

som.pca_weights_init(X)
som.train_random(X, 5000, verbose=True)


# Map each observation to a neuron
winner_coordinates = np.array([som.winner(x) for x in X])
som_df = pd.DataFrame(winner_coordinates, columns=['som_x', 'som_y'])
som_df['cluster_kmeans'] = km_final.labels_
som_df['cluster_name'] = som_df['cluster_kmeans'].map(cluster_name_map)
som_df['cluster_description'] = som_df['cluster_kmeans'].map(cluster_description_map)
som_df['food'] = food_data['food'].values

food_data['som_x'] = som_df['som_x']
food_data['som_y'] = som_df['som_y']


# Hit map
frequencies = som.activation_response(X)

plt.figure(figsize=(10, 6))
plt.pcolor(frequencies.T, cmap='Blues')
plt.colorbar(label='Number of mapped foods')
plt.title('SOM Hit Map')
plt.xlabel('SOM row')
plt.ylabel('SOM column')
plt.tight_layout()
plt.show()


# U-Matrix
plt.figure(figsize=(10, 6))
plt.pcolor(som.distance_map().T, cmap='viridis')
plt.colorbar(label='Average neighbor distance')
plt.title('SOM U-Matrix')
plt.xlabel('SOM row')
plt.ylabel('SOM column')
plt.tight_layout()
plt.show()


# Quantization error
qe = som.quantization_error(X)
print(f'SOM quantization error: {qe:.4f}')


# Save outputs
food_data.to_csv('CSV/food_data_modelled.csv', index=False)
pca_df.to_csv('CSV/food_data_pca_projection.csv', index=False)
som_df.to_csv('CSV/food_data_som_mapping.csv', index=False)


print('Saved food_data_modelled.csv, food_data_pca_projection.csv and food_data_som_mapping.csv')
