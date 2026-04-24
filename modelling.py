import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
 
# Load preprocessed data
food_data_scaled = pd.read_csv('food_data_scaled.csv').values
food_data = pd.read_csv('food_data_processed.csv')
 
# Elbow plot
inertia_kmeans = []
for k in range(2, 26):
    kmeans = KMeans(n_clusters=k, random_state=0).fit(food_data_scaled)
    inertia_kmeans.append(kmeans.inertia_)
 
plt.plot(range(2, 26), inertia_kmeans, marker='o')
plt.xlabel('Number of clusters')
plt.ylabel('K-means (inertia)')
plt.show()
 
# 2 models 
# K-Means, clustering method
# We choose K=5 because that's where the curve stops dropping fast and starts
# flattening, adding more clusters after that gives diminishing returns.
CHOSEN_K = 5
 
km_final = KMeans(n_clusters=CHOSEN_K, random_state=0).fit(food_data_scaled)
food_data['cluster'] = km_final.labels_
 
print(food_data['cluster'].value_counts().sort_index()) #  shows how many food items ended up in each cluster, sorted by cluster number (0 → 4)


# SOM, dimensionality reduction method

