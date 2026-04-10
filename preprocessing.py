import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


# Load Dataset
food_data = pd.read_csv('food_data.csv')
print(food_data.head())
print(food_data.info())

# Remove the 2 first columns (unnamed index columns)
food_data.drop(['Unnamed: 0.1', 'Unnamed: 0'], axis=1, inplace=True)
print(food_data.head())



# Correlation Heatmap
corr_matrix = food_data.select_dtypes(include='number').corr()

plt.figure(figsize=(30, 15)) 

sns.heatmap(corr_matrix, 
            annot=True, 
            fmt=".2f", 
            cmap='coolwarm',
            annot_kws={"size": 8}) 

plt.xticks(rotation=45, ha='right') 
plt.show()

# Drop high correlated variables - important for choosing centroids
Corr_threshold = 0.90
 
num_data = food_data.select_dtypes(include='number').copy()
corr_matrix = num_data.corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
to_drop = [col for col in upper.columns if any(upper[col] > Corr_threshold)]
 
num_data_clean = num_data.drop(columns=to_drop)
print(f"Dropped: {to_drop}")
print(f"Remaining features: {list(num_data_clean.columns)}")



# Missing Values
print(food_data.isnull().sum()) # We have 0 missing values in all columns



# Outliers
num_cols = food_data.select_dtypes(include='number').columns
plt.figure(figsize=(25, 10))
food_data[num_cols].boxplot(rot=45)
plt.title("Boxplot of numeric columns")
plt.show()



# Scalling
scaler = StandardScaler()
food_data_scaled = scaler.fit_transform(num_data_clean)



# Elbow plot - centroids
inertia_kmeans = []
for k in range(2, 26):
    kmeans = KMeans(n_clusters=k, random_state=0).fit(food_data_scaled)
    inertia_kmeans.append(kmeans.inertia_)
 
plt.plot(range(2, 26), inertia_kmeans, marker='o')
plt.xlabel('Number of clusters')
plt.ylabel('K-means (inertia)')
plt.show()



# Final Kmeans
# We choose K=5 or K=6 because that's where the curve stops dropping fast and starts flattening,
# adding more clusters after that gives diminishing returns.
CHOSEN_K = 5
 
km_final = KMeans(n_clusters=CHOSEN_K, random_state=0).fit(food_data_scaled)
food_data['cluster'] = km_final.labels_
 
print(food_data['cluster'].value_counts().sort_index()) #  shows how many food items ended up in each cluster, sorted by cluster number (0 → 4)