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

n = len(corr_matrix.columns)
fig_size = max(20, n * 0.6)  # escala automática com o nº de variáveis

plt.figure(figsize=(20, 20))  # aumenta bastante

sns.heatmap(corr_matrix, 
            annot=True, 
            fmt=".2f", 
            cmap='coolwarm',
            annot_kws={"size": 6},  # letra pequena
            square=True,
            linewidths=0.5)

plt.xticks(rotation=45, ha='right', fontsize=8)
plt.yticks(rotation=0, fontsize=8)
plt.tight_layout()
plt.show()
plt.savefig('heatmap.png', dpi=150, bbox_inches='tight')


# Feature engineering
# Based on the heatmap, we identified groups of highly correlated variables
# and combined them into meaningful scores

# Fat group (Fat, Saturated Fats, Monounsaturated Fats, Polyunsaturated Fats ~0.7-0.96)
food_data['fat_score'] = food_data[['Fat', 'Saturated Fats', 'Monounsaturated Fats', 'Polyunsaturated Fats']].sum(axis=1)

# B Vitamins group (B1, B2, B3, B5, B6 correlated ~0.5-0.83)
food_data['vitamin_b_score'] = food_data[['Vitamin B1', 'Vitamin B2', 'Vitamin B3', 'Vitamin B5', 'Vitamin B6', 'Vitamin B11', 'Vitamin B12']].sum(axis=1)

# Minerals group (Phosphorus, Potassium, Magnesium correlated ~0.6-0.88)
food_data['mineral_score'] = food_data[['Phosphorus', 'Potassium', 'Magnesium']].sum(axis=1)

print(food_data[['fat_score', 'vitamin_b_score', 'mineral_score', 'protein_per_calorie']].head())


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


# 1 model is still missing 
