import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Dataset
food_data = pd.read_csv('food_data.csv')
print(food_data.head())
print(food_data.info())

# Remove the 2 first columns
food_data.drop(['Unnamed: 0.1', 'Unnamed: 0'], axis=1, inplace=True)
print(food_data.head())

# Correlations - tirar as mais correlacionadas
corr_matrix = food_data.select_dtypes(include='number').corr()
# Aumente a largura (figsize) para dar espaço horizontal
plt.figure(figsize=(30, 15)) 

sns.heatmap(corr_matrix, 
            annot=True, 
            fmt=".2f", 
            cmap='coolwarm',
            annot_kws={"size": 8}) # Diminuir o tamanho da fonte dos números

plt.xticks(rotation=45, ha='right') # Rotacionar nomes das colunas para não sobrepor
plt.show()

# Missing Values
# How many missing values 
print(food_data.isnull().sum()) # We have 0 missing values in all columns

# Outliers
# Boxplot
num_cols = food_data.select_dtypes(include='number').columns
plt.figure(figsize=(25, 10))
food_data[num_cols].boxplot(rot=45)
plt.title("Boxplot of numeric columns")
plt.show()

# Scalling

