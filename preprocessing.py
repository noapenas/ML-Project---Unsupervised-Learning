import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from scipy.stats.mstats import winsorize


# Load Dataset
<<<<<<< HEAD
food_data = pd.read_csv('CSV/food_data_corr.csv')
=======
food_data = pd.read_csv('CSV/food_data_cor.csv')
>>>>>>> feature-engineering
print(food_data.head())
print(food_data.info())
print(f'Original shape: {food_data.shape}')


# Remove the 2 first columns (unnamed index columns)
food_data.drop(['Unnamed: 0.1', 'Unnamed: 0'], axis=1, inplace=True, errors='ignore')
print(food_data.head())
print(f'Shape after removing redundant columns: {food_data.shape}')


# Remove rows where all numeric values are zero
numeric_cols_initial = food_data.select_dtypes(include='number').columns
zero_rows_mask = (food_data[numeric_cols_initial] == 0).all(axis=1)
print(f'Rows with all numeric values equal to zero: {zero_rows_mask.sum()}')

food_data = food_data.loc[~zero_rows_mask].copy()
print(f'Shape after removing fully-zero rows: {food_data.shape}')


# Remove duplicated rows
print(f'Duplicated rows before removal: {food_data.duplicated().sum()}')
food_data = food_data.drop_duplicates().reset_index(drop=True)
print(f'Shape after removing duplicates: {food_data.shape}')


# Correlation Heatmap
corr = food_data.corr(numeric_only=True)

plt.figure(figsize=(12, 10))
sns.heatmap(corr, annot=False, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.show()


# Feature engineering
# Based on the heatmap, we identified groups of highly correlated variables
# and combined them into meaningful scores


# Fat group
food_data['fat_score'] = food_data[['Fat', 'Saturated Fats', 'Monounsaturated Fats', 'Polyunsaturated Fats']].sum(axis=1)


# B Vitamins group
food_data['vitamin_b_score'] = food_data[['Vitamin B1', 'Vitamin B2', 'Vitamin B3', 'Vitamin B5', 'Vitamin B6', 'Vitamin B11', 'Vitamin B12']].sum(axis=1)


# Minerals group
food_data['mineral_score'] = food_data[['Phosphorus', 'Potassium', 'Magnesium']].sum(axis=1)


print(food_data[['fat_score', 'vitamin_b_score', 'mineral_score']].head())


# Missing Values
print(food_data.isnull().sum())   # This dataset has no missing values after cleaning

# Remove food items that are physically impossible
# If 100g of pure fat is 900kcal, nothing can have more than that.
# Similarly, no single nutrient can weigh more than 100g.

invalid_rows = (food_data['Caloric Value'] > 900) | (food_data['Protein'] > 100) | (food_data['Fat'] > 100)

print(f"Removing {invalid_rows.sum()} rows with scale/physical errors.")

# Keep only valid rows
food_data = food_data[~invalid_rows]
<<<<<<< HEAD
=======

<<<<<<< HEAD
=======
>>>>>>> feature-engineering

>>>>>>> preprocessing
# Define final variables to keep for modelling
features_to_keep = [
    'Caloric Value',
    'Carbohydrates',
    'Protein',
    'Dietary Fiber',
    'Cholesterol',
    'Sodium',
    'Water',
    'Vitamin C',
    'Vitamin D',
    'Vitamin E',
    'Vitamin K',
    'Calcium',
    'Copper',
    'Iron',
    'Magnesium',
    'Manganese',
    'Phosphorus',
    'Potassium',
    'Selenium',
    'Zinc',
    'Nutrition Density',
    'fat_score',
    'vitamin_b_score',
    'mineral_score'
]


# Keep only the variables that actually exist in the dataset
features_to_keep = [col for col in features_to_keep if col in food_data.columns]


# Build the final modelling dataframe
num_data_clean = food_data[features_to_keep].copy()
print(f'Remaining features: {list(num_data_clean.columns)}')
print(f'Shape for modelling: {num_data_clean.shape}')


# Outliers
plt.figure(figsize=(25, 10))
num_data_clean.boxplot(rot=45)
plt.title('Boxplot BEFORE outlier treatment')
plt.tight_layout()
plt.show()

<<<<<<< HEAD
=======
<<<<<<< HEAD
=======

>>>>>>> feature-engineering
>>>>>>> preprocessing
# Choose the numeric columns to treat (all that are in num_data_clean)
cols_to_treat = num_data_clean.columns

def treat_outliers_winsorize(df, columns, lower_q=0.005, upper_q=0.005):
    df_out = df.copy()
    for col in columns:
        df_out[col] = winsorize(df_out[col], limits=(lower_q, upper_q))
    return df_out

num_data_clean = treat_outliers_winsorize(num_data_clean, cols_to_treat, lower_q=0.005, upper_q=0.005)

<<<<<<< HEAD
# Boxplot AFTER treatment to see the difference
=======
# Visualisation AFTER treatment to see the difference
>>>>>>> feature-engineering
plt.figure(figsize=(25, 10))
num_data_clean.boxplot(rot=45)
plt.title('Boxplot AFTER outlier treatment')
plt.tight_layout()
plt.show()


# StandardScaler to normalize features — required for K-Means
# which is sensitive to variable scale differences
scaler = StandardScaler()
food_data_scaled = scaler.fit_transform(num_data_clean)
food_data_scaled = pd.DataFrame(food_data_scaled, columns=num_data_clean.columns)


# Save for modelling
food_data.to_csv('CSV/food_data_processed.csv', index=False)
food_data_scaled.to_csv('CSV/food_data_scaled.csv', index=False)


print('Saved food_data_scaled.csv and food_data_processed.csv')
print(f'Processed dataset shape: {food_data.shape}')
print(f'Scaled dataset shape: {food_data_scaled.shape}')