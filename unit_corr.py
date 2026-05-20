import pandas as pd

# 1. Load data
food_data = pd.read_csv('CSV/food_data.csv')

# 2. Define the columns that need to be converted
mg_columns = [
    'Cholesterol', 'Sodium', 'Vitamin B1', 'Vitamin B2', 
    'Vitamin B3', 'Vitamin B5', 'Vitamin B6', 'Vitamin C',
    'Vitamin E', 'Calcium', 'Copper', 'Iron', 'Magnesium', 
    'Manganese', 'Phosphorus', 'Potassium', 'Zinc'
]

ug_columns = ['Vitamin A', 'Vitamin B11', 'Vitamin B12', 'Vitamin D', 'Vitamin K', 'Selenium']

# 3. Create a copy of the original dataset
food_data_corr = food_data.copy()

# 4. Replace ONLY the target columns with the converted values in g/100g
# (Dividing by 1,000 converts mg to g)
food_data_corr[mg_columns] = food_data_corr[mg_columns] / 1000

# (Dividir por 1.000.000 converte µg para g)
food_data_corr[ug_columns] = food_data_corr[ug_columns] / 1000000

# 5. Save the new dataset with all columns (original + converted)
# index=False prevents columns like 'Unnamed 0' from being multiplied in the future
food_data_corr.to_csv('food_data_corr.csv', index=False)

# Quick visual validation
print("Original structure:", food_data.shape)
print("New structure:", food_data_corr.shape)

