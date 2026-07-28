# 🍽️ Food Data Unsupervised Learning Project

**Machine Learning II – NOVA IMS Data Science Degree**

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)

## 📖 Project Overview

This project applies **unsupervised machine learning techniques** to analyze and cluster food data. By exploring nutritional content, processing levels, and other characteristics, the project aims to identify distinct groups of food items, providing insights into food categories and dietary patterns.

---

## ⚙️ Tech Stack

- **Data Processing & Analysis:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (PCA, Clustering Algorithms)
- **Visualization:** Matplotlib, Seaborn
- **Web App:** Streamlit

---

## 🗂️ Repository Structure

```text
ML-Project---Unsupervised-Learning/
├── CSV/                                         # Data files at various stages
│   ├── food_data.csv                            # Raw food dataset
│   ├── food_data_cor.csv                        # Correlation matrix data
│   ├── food_data_modelled.csv                   # Data ready for modelling
│   ├── food_data_pca_projection.csv             # PCA reduced data
│   ├── food_data_processed.csv                  # Cleaned and processed data
│   ├── food_data_scaled.csv                     # Scaled feature data
│   └── food_data_som_mapping.csv                # SOM mapping results
├── .gitignore
├── app_final.py                                 # Streamlit web application
├── LICENSE
├── modelling.py                                 # Machine learning model scripts
├── preprocessing.py                             # Data cleaning and preparation scripts
└── unit_cor.py                                  # Correlation analysis scripts
```

---

## 🚀 How to Run

### 1. Clone the Repository

Clone the repository and navigate to the project folder:

```bash
git clone https://github.com/your-username/ML-Project---Unsupervised-Learning.git
cd ML-Project---Unsupervised-Learning
```

> **Note:** Replace `your-username` and the repository name with the actual repository URL if it differs.

---

### 2. Install Required Dependencies

A `requirements.txt` file is not currently present in the repository. Install the required libraries manually:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn streamlit
```

---

### 3. Run Data Processing (Optional)

If you want to re-run the data preparation and modelling pipeline:

```bash
python preprocessing.py
python unit_cor.py
python modelling.py
```

---

### 4. Launch the Web App

Start the Streamlit dashboard to explore the clustering results and insights:

```bash
streamlit run app_final.py
```

---

## 🎯 Project Goals

- Clean and preprocess food-related datasets.
- Explore relationships between nutritional variables.
- Reduce dimensionality using **Principal Component Analysis (PCA)**.
- Apply unsupervised learning techniques to identify food clusters.
- Visualize and interpret dietary patterns through an interactive dashboard.

---

## 📄 License

This project is distributed under the terms specified in the `LICENSE` file.
