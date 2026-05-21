import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os

# --------------------------------------------------
# CONFIGURATION & CONSTANTS
# --------------------------------------------------
st.set_page_config(page_title="Nutritional Food Clusters Explorer", page_icon="🥗", layout="wide", initial_sidebar_state="expanded")

CLUSTER_DESCRIPTIONS = {
    "Moderately Dense Mixed Foods": "Foods with moderate calories and moderate nutrient density, mixing several food types without a single dominant pattern.",
    "Low Calorie, Low Density Foods": "The lightest cluster overall, with low calories, low fat, and low nutritional density.",
    "Extreme High-Calorie Dense Foods": "A very extreme cluster with exceptionally high calories, fat, and density values.",
    "High Density Concentrated Foods": "A highly concentrated cluster with strong calorie and density values, but lower fat than the extreme outlier group.",
    "Mid-Range Mixed Foods": "An intermediate group of mixed foods with mid-range caloric and nutritional intensity."
}

CLUSTER_COLORS = {
    "Moderately Dense Mixed Foods": "#FF99C8", 
    "Low Calorie, Low Density Foods": "#80EAFF", 
    "Extreme High-Calorie Dense Foods": "#FFD166", 
    "High Density Concentrated Foods": "#B588F7", 
    "Mid-Range Mixed Foods": "#06D6A0"
}

NUTRITION_COLS = [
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

# --------------------------------------------------
# DATA LOADING & HELPER FUNCTIONS
# --------------------------------------------------
@st.cache_data
def load_data():
    data = {}
    files = {
        'processed': 'CSV/food_data_processed.csv',
        'scaled': 'CSV/food_data_scaled.csv',
        'modelled': 'CSV/food_data_modelled.csv',
        'pca': 'CSV/food_data_pca_projection.csv',
        'som': 'CSV/food_data_som_mapping.csv'
    }
    
    for key, filename in files.items():
        if os.path.exists(filename):
            try:
                data[key] = pd.read_csv(filename)
            except Exception as e:
                data[key] = None
        else:
            data[key] = None
            
    return data

def get_valid_columns(df, desired_columns):
    if df is None:
        return []
    return [col for col in desired_columns if col in df.columns]

# Load all data
data = load_data()
df_processed = data.get('processed')
df_modelled = data.get('modelled')
df_pca = data.get('pca')
df_som = data.get('som')

# Sort dataframes alphabetically by 'food' to keep UI organized
if df_modelled is not None and 'food' in df_modelled.columns:
    df_modelled = df_modelled.sort_values('food').reset_index(drop=True)
if df_pca is not None and 'food' in df_pca.columns:
    df_pca = df_pca.sort_values('food').reset_index(drop=True)
if df_som is not None and 'food' in df_som.columns:
    df_som = df_som.sort_values('food').reset_index(drop=True)

# Fallback mechanism if modelled is missing but we need an app to run
if df_modelled is None and df_processed is not None:
    st.error("Error: `food_data_modelled.csv` is missing. Please ensure the modelling step is completed.")
    st.stop()
elif df_modelled is None:
    st.error("Error: Dataset files not found in the current directory.")
    st.stop()

# --------------------------------------------------
# APP SIDEBAR NAVIGATION
# --------------------------------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to:", [
    "🏠 1. Overview", 
    "🔍 2. Dataset Explorer", 
    "📊 3. Cluster Profiles", 
    "🎯 4. K-Means Algorithm",
    "🌐 5. PCA Map", 
    "🗺️ 6. SOM Map", 
    "💡 7. Insights"
])

st.sidebar.markdown("---")
st.sidebar.markdown("**Project:** Nutritional Clustering")
st.sidebar.markdown("**Context:** Unsupervised Learning")
st.sidebar.markdown("**Focus:** K-Means, PCA, SOM")

# --------------------------------------------------
# SECTION 1: OVERVIEW
# --------------------------------------------------
if page == "🏠 1. Overview":
    st.title("Nutritional Food Clusters Explorer 🥗")
    st.markdown("### Exploring Nutritional Similarity Using Unsupervised Learning")
    
    st.markdown("""
    Welcome to the Nutritional Food Clusters Explorer! This application takes a complex, multi-dimensional nutritional dataset and groups foods based on their underlying nutritional similarities. 
    
    Rather than manually categorizing foods by their traditional food groups (e.g., "Dairy" or "Meat"), we let the data speak for itself.
    """)
    
    st.markdown("---")
    st.markdown("### 📊 About the Dataset")
    st.markdown("""
    The data powering this application originates from the **[Food Nutrition Dataset on Kaggle](https://www.kaggle.com/datasets/utsavdey1410/food-nutrition-dataset)**. It provides a highly detailed nutritional breakdown for a wide variety of foods.
    
    To ensure consistency for our machine learning models, **all weight-based measurements were standardized to grams per 100 grams (g/100g)** during preprocessing. 
    
    Here is a detailed breakdown of the variables and their original units before standardization:
    
    **🔥 Energy & Basic Macronutrients**
    - **Caloric Value:** Measured in kilocalories (kcal)
    - **Macronutrients:** Protein, Carbohydrates, Dietary Fiber, and Water (originally measured in g/100g)
    
    **🔬 Minerals & Additional Components**
    - **Originally measured in milligrams (mg/100g):** Cholesterol, Sodium, Calcium, Copper, Iron, Magnesium, Manganese, Phosphorus, Potassium, Zinc
    - **Originally measured in micrograms (µg/100g):** Selenium
    
    **💊 Vitamins**
    - **Originally measured in milligrams (mg/100g):** Vitamin B1, Vitamin B2, Vitamin B3, Vitamin B5, Vitamin B6, Vitamin C, Vitamin E
    - **Originally measured in micrograms (µg/100g):** Vitamin A, Vitamin B11, Vitamin B12, Vitamin D, Vitamin K
    
    By standardizing all these diverse scales (from grams down to micrograms) into a single unified unit (g/100g) and then scaling them, we ensure that K-Means, PCA, and SOM algorithms can find true nutritional similarities without being biased by variables with naturally larger numeric ranges (like Sodium vs. Vitamin B12).
    """)
    
    st.markdown("---")
    st.markdown("### ⚙️ Data Preprocessing & Cleaning")
    st.markdown("""
    Before applying the machine learning algorithms, the raw dataset underwent rigorous preprocessing to ensure data quality and model stability:
    
    1. **Data Cleaning & Validation:** 
       - Removed completely empty (zero-value) rows and duplicated entries.
       - Removed physically impossible entries (e.g., foods with >900 kcal/100g or >100g of a single macronutrient).
    2. **Feature Engineering:** 
       - Combined highly correlated variables into logical scores to reduce noise and dimensionality (e.g., `fat_score`, `vitamin_b_score`, and `mineral_score`).
    3. **Outlier Treatment:** 
       - Handled extreme nutritional outliers using **Winsorization** (at the 0.5% and 99.5% percentiles). This capped extreme values without deleting rare but valid foods from the dataset.
    4. **Feature Scaling:** 
       - Applied **Standard Scaling (Z-score normalization)**. This centers all variables around a mean of 0 and a standard deviation of 1, which is a critical step before distance-based clustering algorithms like K-Means and SOM.
    """)
    
    col1, col2, col3 = st.columns(3)
    num_foods = len(df_modelled) if df_modelled is not None else 0
    valid_nutrients = get_valid_columns(df_modelled, NUTRITION_COLS)
    
    col1.metric("Total Foods", f"{num_foods:,}")
    col2.metric("Nutritional Variables", len(valid_nutrients))
    col3.metric("Distinct Clusters", df_modelled['cluster_name'].nunique() if 'cluster_name' in df_modelled.columns else 0)

    st.markdown("---")
    st.markdown("### How We Analyzed The Data")
    
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.info("**1. K-Means Clustering**\n\nGroups similar foods into distinct, non-overlapping clusters based on their overall nutritional profile.")
    with col_b:
        st.info("**2. PCA (Principal Component Analysis)**\n\nProjects many complex nutritional variables into a 2D space so we can easily visualize similarity.")
    with col_c:
        st.info("**3. SOM (Self-Organizing Map)**\n\nCreates a topological 2D grid where nutritionally similar foods are placed in cells near each other.")

    st.markdown("---")
    st.markdown("### Dataset Preview")
    st.markdown("A quick look at the modeled dataset with assigned clusters:")
    
    display_cols = ['food', 'cluster_name'] + valid_nutrients
    display_cols = [c for c in display_cols if c in df_modelled.columns]
    
    st.dataframe(df_modelled[display_cols].head(10), use_container_width=True)
    
    st.caption("👈 **How to use this app:** Use the sidebar on the left to navigate through the interactive explorers and visualizations.")

# --------------------------------------------------
# SECTION 2: DATASET EXPLORER
# --------------------------------------------------
elif page == "🔍 2. Dataset Explorer":
    st.title("Dataset Explorer 🔍")
    st.markdown("Use the filters below to explore how foods differ by nutritional profile and which cluster they belong to.")
    
    # Filters
    col1, col2 = st.columns([1, 2])
    with col1:
        search_query = st.text_input("Search for a specific food:", "")
    with col2:
        if 'cluster_name' in df_modelled.columns:
            cluster_list = sorted(df_modelled['cluster_name'].dropna().unique())
            selected_clusters = st.multiselect("Filter by Cluster(s):", cluster_list, default=[])
        else:
            selected_clusters = []

    st.markdown("**Nutritional Filters:**")
    filter_cols = st.columns(3)
    
    sliders = {}
    valid_numeric = get_valid_columns(df_modelled, ['Caloric Value', 'Protein', 'Carbohydrates', 'Dietary Fiber', 'Sodium', 'Cholesterol'])
    
    units = {
        'Caloric Value': '(kcal)',
        'Protein': '(g/100g)',
        'Carbohydrates': '(g/100g)',
        'Dietary Fiber': '(g/100g)',
        'Sodium': '(g/100g)',
        'Cholesterol': '(g/100g)'
    }
    
    for i, col in enumerate(valid_numeric):
        with filter_cols[i % 3]:
            min_val = float(df_modelled[col].min())
            max_val = float(df_modelled[col].max())
            if pd.isna(min_val) or pd.isna(max_val):
                continue
                
            if max_val <= 1:
                fmt = "%.4f"
                step = 0.0001
            elif max_val <= 10:
                fmt = "%.2f"
                step = 0.01
            else:
                fmt = "%.1f"
                step = 0.1
                
            col_label = f"{col} {units.get(col, '')}"
            sliders[col] = st.slider(col_label, min_value=min_val, max_value=max_val, value=(min_val, max_val), step=step, format=fmt)
            
    # Apply Filters
    filtered_df = df_modelled.copy()
    
    if search_query:
        filtered_df = filtered_df[filtered_df['food'].str.contains(search_query, case=False, na=False)]
        
    if selected_clusters:
        filtered_df = filtered_df[filtered_df['cluster_name'].isin(selected_clusters)]
        
    for col, (min_val, max_val) in sliders.items():
        filtered_df = filtered_df[(filtered_df[col] >= min_val) & (filtered_df[col] <= max_val)]
        
    st.markdown(f"**Found {len(filtered_df)} food(s)**")
    
    display_cols = ['food', 'cluster_name'] + valid_numeric
    st.dataframe(filtered_df[display_cols], use_container_width=True)
    
    # If single food selected, show bar chart
    if len(filtered_df) == 1:
        st.markdown("---")
        st.markdown(f"### Nutritional Profile: {filtered_df.iloc[0]['food']}")
        
        food_data = filtered_df.iloc[0][valid_numeric].to_frame().reset_index()
        food_data.columns = ['Nutrient', 'Value']
        
        fig = px.bar(food_data, x='Nutrient', y='Value', text='Value', 
                     color='Nutrient', title=f"Nutrient Distribution",
                     template="plotly_white")
        fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
        st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# SECTION 3: CLUSTER PROFILES
# --------------------------------------------------
elif page == "📊 3. Cluster Profiles":
    st.title("Cluster Profiles 📊")
    st.markdown("Dive deep into the characteristics of each nutritional cluster.")
    
    if 'cluster_name' in df_modelled.columns:
        cluster_list = sorted(df_modelled['cluster_name'].dropna().unique())
        selected_cluster = st.selectbox("Select a Cluster to Inspect:", cluster_list)
        
        st.markdown("---")
        st.header(selected_cluster)
        
        cluster_desc = CLUSTER_DESCRIPTIONS.get(selected_cluster, "No description available.")
        st.info(f"**Description:** {cluster_desc}")
        
        cluster_df = df_modelled[df_modelled['cluster_name'] == selected_cluster]
        st.metric("Number of Foods in Cluster", len(cluster_df))
        
        # Mean Nutrient Profile Chart
        valid_numeric = get_valid_columns(df_modelled, NUTRITION_COLS)
        if valid_numeric:
            means = cluster_df[valid_numeric].mean().reset_index()
            means.columns = ['Nutrient', 'Average Value']
            
            fig = px.bar(means, x='Nutrient', y='Average Value', 
                         title=f"Average Nutrient Profile for this Cluster",
                         color='Nutrient',
                         template="plotly_white")
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
            
        # Sample table
        st.markdown("### Sample Foods in this Cluster")
        sample_cols = ['food', 'cluster_name'] + valid_numeric
        st.dataframe(cluster_df[sample_cols].head(15), use_container_width=True)
    else:
        st.warning("Cluster data not available.")

# --------------------------------------------------
# SECTION 4: K-MEANS ALGORITHM
# --------------------------------------------------
elif page == "🎯 4. K-Means Algorithm":
    st.title("K-Means Clustering 🎯")
    st.markdown("### How Foods are Grouped Together")
    st.markdown("K-Means is the foundational algorithm used in this project to assign each food into a specific group (cluster). It works by finding the 'center' (centroid) of each group in the multi-dimensional nutritional space and grouping foods with the closest center.")
    
    with st.expander("💡 How does K-Means work?"):
        st.markdown("""
        - **Centroids:** The algorithm starts by placing random 'centers' for the clusters.
        - **Assignment:** Every food item is assigned to the center it is nutritionally closest to.
        - **Update:** The center is then re-calculated based on all the foods assigned to it.
        - **Convergence:** This repeats until the groups stabilize. The final centers represent the 'average' profile of that food group.
        """)
        
    if df_modelled is not None and 'cluster_name' in df_modelled.columns:
        
        st.markdown("---")
        st.markdown("### 1. Choosing the Number of Clusters (Elbow Method)")
        st.markdown("Before running K-Means, we had to decide how many clusters (groups) to create. We use the **Elbow Method**, which calculates the 'inertia' (how tightly grouped the clusters are) for different numbers of clusters.")
        
        df_scaled = data.get('scaled')
        if df_scaled is not None:
            @st.cache_data
            def compute_kmeans_inertia(data_values, max_k=15):
                from sklearn.cluster import KMeans
                inertias = []
                for k in range(2, max_k + 1):
                    kmeans = KMeans(n_clusters=k, random_state=0, n_init=10).fit(data_values)
                    inertias.append(kmeans.inertia_)
                return list(range(2, max_k + 1)), inertias
            
            with st.spinner("Calculating cluster inertias..."):
                k_values, inertias = compute_kmeans_inertia(df_scaled.values)
                
            fig_elbow = px.line(x=k_values, y=inertias, markers=True, 
                                title="Elbow Plot for K-Means",
                                labels={'x': 'Number of Clusters (k)', 'y': 'Inertia'},
                                template="plotly_white")
            
            # Highlight k=5
            fig_elbow.add_vline(x=5, line_dash="dash", line_color="red", annotation_text="Chosen k=5")
            fig_elbow.add_scatter(x=[5], y=[inertias[3]], mode='markers', marker=dict(color='red', size=12), showlegend=False)
            
            fig_elbow.update_layout(height=400)
            st.plotly_chart(fig_elbow, use_container_width=True)
            
            st.info("💡 **Why 5 clusters?** Look at the red dashed line. As we increase the number of clusters from 2 to 5, the inertia drops rapidly. After 5, the curve starts to flatten out, forming an 'elbow'. Adding more clusters beyond 5 yields diminishing returns, so **5** gives us the best balance between simplicity and detail.")
        else:
            st.warning("Scaled data (`food_data_scaled.csv`) is required to generate the Elbow Plot.")

        st.markdown("---")
        st.markdown("### 2. The Nutritional Centroids (Radar Chart)")
        st.markdown("This radar chart shows the 'average shape' (centroid) of each cluster across key macronutrients. Because K-Means calculates distance across all these variables, each cluster ends up with a distinct nutritional fingerprint.")
        
        # Radar Chart for Centroids
        macros = ['Caloric Value', 'Protein', 'Carbohydrates', 'Dietary Fiber', 'fat_score']
        valid_macros = get_valid_columns(df_modelled, macros)
        
        if valid_macros:
            # Normalize between 0 and 1 across centroids for comparable radar chart
            centroids = df_modelled.groupby('cluster_name')[valid_macros].mean()
            centroids_scaled = (centroids - centroids.min()) / (centroids.max() - centroids.min() + 1e-9)
            
            fig_radar = go.Figure()
            for cluster in centroids.index:
                color = CLUSTER_COLORS.get(cluster, "#ccc")
                # Close the polygon by appending the first value
                r_values = centroids_scaled.loc[cluster].values.tolist()
                r_values.append(r_values[0])
                theta_values = valid_macros + [valid_macros[0]]
                
                # Friendly labels
                theta_labels = [t.replace('_', ' ').title() for t in theta_values]
                
                fig_radar.add_trace(go.Scatterpolar(
                    r=r_values,
                    theta=theta_labels,
                    fill='toself',
                    name=cluster,
                    line_color=color,
                    opacity=0.8
                ))
                
            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(visible=False, range=[0, 1])
                ),
                showlegend=True,
                template="plotly_white",
                height=500,
                legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5)
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        st.markdown("---")
        st.markdown("### 3. Clustering in 3D Space")
        st.markdown("While the algorithm uses over 20 variables, we can plot the foods using 3 key macronutrients to see how K-Means physically separates them in space.")
        
        # 3D Scatter
        features_3d = get_valid_columns(df_modelled, ['Caloric Value', 'Protein', 'Carbohydrates'])
        if len(features_3d) == 3:
            fig_3d = px.scatter_3d(
                df_modelled, 
                x=features_3d[0], 
                y=features_3d[1], 
                z=features_3d[2],
                color='cluster_name',
                color_discrete_map=CLUSTER_COLORS,
                hover_name='food',
                opacity=0.7,
                height=700
            )
            fig_3d.update_traces(marker=dict(size=5, line=dict(width=0)))
            fig_3d.update_layout(
                margin=dict(l=0, r=0, b=0, t=0),
                legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
            )
            st.plotly_chart(fig_3d, use_container_width=True)
        else:
            st.warning("Not enough variables for 3D scatter plot.")
    else:
        st.error("Modelling data missing.")

# --------------------------------------------------
# SECTION 5: PCA MAP
# --------------------------------------------------
elif page == "🌐 5. PCA Map":
    st.title("PCA Map 🌐")
    st.markdown("### 2D Projection of Nutritional Space")
    st.markdown("Foods that appear close together in this plot are nutritionally more similar across all measured variables. Principal Component Analysis (PCA) compresses the data so we can see the hidden structure.")
    
    with st.expander("💡 How to read this map?"):
        st.markdown("""
        - **Axes (PC1 and PC2):** These are 'Principal Components'. They don't represent a single nutrient (like sugar or fat), but rather a mathematical combination of all nutrients that captures the most variation in the dataset.
        - **Proximity is Key:** If two foods are close together on this map, it means their overall nutritional profiles are very similar. 
        - **Clusters in Space:** The colors represent the clusters found by the K-Means algorithm. You can see how these clusters group naturally in the 2D space.
        - **Outliers:** Foods that are far away from the center or far from others are nutritionally distinct or extreme in some way.
        - **Hover for Details:** You can hover over any point to see the specific food name, its cluster, and key nutritional values to understand why it was placed there.
        """)
    
    if df_pca is not None and 'PC1' in df_pca.columns and 'PC2' in df_pca.columns:
        
        # Merge for richer hover info if possible
        if df_modelled is not None:
            hover_cols = get_valid_columns(df_modelled, ['Caloric Value', 'Protein', 'Nutrition Density'])
            if hover_cols:
                merge_cols = ['food'] + [c for c in hover_cols if c not in df_pca.columns]
                map_df = pd.merge(df_pca, df_modelled[merge_cols], on='food', how='left')
            else:
                map_df = df_pca.copy()
        else:
            map_df = df_pca.copy()

        # Filters
        cluster_list = sorted(map_df['cluster_name'].dropna().unique()) if 'cluster_name' in map_df.columns else []
        selected_clusters = st.multiselect("Highlight Clusters:", cluster_list, default=cluster_list)
        
        if selected_clusters:
            map_df = map_df[map_df['cluster_name'].isin(selected_clusters)]

        # Determine hover data
        hover_data_dict = {'food': True, 'cluster_name': True, 'cluster_description': False, 'PC1': False, 'PC2': False}
        if 'cluster_description' not in map_df.columns:
            map_df['cluster_description'] = map_df['cluster_name'].map(CLUSTER_DESCRIPTIONS)
        
        for col in ['Caloric Value', 'Protein', 'Nutrition Density']:
            if col in map_df.columns:
                hover_data_dict[col] = True

        fig = px.scatter(
            map_df, 
            x='PC1', 
            y='PC2', 
            color='cluster_name',
            hover_name='food',
            hover_data=hover_data_dict,
            color_discrete_map=CLUSTER_COLORS,
            title="PCA Scatter Plot of Foods",
            template="plotly_white",
            opacity=0.7,
            height=600
        )
        
        fig.update_layout(
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=-0.3,
                xanchor="center",
                x=0.5,
                title=None
            ),
            margin=dict(l=20, r=20, t=40, b=20)
        )
        
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.error("PCA projection data (`food_data_pca_projection.csv`) is missing or invalid.")

# --------------------------------------------------
# SECTION 6: SOM MAP
# --------------------------------------------------
elif page == "🗺️ 6. SOM Map":
    st.title("Self-Organizing Map (SOM) 🗺️")
    st.markdown("The Self-Organizing Map translates a highly complex, multi-dimensional nutritional dataset into a simple 2D map. Think of it as a **map of nutritional neighborhoods**. Foods placed in the same or neighboring cells share very similar nutritional profiles, while foods placed far apart are fundamentally different.")
    
    with st.expander("💡 How to read this map?"):
        st.markdown("""
        - **Axes (X and Y):** They don't represent a specific nutrient (like Protein or Fat). They just create the 2D space.
        - **Neighborhoods:** The key rule is proximity. If two foods are close, they are nutritionally alike.
        - **Hit Map:** Shows the "density" or population of each cell. A darker cell means many foods mapped to that exact same nutritional profile.
        - **Cluster Map:** Shows the dominant food group in each area, helping you see the borders between different types of foods.
        - **Feature Gradients:** Allows you to see how a specific nutrient is distributed across the map, explaining *why* foods were placed there.
        """)
        
    if df_som is not None and 'som_x' in df_som.columns and 'som_y' in df_som.columns:
        
        # Merge nutrients for the inspector and feature gradients
        if df_modelled is not None:
            nutrients = get_valid_columns(df_modelled, ['Caloric Value', 'Protein', 'Carbohydrates', 'Dietary Fiber', 'Sodium', 'Cholesterol'])
            merge_cols = ['food'] + [c for c in nutrients if c not in df_som.columns]
            som_full = pd.merge(df_som, df_modelled[merge_cols], on='food', how='left')
        else:
            som_full = df_som.copy()
            nutrients = []

        col1, col2 = st.columns(2)
        
        # A. SOM Hit Map
        with col1:
            st.subheader("Hit Map (Density)")
            hit_counts = df_som.groupby(['som_x', 'som_y']).size().reset_index(name='count')
            
            fig_hits = px.density_heatmap(
                hit_counts, x='som_x', y='som_y', z='count',
                color_continuous_scale="Blues",
                title="Number of Foods per Cell",
                template="plotly_white"
            )
            # Ensure grid looks square
            fig_hits.update_yaxes(scaleanchor="x", scaleratio=1)
            st.plotly_chart(fig_hits, use_container_width=True)

        # B. SOM Cluster Map
        with col2:
            st.subheader("Dominant Cluster Map")
            if 'cluster_name' in df_som.columns:
                # Find most frequent cluster per cell
                dominant_clusters = df_som.groupby(['som_x', 'som_y'])['cluster_name'].agg(lambda x: x.mode()[0]).reset_index()
                
                fig_clusters = px.scatter(
                    dominant_clusters, x='som_x', y='som_y', 
                    color='cluster_name',
                    color_discrete_map=CLUSTER_COLORS,
                    title="Most Common Cluster per Cell",
                    template="plotly_white",
                    height=500
                )
                fig_clusters.update_traces(marker=dict(symbol='square', size=24, line=dict(width=1, color='DarkSlateGrey')))
                fig_clusters.update_layout(showlegend=False)
                fig_clusters.update_yaxes(scaleanchor="x", scaleratio=1)
                st.plotly_chart(fig_clusters, use_container_width=True)
            else:
                st.warning("Cluster mappings not found in SOM data.")

        st.markdown("---")
        st.markdown("### Feature Gradients (Why are foods placed here?)")
        st.markdown("By selecting a nutrient below, you can see how it is distributed across the map. This helps you understand what drives the formation of different neighborhoods. For example, you might notice that the top-left corner is the 'high protein' zone.")
        
        if nutrients:
            feature = st.selectbox("Select a Nutrient to visualize its distribution across the map:", nutrients)
            
            fig_feature = px.density_heatmap(
                som_full, x='som_x', y='som_y', z=feature, histfunc="avg",
                color_continuous_scale="Viridis",
                title=f"Average {feature} per Cell",
                template="plotly_white",
                text_auto=".2f" if som_full[feature].max() <= 10 else ".0f"
            )
            fig_feature.update_yaxes(scaleanchor="x", scaleratio=1)
            st.plotly_chart(fig_feature, use_container_width=True)

        st.markdown("---")
        st.markdown("### Inspect a Specific SOM Cell")
        
        max_x = int(df_som['som_x'].max())
        max_y = int(df_som['som_y'].max())
        
        sel_col1, sel_col2, _ = st.columns([1, 1, 2])
        with sel_col1:
            selected_x = st.number_input("Select X coordinate", min_value=0, max_value=max_x, value=0)
        with sel_col2:
            selected_y = st.number_input("Select Y coordinate", min_value=0, max_value=max_y, value=0)
            
        cell_foods = som_full[(som_full['som_x'] == selected_x) & (som_full['som_y'] == selected_y)]
        
        if len(cell_foods) > 0:
            st.success(f"Found {len(cell_foods)} foods mapped to cell ({selected_x}, {selected_y})")
            display_cols = ['food', 'cluster_name'] + nutrients
            st.dataframe(cell_foods[display_cols], use_container_width=True)
        else:
            st.info("No foods are mapped to this specific cell.")

    else:
        st.error("SOM mapping data (`food_data_som_mapping.csv`) is missing or invalid.")

# --------------------------------------------------
# SECTION 7: INSIGHTS
# --------------------------------------------------
elif page == "💡 7. Insights":
    st.title("Key Insights 💡")
    st.markdown("Explore these automatically generated takeaways to better understand the nutritional landscape.")
    
    if df_modelled is not None and 'cluster_name' in df_modelled.columns:
        
        # Calculate cluster means
        numeric_cols = get_valid_columns(df_modelled, NUTRITION_COLS)
        cluster_means = df_modelled.groupby('cluster_name')[numeric_cols].mean()
        
        # Generate Insights with different clusters
        insights_data = []
        
        if 'Caloric Value' in cluster_means.columns:
            c = cluster_means['Caloric Value'].idxmax()
            insights_data.append(("🔥 Highest Energy", c, "has the highest average caloric content among all groups."))
            
            c_min = cluster_means['Caloric Value'].idxmin()
            insights_data.append(("🍃 Lightest Foods", c_min, "has the lowest average calories, representing the lightest foods."))
            
        if 'Water' in cluster_means.columns:
            c = cluster_means['Water'].idxmax()
            insights_data.append(("💧 Most Hydrating", c, "has the highest water content, making it the most hydrating group."))
            
        if 'Protein' in cluster_means.columns:
            c = cluster_means['Protein'].idxmax()
            insights_data.append(("💪 Protein Powerhouse", c, "stands out for having the absolute highest average protein content."))
            
        if 'Dietary Fiber' in cluster_means.columns:
            c = cluster_means['Dietary Fiber'].idxmax()
            insights_data.append(("🌾 Fiber Rich", c, "is the leading source of dietary fiber, separating it clearly from processed foods."))

        # Display Insights
        st.markdown("### High-Level Summary")
        
        # We will render 2 insights per row
        for i in range(0, len(insights_data), 2):
            cols = st.columns(2)
            for j in range(2):
                if i + j < len(insights_data):
                    title, cluster, desc = insights_data[i + j]
                    color = CLUSTER_COLORS.get(cluster, "#ccc")
                    
                    with cols[j]:
                        st.markdown(f"""
                        <div style="background-color: #ffffff; padding: 20px; border-radius: 12px; border-left: 8px solid {color}; margin-bottom: 15px; box-shadow: 2px 4px 10px rgba(0,0,0,0.05); height: 140px;">
                            <h4 style="margin-top: 0px; margin-bottom: 10px; color: #333;">{title}</h4>
                            <p style="margin: 0px; font-size: 15px; color: #555;"><b>{cluster}</b> {desc}</p>
                        </div>
                        """, unsafe_allow_html=True)
            
        st.markdown("---")
        st.markdown("### Top Representative Foods by Cluster")
        st.markdown("Here are 3 example foods from each cluster to help ground the abstract clusters into real-world items:")
        
        cluster_list = sorted(df_modelled['cluster_name'].unique())
        
        # Grid of cards for representative foods (3 columns)
        for i in range(0, len(cluster_list), 3):
            cols = st.columns(3)
            for j in range(3):
                if i + j < len(cluster_list):
                    cluster = cluster_list[i + j]
                    foods = df_modelled[df_modelled['cluster_name'] == cluster]['food'].sample(n=3, random_state=42).tolist()
                    color = CLUSTER_COLORS.get(cluster, "#ccc")
                    
                    food_list_html = "".join([f"<li style='margin-bottom: 8px;'>{f}</li>" for f in foods])
                    
                    with cols[j]:
                        st.markdown(f"""
                        <div style="background-color: #ffffff; padding: 20px; border-radius: 12px; border-top: 6px solid {color}; margin-bottom: 20px; box-shadow: 2px 4px 10px rgba(0,0,0,0.05); height: 180px;">
                            <h5 style="margin-top: 0px; color: #333; font-size: 16px;">{cluster}</h5>
                            <ul style="padding-left: 20px; color: #555; font-size: 14px; margin-top: 10px;">
                                {food_list_html}
                            </ul>
                        </div>
                        """, unsafe_allow_html=True)
            
    else:
        st.error("Modelling data is required to generate insights.")

# requirements:
# streamlit
# pandas
# numpy
# plotly

# Run with: streamlit run app_final.py
