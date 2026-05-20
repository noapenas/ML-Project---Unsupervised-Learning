import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os

# --------------------------------------------------
# CONFIGURATION & CONSTANTS
# --------------------------------------------------
st.set_page_config(page_title="Nutritional Food Clusters Explorer", layout="wide", initial_sidebar_state="expanded")

CLUSTER_DESCRIPTIONS = {
    "Moderately Dense Mixed Foods": "Foods with moderate calories and moderate nutrient density, mixing several food types without a single dominant pattern.",
    "Low Calorie, Low Density Foods": "The lightest cluster overall, with low calories, low fat, and low nutritional density.",
    "Extreme High-Calorie Dense Foods": "A very extreme cluster with exceptionally high calories, fat, and density values.",
    "High Density Concentrated Foods": "A highly concentrated cluster with strong calorie and density values, but lower fat than the extreme outlier group.",
    "Mid-Range Mixed Foods": "An intermediate group of mixed foods with mid-range caloric and nutritional intensity."
}

CLUSTER_COLORS = {
    "Moderately Dense Mixed Foods": "#E63946", 
    "Low Calorie, Low Density Foods": "#F4A261", 
    "Extreme High-Calorie Dense Foods": "#2A9D8F", 
    "High Density Concentrated Foods": "#E9C46A", 
    "Mid-Range Mixed Foods": "#264653"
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
    "1. Overview", 
    "2. Dataset Explorer", 
    "3. Cluster Profiles", 
    "4. PCA Map", 
    "5. SOM Map", 
    "6. Insights"
])

st.sidebar.markdown("---")
st.sidebar.markdown("**Project:** Nutritional Clustering")
st.sidebar.markdown("**Context:** Unsupervised Learning")

# --------------------------------------------------
# SECTION 1: OVERVIEW
# --------------------------------------------------
if page == "1. Overview":
    st.title("Nutritional Food Clusters Explorer 🥗")
    st.markdown("### Exploring Nutritional Similarity Using Unsupervised Learning")
    
    st.markdown("""
    Welcome to the Nutritional Food Clusters Explorer! This application takes a complex, multi-dimensional nutritional dataset and groups foods based on their underlying nutritional similarities. 
    
    Rather than manually categorizing foods by their traditional food groups (e.g., "Dairy" or "Meat"), we let the data speak for itself.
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
elif page == "2. Dataset Explorer":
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
elif page == "3. Cluster Profiles":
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
# SECTION 4: PCA MAP
# --------------------------------------------------
elif page == "4. PCA Map":
    st.title("PCA Map 🌐")
    st.markdown("### 2D Projection of Nutritional Space")
    st.markdown("Foods that appear close together in this plot are nutritionally more similar across all measured variables. Principal Component Analysis (PCA) compresses the data so we can see the hidden structure.")
    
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
# SECTION 5: SOM MAP
# --------------------------------------------------
elif page == "5. SOM Map":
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
# SECTION 6: INSIGHTS
# --------------------------------------------------
elif page == "6. Insights":
    st.title("Key Insights 💡")
    st.markdown("Automatically generated takeaways based on the cluster profiles.")
    
    if df_modelled is not None and 'cluster_name' in df_modelled.columns:
        
        # Calculate cluster means
        numeric_cols = get_valid_columns(df_modelled, NUTRITION_COLS)
        cluster_means = df_modelled.groupby('cluster_name')[numeric_cols].mean()
        
        # Generate Insights
        insights = []
        
        if 'Caloric Value' in cluster_means.columns:
            max_cal_cluster = cluster_means['Caloric Value'].idxmax()
            insights.append(f"🔥 **{max_cal_cluster}** has the highest average caloric content among all groups.")
            
        if 'Protein' in cluster_means.columns:
            max_prot_cluster = cluster_means['Protein'].idxmax()
            insights.append(f"💪 **{max_prot_cluster}** stands out for having the absolute highest average protein content.")
            
        if 'Dietary Fiber' in cluster_means.columns:
            max_fiber_cluster = cluster_means['Dietary Fiber'].idxmax()
            insights.append(f"🌾 **{max_fiber_cluster}** is the leading source of dietary fiber, separating it clearly from processed or animal-based foods.")
            
        if 'Nutrition Density' in cluster_means.columns:
            max_dense_cluster = cluster_means['Nutrition Density'].idxmax()
            insights.append(f"⭐ **{max_dense_cluster}** represents the most nutrient-dense profile relative to calories.")

        # Display Insights
        st.markdown("### High-Level Summary")
        for ins in insights:
            st.markdown(f"- {ins}")
            
        st.markdown("---")
        st.markdown("### Top Representative Foods by Cluster")
        st.markdown("Here are 3 example foods from each cluster to help ground the abstract clusters into real-world items:")
        
        cluster_list = sorted(df_modelled['cluster_name'].unique())
        
        # Use columns to make it readable
        for i in range(0, len(cluster_list), 2):
            col1, col2 = st.columns(2)
            
            # Left column
            cluster1 = cluster_list[i]
            foods_c1 = df_modelled[df_modelled['cluster_name'] == cluster1]['food'].head(3).tolist()
            with col1:
                st.markdown(f"**{cluster1}**")
                for f in foods_c1:
                    st.markdown(f"- {f}")
            
            # Right column
            if i + 1 < len(cluster_list):
                cluster2 = cluster_list[i + 1]
                foods_c2 = df_modelled[df_modelled['cluster_name'] == cluster2]['food'].head(3).tolist()
                with col2:
                    st.markdown(f"**{cluster2}**")
                    for f in foods_c2:
                        st.markdown(f"- {f}")
            
            st.markdown("<br>", unsafe_allow_html=True)
            
    else:
        st.error("Modelling data is required to generate insights.")

# requirements:
# streamlit
# pandas
# numpy
# plotly

# Run with: streamlit run app_final.py
