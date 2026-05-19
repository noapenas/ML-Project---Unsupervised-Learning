import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

# Page configuration
st.set_page_config(
    page_title="Nutritional Unsupervised Learning",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (CSS)
st.markdown("""
<style>
    /* Premium aesthetics */
    body {
        font-family: 'Inter', sans-serif;
    }
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #e4e9f2 100%);
    }
    h1, h2, h3 {
        color: #1a202c;
        font-weight: 700;
    }
    .css-1d391kg {
        background: rgba(255, 255, 255, 0.85);
        border-radius: 15px;
        padding: 25px;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.05);
        backdrop-filter: blur(10px);
        margin-bottom: 20px;
    }
    .metric-card {
        background: white;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.04);
        border-left: 5px solid #4C51BF;
    }
    .metric-card h4 {
        margin: 0;
        color: #718096;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-card h2 {
        margin: 10px 0 0 0;
        color: #2d3748;
        font-size: 1.8rem;
    }
</style>
""", unsafe_allow_html=True)

# Data Loading with caching
@st.cache_data
def load_data():
    df_processed = pd.read_csv("food_data_processed.csv")
    df_modelled = pd.read_csv("food_data_modelled.csv")
    df_pca = pd.read_csv("food_data_pca_projection.csv")
    df_som = pd.read_csv("food_data_som_mapping.csv")
    
    df_main = df_processed.copy()
    
    cluster_names = {}
    cluster_descriptions = {}
    
    if 'cluster_kmeans' in df_modelled.columns:
        df_main['Cluster_Int'] = df_modelled['cluster_kmeans']
        
        # Calculate cluster profiles
        key_cols = ['Caloric Value', 'Fat', 'Carbohydrates', 'Protein', 'Dietary Fiber', 'Sodium', 'Water', 'Nutrition Density', 'mineral_score', 'vitamin_b_score', 'fat_score']
        available_cols = [c for c in key_cols if c in df_main.columns]
        cluster_means = df_main.groupby('Cluster_Int')[available_cols].mean()
        
        # Normalize
        cluster_means_norm = (cluster_means - cluster_means.min()) / (cluster_means.max() - cluster_means.min() + 1e-9)
        
        unassigned = set(cluster_means.index)
        
        def get_best_cluster(feature):
            if not unassigned or feature not in cluster_means_norm.columns: return None
            best_c = max(unassigned, key=lambda c: cluster_means_norm.loc[c, feature])
            unassigned.remove(best_c)
            return best_c

        c_water = min(unassigned, key=lambda c: cluster_means_norm.loc[c, 'Caloric Value'])
        if c_water is not None:
            cluster_names[c_water] = "Low Calorie / Water-Rich Foods"
            cluster_descriptions[c_water] = "This group contains foods with high water content and below-average calories, typically fresh produce or beverages."
            unassigned.remove(c_water)

        c_fat = get_best_cluster('Fat')
        if c_fat is not None:
            cluster_names[c_fat] = "High Fat / High Calorie Foods"
            cluster_descriptions[c_fat] = "This group is characterized by high fat and calorie content, often representing oils, butter, or heavy sweets."

        c_protein = get_best_cluster('Protein')
        if c_protein is not None:
            cluster_names[c_protein] = "High Protein Foods"
            cluster_descriptions[c_protein] = "This group contains foods with above-average protein and moderate calories, such as meats and legumes."

        c_carbs = get_best_cluster('Carbohydrates')
        if c_carbs is not None:
            cluster_names[c_carbs] = "Carbohydrate-Rich Foods"
            cluster_descriptions[c_carbs] = "This group is dominated by carbohydrates, commonly including breads, pastas, cereals, and sweet treats."

        # Any remaining
        for c in list(unassigned):
            best_feat = cluster_means_norm.loc[c].idxmax()
            if best_feat == 'Nutrition Density':
                name = "Nutrient-Dense Mixed Foods"
                desc = "This group is highly nutrient-dense, providing significant vitamins and minerals per calorie."
            elif best_feat == 'Dietary Fiber':
                name = "Fiber-Rich Plant Foods"
                desc = "Foods rich in dietary fiber, promoting good digestion."
            elif best_feat == 'mineral_score':
                name = "Mineral-Dense Foods"
                desc = "Foods that provide a very high concentration of essential minerals."
            else:
                name = f"High {best_feat} Foods"
                desc = f"This group stands out for its high levels of {best_feat}."
            cluster_names[c] = name
            cluster_descriptions[c] = desc
            
        df_main['Cluster'] = df_main['Cluster_Int'].map(cluster_names)
        df_main['Cluster_Desc'] = df_main['Cluster_Int'].map(cluster_descriptions)
        
    df_main['PC1'] = df_pca['PC1']
    df_main['PC2'] = df_pca['PC2']
    
    if 'som_x' in df_som.columns:
        df_main['SOM_X'] = df_som['som_x']
        df_main['SOM_Y'] = df_som['som_y']
        
    return df_main, cluster_names, cluster_descriptions

try:
    df, cluster_names, cluster_descriptions = load_data()
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

# Helper function for generating colors
color_discrete_sequence = px.colors.qualitative.Pastel

# Sidebar
st.sidebar.title("🥗 NutriML App")
st.sidebar.markdown("### Unsupervised Learning applied to Nutritional Data.")
st.sidebar.markdown("Navigate through the sections to explore the results of K-Means, PCA, and SOM.")
pages = ["Overview", "Dataset Explorer", "K-Means Clusters", "PCA Visualization", "SOM Visualization", "Insights"]
selection = st.sidebar.radio("Go to:", pages)

st.sidebar.markdown("---")
st.sidebar.markdown("Built for **15-minute live class presentation**.")

# ----------------- OVERVIEW PAGE -----------------
if selection == "Overview":
    st.title("🥗 Nutritional Profiling with Machine Learning")
    
    st.markdown("""
    ### Project Context
    This application demonstrates the power of unsupervised learning to discover hidden patterns in nutritional data. 
    By analyzing various macronutrients and micronutrients in different food items, we've clustered them into groups with similar nutritional profiles.
    
    ### Methodology
    For this project, three primary techniques were applied:
    - **K-Means Clustering:** Grouped the foods into distinct dietary categories based on nutrient similarity.
    - **Principal Component Analysis (PCA):** Reduced the dimensionality of our 30+ nutritional features to 2 main components, allowing us to visualize the complex data in 2D.
    - **Self-Organizing Maps (SOM):** Created a topological map where similar foods are placed closer to each other on a 2D grid.
    """)
    
    st.markdown("---")
    
    st.markdown("### Data Glimpse")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"<div class='metric-card'><h4>Total Foods</h4><h2>{len(df)}</h2></div>", unsafe_allow_html=True)
    with col2:
        st.markdown(f"<div class='metric-card'><h4>Total Features</h4><h2>{len(df.columns) - 5}</h2></div>", unsafe_allow_html=True)
    with col3:
        st.markdown(f"<div class='metric-card'><h4>K-Means Clusters</h4><h2>{df['Cluster_Int'].nunique()}</h2></div>", unsafe_allow_html=True)
    with col4:
        st.markdown(f"<div class='metric-card'><h4>SOM Grid Size</h4><h2>{int(df['SOM_X'].max()) + 1} x {int(df['SOM_Y'].max()) + 1}</h2></div>", unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    st.dataframe(df.head(10), use_container_width=True)

# ----------------- DATASET EXPLORER PAGE -----------------
elif selection == "Dataset Explorer":
    st.title("🔍 Dataset Explorer")
    st.markdown("Search for specific foods and visualize their nutritional profile.")
    
    search_term = st.text_input("Search for a food item:", "")
    
    if search_term:
        filtered_df = df[df['food'].str.contains(search_term, case=False, na=False)]
    else:
        filtered_df = df.head(50)
        
    st.write(f"Showing {len(filtered_df)} results.")
    st.dataframe(filtered_df[['food', 'Caloric Value', 'Fat', 'Protein', 'Carbohydrates', 'Cluster', 'Nutrition Density']], use_container_width=True)
    
    if len(filtered_df) > 0 and search_term:
        st.markdown("### Nutritional Profile Comparison")
        selected_food = st.selectbox("Select a food to visualize:", filtered_df['food'].tolist())
        food_data = df[df['food'] == selected_food].iloc[0]
        
        macros = ['Fat', 'Protein', 'Carbohydrates']
        macro_values = [food_data['Fat'], food_data['Protein'], food_data['Carbohydrates']]
        
        fig = px.pie(names=macros, values=macro_values, title=f"Macronutrient Distribution: {selected_food}", hole=0.4, color_discrete_sequence=color_discrete_sequence)
        fig.update_layout(margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig, use_container_width=True)

# ----------------- K-MEANS CLUSTERS PAGE -----------------
elif selection == "K-Means Clusters":
    st.title("🧩 K-Means Clustering Results")
    st.markdown("We segmented the dataset into optimal clusters to identify distinct dietary archetypes.")
    
    st.markdown("### Cluster Meanings")
    for c_id, c_name in cluster_names.items():
        st.markdown(f"**{c_name}** <span style='font-size:0.8em;color:gray;'>(ID: {c_id})</span>: {cluster_descriptions[c_id]}", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        cluster_counts = df['Cluster'].value_counts().reset_index()
        cluster_counts.columns = ['Cluster', 'Count']
        fig_pie = px.pie(cluster_counts, names='Cluster', values='Count', title="Cluster Distribution", color_discrete_sequence=px.colors.qualitative.Set3)
        st.plotly_chart(fig_pie, use_container_width=True)
        
    with col2:
        feature_to_plot = st.selectbox("Compare Feature across Clusters:", ['Caloric Value', 'Fat', 'Protein', 'Carbohydrates', 'Sugars', 'Sodium', 'Nutrition Density'])
        fig_box = px.box(df, x='Cluster', y=feature_to_plot, color='Cluster', title=f"Distribution of {feature_to_plot} by Cluster", color_discrete_sequence=px.colors.qualitative.Set3)
        st.plotly_chart(fig_box, use_container_width=True)
        
    st.markdown("### Cluster Profiles")
    cluster_means = df.groupby('Cluster')[['Caloric Value', 'Fat', 'Protein', 'Carbohydrates', 'Nutrition Density']].mean().reset_index()
    
    fig_bar = px.bar(cluster_means, x='Cluster', y=['Caloric Value', 'Fat', 'Protein', 'Carbohydrates'], barmode='group', title="Average Macronutrients per Cluster")
    st.plotly_chart(fig_bar, use_container_width=True)

# ----------------- PCA VISUALIZATION PAGE -----------------
elif selection == "PCA Visualization":
    st.title("📉 Principal Component Analysis (PCA)")
    st.markdown("PCA reduces our 30+ nutritional features into two main axes (Principal Components), helping us visualize the dataset's variance in 2D.")
    
    color_by = st.selectbox("Color points by:", ["Cluster", "Nutrition Density", "Caloric Value", "Protein", "Fat"])
    
    if color_by == "Cluster":
        fig_pca = px.scatter(df, x="PC1", y="PC2", color="Cluster", hover_data=["food", "Caloric Value", "Protein"], 
                             title="PCA 2D Projection (Colored by Cluster)", opacity=0.7, color_discrete_sequence=px.colors.qualitative.Set3)
    else:
        fig_pca = px.scatter(df, x="PC1", y="PC2", color=color_by, hover_data=["food", "Cluster"], 
                             title=f"PCA 2D Projection (Colored by {color_by})", opacity=0.7, color_continuous_scale="Viridis")
                             
    fig_pca.update_traces(marker=dict(size=8, line=dict(width=1, color='DarkSlateGrey')))
    fig_pca.update_layout(height=600)
    st.plotly_chart(fig_pca, use_container_width=True)
    
    st.info("💡 **Interpretation:** Points closer together in this 2D space have similar overall nutritional profiles. The clusters found by K-Means generally form distinct groups here, confirming our findings.")

# ----------------- SOM VISUALIZATION PAGE -----------------
elif selection == "SOM Visualization":
    st.title("🗺️ Self-Organizing Map (SOM)")
    st.markdown("SOM translates complex data into a 2D grid. Foods mapped to the same or neighboring grid cells share similar nutritional characteristics.")
    
    # Generate 2D Heatmap of SOM
    som_grid = pd.crosstab(df['SOM_Y'], df['SOM_X'])
    
    fig_som = px.imshow(som_grid, text_auto=True, color_continuous_scale='Blues', title="SOM Density Map (Count of foods per cell)")
    fig_som.update_layout(height=600)
    st.plotly_chart(fig_som, use_container_width=True)
    
    st.markdown("### Explore a specific SOM Cell")
    col1, col2 = st.columns(2)
    with col1:
        x_coord = st.number_input("SOM X Coordinate", min_value=int(df['SOM_X'].min()), max_value=int(df['SOM_X'].max()), value=0)
    with col2:
        y_coord = st.number_input("SOM Y Coordinate", min_value=int(df['SOM_Y'].min()), max_value=int(df['SOM_Y'].max()), value=0)
        
    cell_data = df[(df['SOM_X'] == x_coord) & (df['SOM_Y'] == y_coord)]
    
    if len(cell_data) > 0:
        st.success(f"Found {len(cell_data)} foods in this cell.")
        st.dataframe(cell_data[['food', 'Cluster', 'Caloric Value', 'Fat', 'Protein', 'Carbohydrates']])
    else:
        st.warning("No foods mapped to this specific cell.")

# ----------------- INSIGHTS PAGE -----------------
elif selection == "Insights":
    st.title("💡 Key Insights & Presentation Takeaways")
    
    st.markdown("""
    ### For the Live Class Presentation:
    
    1. **Clear Segregation:** K-Means successfully identified contrasting nutritional profiles. High-fat/High-calorie items are distinctly separated from low-calorie/high-nutrient-density items.
    2. **Dimensionality Reduction Works:** Our PCA projection preserves enough variance to visually segregate the K-Means clusters, meaning the major differences between foods can indeed be summarized by just two main components.
    3. **Topological Relationships:** The SOM effectively maps the continuous nature of nutrition. Moving across the SOM grid transitions smoothly from one food type to another (e.g., from dense meats to dairy, and to plant-based items).
    """)
    
    st.info("This application is designed to make complex unsupervised machine learning outputs easily interpretable for non-technical audiences. Use the interactive plots during the presentation to drill down into specific examples!")
