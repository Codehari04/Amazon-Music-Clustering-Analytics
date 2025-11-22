import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist, squareform
import warnings
import io
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Amazon Music Clustering Analytics",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .stMetric {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        background-color: BDF6FF;
        border-radius: 10px;
        padding: 10px 20px;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        
    }
    h1, h2, h3 {
        color:CCF8FC;
    }
    .highlight-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        margin: 10px 0;
    }
    .upload-section {
        background: rgba(255, 255, 255, 0.9);
        padding: 20px;
        border-radius: 15px;
        margin: 10px 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
</style>
""", unsafe_allow_html=True)

# Generate synthetic music data
@st.cache_data
def generate_music_data(n_samples=1000):
    """Generate synthetic music dataset"""
    np.random.seed(42)
    
    # Define 6 distinct music genres with characteristic features
    genres = {
        'High Energy Dance': {
            'danceability': (0.7, 0.95), 'energy': (0.75, 0.98), 'valence': (0.6, 0.9),
            'tempo': (120, 140), 'loudness': (-5, -2), 'acousticness': (0.0, 0.2),
            'instrumentalness': (0.0, 0.3), 'speechiness': (0.03, 0.15), 'liveness': (0.1, 0.3)
        },
        'Chill Acoustic': {
            'danceability': (0.3, 0.6), 'energy': (0.2, 0.5), 'valence': (0.3, 0.7),
            'tempo': (80, 110), 'loudness': (-12, -6), 'acousticness': (0.6, 0.95),
            'instrumentalness': (0.0, 0.3), 'speechiness': (0.03, 0.1), 'liveness': (0.1, 0.25)
        },
        'Rock Anthems': {
            'danceability': (0.4, 0.7), 'energy': (0.7, 0.95), 'valence': (0.4, 0.8),
            'tempo': (110, 140), 'loudness': (-6, -3), 'acousticness': (0.0, 0.3),
            'instrumentalness': (0.0, 0.5), 'speechiness': (0.03, 0.1), 'liveness': (0.15, 0.4)
        },
        'Ambient Instrumental': {
            'danceability': (0.2, 0.5), 'energy': (0.2, 0.5), 'valence': (0.3, 0.6),
            'tempo': (70, 100), 'loudness': (-15, -8), 'acousticness': (0.3, 0.7),
            'instrumentalness': (0.6, 0.95), 'speechiness': (0.0, 0.05), 'liveness': (0.05, 0.2)
        },
        'Hip Hop/Rap': {
            'danceability': (0.6, 0.9), 'energy': (0.5, 0.8), 'valence': (0.4, 0.8),
            'tempo': (85, 115), 'loudness': (-7, -3), 'acousticness': (0.0, 0.3),
            'instrumentalness': (0.0, 0.1), 'speechiness': (0.2, 0.5), 'liveness': (0.1, 0.3)
        },
        'Melancholic Ballads': {
            'danceability': (0.3, 0.6), 'energy': (0.3, 0.6), 'valence': (0.1, 0.4),
            'tempo': (70, 100), 'loudness': (-10, -5), 'acousticness': (0.3, 0.7),
            'instrumentalness': (0.0, 0.2), 'speechiness': (0.03, 0.1), 'liveness': (0.1, 0.25)
        }
    }
    
    data = []
    samples_per_genre = n_samples // len(genres)
    
    for genre_name, features in genres.items():
        for _ in range(samples_per_genre):
            sample = {
                'track_id': f"track_{len(data):04d}",
                'track_name': f"{genre_name} Song {len(data)}",
                'artist_name': f"Artist {np.random.randint(1, 50)}",
                'danceability': np.random.uniform(*features['danceability']),
                'energy': np.random.uniform(*features['energy']),
                'loudness': np.random.uniform(*features['loudness']),
                'speechiness': np.random.uniform(*features['speechiness']),
                'acousticness': np.random.uniform(*features['acousticness']),
                'instrumentalness': np.random.uniform(*features['instrumentalness']),
                'liveness': np.random.uniform(*features['liveness']),
                'valence': np.random.uniform(*features['valence']),
                'tempo': np.random.uniform(*features['tempo']),
                'duration_ms': np.random.randint(150000, 300000),
                'true_genre': genre_name
            }
            data.append(sample)
    
    return pd.DataFrame(data)

# Load uploaded file
@st.cache_data
def load_data(uploaded_file):
    """Load data from uploaded file"""
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(uploaded_file)
        else:
            st.error("Unsupported file format. Please upload CSV or Excel file.")
            return None
        return df
    except Exception as e:
        st.error(f"Error loading file: {str(e)}")
        return None

# Validate and clean data
def validate_data(df, required_features):
    """Validate that the dataframe has required features"""
    missing_features = [f for f in required_features if f not in df.columns]
    
    if missing_features:
        st.warning(f"⚠️ Missing features: {', '.join(missing_features)}")
        st.info("Available columns: " + ", ".join(df.columns.tolist()))
        return False
    
    # Check for numeric data
    for feature in required_features:
        if not pd.api.types.is_numeric_dtype(df[feature]):
            st.warning(f"⚠️ Feature '{feature}' is not numeric. Attempting conversion...")
            try:
                df[feature] = pd.to_numeric(df[feature], errors='coerce')
            except:
                st.error(f"❌ Could not convert '{feature}' to numeric type")
                return False
    
    # Handle missing values
    missing_count = df[required_features].isnull().sum().sum()
    if missing_count > 0:
        st.warning(f"⚠️ Found {missing_count} missing values. Filling with median values...")
        for feature in required_features:
            df[feature].fillna(df[feature].median(), inplace=True)
    
    return True

# Clustering function
@st.cache_data
def perform_clustering(df, algorithm, n_clusters, features, eps=0.5, min_samples=5):
    """Perform clustering on the dataset"""
    # Limit dataset size if too large
    max_samples = 50000
    if len(df) > max_samples:
        st.warning(f"⚠️ Dataset has {len(df)} samples. Sampling {max_samples} for performance...")
        df = df.sample(n=max_samples, random_state=42)
    
    X = df[features].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    if algorithm == 'K-Means':
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    elif algorithm == 'DBSCAN':
        model = DBSCAN(eps=eps, min_samples=min_samples)
    else:  # Hierarchical
        # For large datasets, use more memory-efficient linkage
        if len(X_scaled) > 10000:
            st.warning("⚠️ Large dataset detected. Using memory-efficient hierarchical clustering...")
            # Limit to 10000 samples for hierarchical clustering
            sample_indices = np.random.choice(len(X_scaled), min(10000, len(X_scaled)), replace=False)
            X_scaled_sample = X_scaled[sample_indices]
            model = AgglomerativeClustering(n_clusters=n_clusters)
            clusters_sample = model.fit_predict(X_scaled_sample)
            # Assign remaining points to nearest cluster
            from sklearn.neighbors import KNeighborsClassifier
            knn = KNeighborsClassifier(n_neighbors=1)
            knn.fit(X_scaled_sample, clusters_sample)
            clusters = knn.predict(X_scaled)
        else:
            model = AgglomerativeClustering(n_clusters=n_clusters)
            clusters = model.fit_predict(X_scaled)
    
    if algorithm != 'Hierarchical' or len(X_scaled) <= 10000:
        clusters = model.fit_predict(X_scaled)
    
    # Calculate metrics (use sampling for very large datasets)
    if len(np.unique(clusters)) > 1:
        if len(X_scaled) > 10000:
            # Sample for metrics calculation
            sample_size = min(10000, len(X_scaled))
            sample_idx = np.random.choice(len(X_scaled), sample_size, replace=False)
            silhouette = silhouette_score(X_scaled[sample_idx], clusters[sample_idx])
            davies_bouldin = davies_bouldin_score(X_scaled[sample_idx], clusters[sample_idx])
            calinski = calinski_harabasz_score(X_scaled[sample_idx], clusters[sample_idx])
        else:
            silhouette = silhouette_score(X_scaled, clusters)
            davies_bouldin = davies_bouldin_score(X_scaled, clusters)
            calinski = calinski_harabasz_score(X_scaled, clusters)
    else:
        silhouette = davies_bouldin = calinski = 0.0
    
    # PCA for visualization (use sampling for large datasets)
    pca = PCA(n_components=2, random_state=42)
    if len(X_scaled) > 10000:
        sample_idx = np.random.choice(len(X_scaled), 10000, replace=False)
        X_pca_sample = pca.fit_transform(X_scaled[sample_idx])
        # Transform all data
        X_pca = pca.transform(X_scaled)
    else:
        X_pca = pca.fit_transform(X_scaled)
    
    # t-SNE for visualization (always use sampling due to computational cost)
    tsne_sample_size = min(5000, len(X_scaled))
    sample_idx = np.random.choice(len(X_scaled), tsne_sample_size, replace=False)
    
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, tsne_sample_size-1))
    X_tsne_sample = tsne.fit_transform(X_scaled[sample_idx])
    
    # Create full t-SNE array with NaN for non-sampled points
    X_tsne = np.full((len(X_scaled), 2), np.nan)
    X_tsne[sample_idx] = X_tsne_sample
    
    return clusters, X_scaled, X_pca, X_tsne, silhouette, davies_bouldin, calinski, scaler

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/music.png", width=100)
    st.title("🎵 Control Panel")
    
    st.markdown("---")
    st.subheader("📁 Data Source")
    
    data_source = st.radio(
        "Choose Data Source",
        ["Upload File", "Generate Sample Data"],
        help="Upload your own CSV/Excel file or use generated sample data"
    )
    
    if data_source == "Upload File":
        st.markdown('<div class="upload-section">', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Upload Music Dataset",
            type=['csv', 'xlsx', 'xls'],
            help="Upload a CSV or Excel file with music features"
        )
        st.markdown('</div>', unsafe_allow_html=True)
        
        if uploaded_file is not None:
            with st.spinner("Loading file..."):
                df = load_data(uploaded_file)
                if df is not None:
                    st.session_state.data = df
                    st.session_state.data_loaded = True
                    st.success(f"✅ Loaded {len(df)} songs!")
                    
                    # Display file info
                    st.info(f"📊 Shape: {df.shape[0]} rows × {df.shape[1]} columns")
                    with st.expander("View Columns"):
                        st.write(df.columns.tolist())
        else:
            if not st.session_state.data_loaded:
                st.info("👆 Please upload a file to begin")
    
    else:  # Generate Sample Data
        st.subheader("📊 Data Configuration")
        n_samples = st.slider("Number of Songs", 500, 2000, 1000, 100)
        if st.button("🔄 Generate Dataset"):
            st.session_state.data = generate_music_data(n_samples)
            st.session_state.data_loaded = True
            st.success(f"✅ Generated {n_samples} songs!")
    
    # Only show clustering options if data is loaded
    if st.session_state.data_loaded and st.session_state.data is not None:
        st.markdown("---")
        st.subheader("🎯 Clustering Settings")
        
        algorithm = st.selectbox(
            "Clustering Algorithm",
            ["K-Means", "DBSCAN", "Hierarchical"]
        )
        
        if algorithm != "DBSCAN":
            n_clusters = st.slider("Number of Clusters", 2, 10, 6)
        else:
            n_clusters = None
            eps = st.slider("DBSCAN eps", 0.1, 2.0, 0.5, 0.1)
            min_samples = st.slider("DBSCAN min_samples", 2, 20, 5)
        
        st.markdown("---")
        st.subheader("🎼 Feature Selection")
        
        # Get all numeric columns from the dataset
        numeric_cols = st.session_state.data.select_dtypes(include=[np.number]).columns.tolist()
        
        # Recommended features
        recommended_features = ['danceability', 'energy', 'loudness', 'speechiness',
                              'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']
        
        # Find available recommended features in the dataset
        available_features = [f for f in recommended_features if f in numeric_cols]
        
        # If no recommended features, use all numeric columns
        if not available_features:
            available_features = numeric_cols
        
        selected_features = st.multiselect(
            "Select Features for Clustering",
            numeric_cols,
            default=available_features[:9] if len(available_features) > 0 else numeric_cols[:5],
            help="Select numeric features to use for clustering"
        )
        
        if st.button("🚀 Run Clustering", type="primary"):
            if len(selected_features) < 2:
                st.error("Please select at least 2 features")
            else:
                # Validate data
                if validate_data(st.session_state.data, selected_features):
                    with st.spinner("Performing clustering..."):
                        try:
                            clusters, X_scaled, X_pca, X_tsne, sil, db, ch, scaler = perform_clustering(
                                st.session_state.data, algorithm, n_clusters, selected_features
                            )
                            st.session_state.clusters = clusters
                            st.session_state.X_pca = X_pca
                            st.session_state.X_tsne = X_tsne
                            st.session_state.metrics = {'silhouette': sil, 'davies_bouldin': db, 'calinski': ch}
                            st.session_state.selected_features = selected_features
                            st.session_state.algorithm = algorithm
                            st.success("✅ Clustering completed!")
                        except Exception as e:
                            st.error(f"❌ Clustering failed: {str(e)}")
                else:
                    st.error("❌ Data validation failed. Please check your dataset.")

# Main content
st.title("🎵 Amazon Music Clustering Analytics Dashboard")
st.markdown("### Advanced Unsupervised Learning for Music Genre Discovery")

# Check if data is loaded
if not st.session_state.data_loaded or st.session_state.data is None:
    st.info("👈 Please load data from the sidebar to begin!")
    
    # Show sample data format
    with st.expander("📋 Expected Data Format"):
        st.markdown("""
        Your CSV/Excel file should contain the following columns:
        
        **Required Features (at least some of these):**
        - `danceability` - How suitable a track is for dancing (0.0 to 1.0)
        - `energy` - Perceptual measure of intensity (0.0 to 1.0)
        - `loudness` - Overall loudness in decibels (-60 to 0)
        - `speechiness` - Presence of spoken words (0.0 to 1.0)
        - `acousticness` - Confidence of acoustic nature (0.0 to 1.0)
        - `instrumentalness` - Predicts instrumental content (0.0 to 1.0)
        - `liveness` - Presence of audience (0.0 to 1.0)
        - `valence` - Musical positiveness (0.0 to 1.0)
        - `tempo` - Estimated tempo in BPM
        
        **Optional Columns:**
        - `track_id` - Unique identifier
        - `track_name` - Song name
        - `artist_name` - Artist name
        - `duration_ms` - Track length in milliseconds
        """)
        
        # Show sample data
        st.markdown("**Sample Data:**")
        sample_data = {
            'track_id': ['track_001', 'track_002', 'track_003'],
            'track_name': ['Song A', 'Song B', 'Song C'],
            'artist_name': ['Artist 1', 'Artist 2', 'Artist 3'],
            'danceability': [0.735, 0.512, 0.889],
            'energy': [0.821, 0.423, 0.756],
            'loudness': [-4.5, -8.2, -5.1],
            'tempo': [125.3, 98.5, 132.0],
            'valence': [0.678, 0.345, 0.812]
        }
        st.dataframe(pd.DataFrame(sample_data))
    
    st.stop()

# Get all numeric columns for features
all_features = st.session_state.data.select_dtypes(include=[np.number]).columns.tolist()

# Create tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Overview", "🎯 Cluster Analysis", "📈 Visualizations", 
    "🔬 Feature Analysis", "🎼 Song Explorer", "📉 Model Evaluation"
])

# Tab 1: Overview
with tab1:
    st.header("📊 Dataset Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Songs", len(st.session_state.data), delta="Active")
    with col2:
        if 'clusters' in st.session_state:
            st.metric("Clusters Found", len(np.unique(st.session_state.clusters)))
        else:
            st.metric("Clusters Found", "N/A")
    with col3:
        if 'metrics' in st.session_state:
            st.metric("Silhouette Score", f"{st.session_state.metrics['silhouette']:.3f}")
        else:
            st.metric("Silhouette Score", "N/A")
    with col4:
        st.metric("Features Available", len(all_features))
    
    st.markdown("---")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📊 Dataset Preview")
        st.dataframe(
            st.session_state.data.head(20),
            use_container_width=True,
            height=400
        )
    
    with col2:
        st.subheader("📈 Basic Statistics")
        if len(all_features) > 0:
            st.write(st.session_state.data[all_features].describe())
        else:
            st.info("No numeric features found")
    
    st.markdown("---")
    
    # Data quality check
    st.subheader("🔍 Data Quality Report")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        missing_values = st.session_state.data.isnull().sum().sum()
        st.metric("Missing Values", missing_values)
    
    with col2:
        duplicate_rows = st.session_state.data.duplicated().sum()
        st.metric("Duplicate Rows", duplicate_rows)
    
    with col3:
        numeric_features = len(all_features)
        st.metric("Numeric Features", numeric_features)
    
    if len(all_features) > 0:
        st.markdown("---")
        # Feature distributions
        st.subheader("🎼 Feature Distribution Analysis")
        
        selected_feature_dist = st.selectbox(
            "Select Feature to Visualize",
            all_features
        )
        
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=st.session_state.data[selected_feature_dist],
            nbinsx=50,
            name=selected_feature_dist,
            marker_color='rgb(102, 126, 234)'
        ))
        
        fig.update_layout(
            title=f"Distribution of {selected_feature_dist.capitalize()}",
            xaxis_title=selected_feature_dist.capitalize(),
            yaxis_title="Count",
            height=400,
            template="plotly_white"
        )
        
        st.plotly_chart(fig, use_container_width=True)

# Tab 2: Cluster Analysis
with tab2:
    st.header("🎯 Cluster Analysis")
    
    if 'clusters' not in st.session_state:
        st.info("👈 Please run clustering from the sidebar first!")
    else:
        df_clustered = st.session_state.data.copy()
        df_clustered['Cluster'] = st.session_state.clusters
        
        # Cluster statistics
        st.subheader("📊 Cluster Statistics")
        
        # Use available features for aggregation
        agg_dict = {'Cluster': 'count'}
        for feat in st.session_state.selected_features[:6]:
            if feat in df_clustered.columns:
                agg_dict[feat] = 'mean'
        
        cluster_stats = df_clustered.groupby('Cluster').agg(agg_dict).round(3)
        cluster_stats.columns = ['Song Count'] + [f'Avg {feat.capitalize()}' for feat in list(agg_dict.keys())[1:]]
        
        st.dataframe(cluster_stats, use_container_width=True)
        
        st.markdown("---")
        
        # Cluster characteristics
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🎵 Cluster Size Distribution")
            cluster_counts = df_clustered['Cluster'].value_counts().sort_index()
            
            fig = go.Figure(data=[
                go.Bar(
                    x=cluster_counts.index,
                    y=cluster_counts.values,
                    marker_color=px.colors.qualitative.Set3[:len(cluster_counts)],
                    text=cluster_counts.values,
                    textposition='auto'
                )
            ])
            
            fig.update_layout(
                xaxis_title="Cluster",
                yaxis_title="Number of Songs",
                height=400,
                template="plotly_white"
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("🎯 Cluster Distribution (Pie)")
            
            fig = go.Figure(data=[
                go.Pie(
                    labels=[f"Cluster {i}" for i in cluster_counts.index],
                    values=cluster_counts.values,
                    hole=0.4,
                    marker_colors=px.colors.qualitative.Set3[:len(cluster_counts)]
                )
            ])
            
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        
        # Radar chart for cluster comparison
        st.subheader("🕸️ Cluster Audio Profile Comparison")
        
        selected_clusters = st.multiselect(
            "Select Clusters to Compare",
            sorted(df_clustered['Cluster'].unique()),
            default=sorted(df_clustered['Cluster'].unique())[:min(3, len(df_clustered['Cluster'].unique()))]
        )
        
        if selected_clusters:
            # Use available features for radar chart
            radar_features = [f for f in st.session_state.selected_features[:6] if f in df_clustered.columns]
            
            if len(radar_features) >= 3:
                fig = go.Figure()
                
                for cluster in selected_clusters:
                    cluster_data = df_clustered[df_clustered['Cluster'] == cluster][radar_features].mean()
                    
                    fig.add_trace(go.Scatterpolar(
                        r=cluster_data.values,
                        theta=[f.capitalize() for f in radar_features],
                        fill='toself',
                        name=f'Cluster {cluster}'
                    ))
                
                fig.update_layout(
                    polar=dict(radialaxis=dict(visible=True)),
                    showlegend=True,
                    height=500
                )
                
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("Need at least 3 features for radar chart")

# Tab 3: Visualizations
with tab3:
    st.header("📈 Advanced Visualizations")
    
    if 'clusters' not in st.session_state:
        st.info("👈 Please run clustering from the sidebar first!")
    else:
        df_clustered = st.session_state.data.copy()
        df_clustered['Cluster'] = st.session_state.clusters
        df_clustered['PCA1'] = st.session_state.X_pca[:, 0]
        df_clustered['PCA2'] = st.session_state.X_pca[:, 1]
        df_clustered['TSNE1'] = st.session_state.X_tsne[:, 0]
        df_clustered['TSNE2'] = st.session_state.X_tsne[:, 1]
        
        viz_type = st.radio(
            "Select Visualization Type",
            ["PCA 2D", "t-SNE 2D", "3D Scatter", "Feature Scatter Matrix"],
            horizontal=True
        )
        
        # Get display columns for hover data
        display_cols = []
        for col in ['track_name', 'artist_name']:
            if col in df_clustered.columns:
                display_cols.append(col)
        
        if viz_type == "PCA 2D":
            st.subheader("🎨 PCA 2D Projection")
            
            hover_data = display_cols + st.session_state.selected_features[:2]
            
            fig = px.scatter(
                df_clustered,
                x='PCA1',
                y='PCA2',
                color='Cluster',
                hover_data=hover_data,
                title="PCA 2D Visualization of Clusters",
                color_continuous_scale=px.colors.qualitative.Set3,
                height=600
            )
            
            fig.update_traces(marker=dict(size=8, opacity=0.7))
            st.plotly_chart(fig, use_container_width=True)
            
        elif viz_type == "t-SNE 2D":
            st.subheader("🎨 t-SNE 2D Projection")
            
            # Filter out NaN values for t-SNE visualization
            valid_mask = ~np.isnan(df_clustered['TSNE1'])
            df_tsne_valid = df_clustered[valid_mask].copy()
            
            if len(df_tsne_valid) > 0:
                hover_data = display_cols + st.session_state.selected_features[:2]
                
                fig = px.scatter(
                    df_tsne_valid,
                    x='TSNE1',
                    y='TSNE2',
                    color='Cluster',
                    hover_data=hover_data,
                    title=f"t-SNE 2D Visualization of Clusters (showing {len(df_tsne_valid)} sampled points)",
                    color_continuous_scale=px.colors.qualitative.Set3,
                    height=600
                )
                
                fig.update_traces(marker=dict(size=8, opacity=0.7))
                st.plotly_chart(fig, use_container_width=True)
                
                if len(df_tsne_valid) < len(df_clustered):
                    st.info(f"ℹ️ Due to computational constraints, t-SNE visualization shows {len(df_tsne_valid)} sampled points out of {len(df_clustered)} total points.")
            else:
                st.warning("t-SNE data not available. Please re-run clustering.")
            
        elif viz_type == "3D Scatter":
            st.subheader("🎨 3D Feature Space")
            
            if len(st.session_state.selected_features) >= 3:
                feature_x = st.selectbox("X-axis", st.session_state.selected_features, index=0)
                feature_y = st.selectbox("Y-axis", st.session_state.selected_features, index=min(1, len(st.session_state.selected_features)-1))
                feature_z = st.selectbox("Z-axis", st.session_state.selected_features, index=min(2, len(st.session_state.selected_features)-1))
                
                fig = px.scatter_3d(
                    df_clustered,
                    x=feature_x,
                    y=feature_y,
                    z=feature_z,
                    color='Cluster',
                    hover_data=display_cols,
                    title=f"3D Scatter: {feature_x} vs {feature_y} vs {feature_z}",
                    height=700
                )
                
                fig.update_traces(marker=dict(size=5, opacity=0.7))
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("Need at least 3 features for 3D visualization")
            
        else:  # Feature Scatter Matrix
            st.subheader("📊 Feature Scatter Matrix")
            
            max_features = min(4, len(st.session_state.selected_features))
            selected_matrix_features = st.multiselect(
                "Select Features for Matrix (max 4)",
                st.session_state.selected_features,
                default=st.session_state.selected_features[:max_features]
            )[:4]
            
            if len(selected_matrix_features) >= 2:
                fig = px.scatter_matrix(
                    df_clustered,
                    dimensions=selected_matrix_features,
                    color='Cluster',
                    height=800,
                    title="Feature Scatter Matrix"
                )
                
                fig.update_traces(diagonal_visible=False, marker=dict(size=3, opacity=0.5))
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("Please select at least 2 features for scatter matrix")

# Tab 4: Feature Analysis
with tab4:
    st.header("🔬 Feature Analysis")
    
    if 'clusters' not in st.session_state:
        st.info("👈 Please run clustering from the sidebar first!")
    else:
        df_clustered = st.session_state.data.copy()
        df_clustered['Cluster'] = st.session_state.clusters
        
        analysis_type = st.selectbox(
            "Select Analysis Type",
            ["Feature Correlation", "Cluster Heatmap", "Feature Importance", "Box Plots", "Violin Plots"]
        )
        
        if analysis_type == "Feature Correlation":
            st.subheader("🔗 Feature Correlation Matrix")
            
            corr_matrix = df_clustered[st.session_state.selected_features].corr()
            
            fig = go.Figure(data=go.Heatmap(
                z=corr_matrix.values,
                x=corr_matrix.columns,
                y=corr_matrix.columns,
                colorscale='RdBu',
                zmid=0,
                text=corr_matrix.values.round(2),
                texttemplate='%{text}',
                textfont={"size": 10}
            ))
            
            fig.update_layout(
                title="Feature Correlation Heatmap",
                height=600,
                xaxis_title="Features",
                yaxis_title="Features"
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Show highly correlated features
            st.subheader("🔍 Highly Correlated Features (|r| > 0.7)")
            high_corr = []
            for i in range(len(corr_matrix.columns)):
                for j in range(i+1, len(corr_matrix.columns)):
                    if abs(corr_matrix.iloc[i, j]) > 0.7:
                        high_corr.append({
                            'Feature 1': corr_matrix.columns[i],
                            'Feature 2': corr_matrix.columns[j],
                            'Correlation': round(corr_matrix.iloc[i, j], 3)
                        })
            
            if high_corr:
                st.dataframe(pd.DataFrame(high_corr), use_container_width=True)
            else:
                st.info("No highly correlated features found (|r| > 0.7)")
            
        elif analysis_type == "Cluster Heatmap":
            st.subheader("🌡️ Cluster Feature Heatmap")
            
            cluster_means = df_clustered.groupby('Cluster')[st.session_state.selected_features].mean()
            
            fig = go.Figure(data=go.Heatmap(
                z=cluster_means.values,
                x=cluster_means.columns,
                y=[f"Cluster {i}" for i in cluster_means.index],
                colorscale='Viridis',
                text=cluster_means.values.round(3),
                texttemplate='%{text}',
                textfont={"size": 9}
            ))
            
            fig.update_layout(
                title="Average Feature Values per Cluster",
                height=500,
                xaxis_title="Features",
                yaxis_title="Clusters"
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Show cluster profiles
            st.subheader("📋 Cluster Profiles")
            st.dataframe(cluster_means.T, use_container_width=True)
            
        elif analysis_type == "Feature Importance":
            st.subheader("📊 Feature Variance by Cluster")
            
            feature_variance = df_clustered.groupby('Cluster')[st.session_state.selected_features].var().mean()
            feature_variance = feature_variance.sort_values(ascending=False)
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                fig = go.Figure(data=[
                    go.Bar(
                        x=feature_variance.values,
                        y=feature_variance.index,
                        orientation='h',
                        marker_color='rgb(102, 126, 234)'
                    )
                ])
                
                fig.update_layout(
                    title="Feature Variance Across Clusters",
                    xaxis_title="Average Variance",
                    yaxis_title="Features",
                    height=500
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("**Variance Rankings:**")
                for i, (feat, var) in enumerate(feature_variance.items(), 1):
                    st.write(f"{i}. **{feat}**: {var:.4f}")
            
        elif analysis_type == "Box Plots":
            st.subheader("📦 Feature Distribution by Cluster")
            
            selected_feature_box = st.selectbox(
                "Select Feature",
                st.session_state.selected_features
            )
            
            fig = go.Figure()
            
            for cluster in sorted(df_clustered['Cluster'].unique()):
                cluster_data = df_clustered[df_clustered['Cluster'] == cluster][selected_feature_box]
                fig.add_trace(go.Box(
                    y=cluster_data,
                    name=f'Cluster {cluster}',
                    boxmean='sd'
                ))
            
            fig.update_layout(
                title=f"{selected_feature_box.capitalize()} Distribution by Cluster",
                yaxis_title=selected_feature_box.capitalize(),
                height=500,
                showlegend=True
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Statistical summary
            st.subheader("📊 Statistical Summary")
            summary_stats = df_clustered.groupby('Cluster')[selected_feature_box].describe()
            st.dataframe(summary_stats, use_container_width=True)
        
        else:  # Violin Plots
            st.subheader("🎻 Violin Plots - Feature Distribution by Cluster")
            
            selected_feature_violin = st.selectbox(
                "Select Feature",
                st.session_state.selected_features,
                key="violin_feature"
            )
            
            fig = go.Figure()
            
            for cluster in sorted(df_clustered['Cluster'].unique()):
                cluster_data = df_clustered[df_clustered['Cluster'] == cluster][selected_feature_violin]
                fig.add_trace(go.Violin(
                    y=cluster_data,
                    name=f'Cluster {cluster}',
                    box_visible=True,
                    meanline_visible=True
                ))
            
            fig.update_layout(
                title=f"{selected_feature_violin.capitalize()} Distribution by Cluster (Violin Plot)",
                yaxis_title=selected_feature_violin.capitalize(),
                height=500,
                showlegend=True
            )
            
            st.plotly_chart(fig, use_container_width=True)

# Tab 5: Song Explorer
with tab5:
    st.header("🎼 Song Explorer")
    
    if 'clusters' not in st.session_state:
        st.info("👈 Please run clustering from the sidebar first!")
    else:
        df_clustered = st.session_state.data.copy()
        df_clustered['Cluster'] = st.session_state.clusters
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("🔍 Filter Options")
            
            selected_cluster_filter = st.multiselect(
                "Select Clusters",
                sorted(df_clustered['Cluster'].unique()),
                default=sorted(df_clustered['Cluster'].unique())
            )
            
            # Dynamic filter creation based on available features
            filter_features = {}
            
            for feature in st.session_state.selected_features[:5]:  # Limit to 5 filters
                if feature in df_clustered.columns:
                    min_val = float(df_clustered[feature].min())
                    max_val = float(df_clustered[feature].max())
                    
                    filter_features[feature] = st.slider(
                        f"{feature.capitalize()} Range",
                        min_val, max_val, (min_val, max_val),
                        key=f"filter_{feature}"
                    )
            
            # Search box
            search_term = st.text_input("🔎 Search Songs/Artists", "")
        
        with col2:
            st.subheader("🎵 Filtered Songs")
            
            # Apply filters
            filtered_df = df_clustered[df_clustered['Cluster'].isin(selected_cluster_filter)]
            
            for feature, (min_val, max_val) in filter_features.items():
                filtered_df = filtered_df[filtered_df[feature].between(min_val, max_val)]
            
            # Apply search filter
            if search_term:
                search_cols = [col for col in ['track_name', 'artist_name'] if col in filtered_df.columns]
                if search_cols:
                    mask = filtered_df[search_cols].apply(
                        lambda x: x.str.contains(search_term, case=False, na=False)
                    ).any(axis=1)
                    filtered_df = filtered_df[mask]
            
            st.write(f"Found **{len(filtered_df)}** songs matching criteria")
            
            # Display columns
            display_columns = ['Cluster'] + st.session_state.selected_features[:5]
            for col in ['track_name', 'artist_name', 'track_id']:
                if col in filtered_df.columns and col not in display_columns:
                    display_columns.insert(0, col)
            
            st.dataframe(
                filtered_df[display_columns].head(50),
                use_container_width=True,
                height=400
            )
            
            # Download button
            csv = filtered_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Filtered Songs (CSV)",
                data=csv,
                file_name="filtered_music_clusters.csv",
                mime="text/csv"
            )
        
        st.markdown("---")
        
        # Cluster recommendations
        st.subheader("🎯 Similar Song Recommendations")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            # Create display format for songs
            if 'track_name' in df_clustered.columns:
                song_options = df_clustered.apply(
                    lambda x: f"{x.get('track_name', 'Unknown')} - {x.get('artist_name', 'Unknown Artist')} (Cluster {x['Cluster']})",
                    axis=1
                ).tolist()
            else:
                song_options = [f"Song {i} (Cluster {df_clustered.iloc[i]['Cluster']})" for i in range(len(df_clustered))]
            
            selected_song_idx = st.selectbox(
                "Select a Song",
                range(len(df_clustered)),
                format_func=lambda x: song_options[x]
            )
            
            n_recommendations = st.slider("Number of Recommendations", 5, 20, 10)
        
        with col2:
            if st.button("🔍 Find Similar Songs", type="primary"):
                selected_song = df_clustered.iloc[selected_song_idx]
                same_cluster = df_clustered[
                    (df_clustered['Cluster'] == selected_song['Cluster']) &
                    (df_clustered.index != selected_song_idx)
                ]
                
                if len(same_cluster) > 0:
                    # Calculate similarity based on features
                    feature_cols = st.session_state.selected_features
                    
                    # Get feature values as numpy arrays with proper dtype
                    selected_features_values = selected_song[feature_cols].values.astype(np.float64)
                    cluster_features_values = same_cluster[feature_cols].values.astype(np.float64)
                    
                    # Calculate Euclidean distance manually to avoid dtype issues
                    distances = np.sqrt(np.sum((cluster_features_values - selected_features_values) ** 2, axis=1))
                    
                    same_cluster = same_cluster.copy()
                    same_cluster['similarity'] = 1 / (1 + distances)
                    similar_songs = same_cluster.nlargest(n_recommendations, 'similarity')
                    
                    st.write(f"### Top {n_recommendations} Similar Songs:")
                    
                    display_cols = ['similarity'] + st.session_state.selected_features[:3]
                    for col in ['track_name', 'artist_name']:
                        if col in similar_songs.columns:
                            display_cols.insert(0, col)
                    
                    st.dataframe(
                        similar_songs[display_cols],
                        use_container_width=True
                    )
                else:
                    st.warning("No other songs found in the same cluster!")

# Tab 6: Model Evaluation
with tab6:
    st.header("📉 Model Evaluation")
    
    if 'metrics' not in st.session_state:
        st.info("👈 Please run clustering from the sidebar first!")
    else:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "Silhouette Score",
                f"{st.session_state.metrics['silhouette']:.3f}",
                help="Range: -1 to 1. Higher is better. >0.5 is good."
            )
        
        with col2:
            st.metric(
                "Davies-Bouldin Index",
                f"{st.session_state.metrics['davies_bouldin']:.3f}",
                help="Lower is better. Values closer to 0 indicate better clustering."
            )
        
        with col3:
            st.metric(
                "Calinski-Harabasz Score",
                f"{st.session_state.metrics['calinski']:.2f}",
                help="Higher is better. Measures cluster density and separation."
            )
        
        # Interpretation guide
        with st.expander("📖 Metrics Interpretation Guide"):
            st.markdown("""
            **Silhouette Score:**
            - Range: -1 to 1
            - > 0.7: Strong clustering
            - 0.5 - 0.7: Reasonable clustering
            - 0.25 - 0.5: Weak clustering
            - < 0.25: No substantial clustering
            
            **Davies-Bouldin Index:**
            - Lower values indicate better clustering
            - Values closer to 0 are ideal
            - Measures average similarity between clusters
            
            **Calinski-Harabasz Score:**
            - Higher values indicate better-defined clusters
            - Also known as Variance Ratio Criterion
            - Ratio of between-cluster to within-cluster variance
            """)
        
        st.markdown("---")
        
        # Elbow method visualization
        st.subheader("📈 Elbow Method Analysis")
        
        # Limit k range based on dataset size
        max_k = min(10, len(st.session_state.data) // 100, len(st.session_state.data) // 10)
        if max_k < 3:
            st.warning("Dataset too small for elbow method analysis. Need at least 300 samples.")
        else:
            with st.spinner("Computing elbow curve..."):
                inertias = []
                silhouettes = []
                k_range = range(2, max_k + 1)
                
                # Use sampling for large datasets
                if len(st.session_state.data) > 10000:
                    sample_size = 10000
                    sample_df = st.session_state.data.sample(n=sample_size, random_state=42)
                    X_scaled = StandardScaler().fit_transform(sample_df[st.session_state.selected_features])
                    st.info(f"ℹ️ Using {sample_size} samples for elbow analysis (dataset has {len(st.session_state.data)} rows)")
                else:
                    X_scaled = StandardScaler().fit_transform(
                        st.session_state.data[st.session_state.selected_features]
                    )
                
                for k in k_range:
                    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=100)
                    labels = kmeans.fit_predict(X_scaled)
                    inertias.append(kmeans.inertia_)
                    if len(np.unique(labels)) > 1:
                        silhouettes.append(silhouette_score(X_scaled, labels))
                    else:
                        silhouettes.append(0)
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig1 = go.Figure()
            fig1.add_trace(go.Scatter(
                x=list(k_range),
                y=inertias,
                mode='lines+markers',
                marker=dict(size=10, color='rgb(102, 126, 234)'),
                line=dict(width=3)
            ))
            
            fig1.update_layout(
                title="Elbow Curve (Inertia)",
                xaxis_title="Number of Clusters (k)",
                yaxis_title="Inertia (SSE)",
                height=400,
                template="plotly_white"
            )
            
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=list(k_range),
                y=silhouettes,
                mode='lines+markers',
                marker=dict(size=10, color='rgb(255, 107, 107)'),
                line=dict(width=3)
            ))
            
            fig2.update_layout(
                title="Silhouette Score vs K",
                xaxis_title="Number of Clusters (k)",
                yaxis_title="Silhouette Score",
                height=400,
                template="plotly_white"
            )
            
            st.plotly_chart(fig2, use_container_width=True)
        
        # Optimal k suggestion
        if silhouettes:
            optimal_k = k_range[silhouettes.index(max(silhouettes))]
            st.info(f"💡 **Suggested optimal k:** {optimal_k} (based on highest silhouette score: {max(silhouettes):.3f})")
        
        st.markdown("---")
        
        # Cluster quality analysis
        st.subheader("🎯 Individual Cluster Quality")
        
        df_clustered = st.session_state.data.copy()
        df_clustered['Cluster'] = st.session_state.clusters
        
        from sklearn.metrics import silhouette_samples
        
        X_scaled = StandardScaler().fit_transform(
            df_clustered[st.session_state.selected_features]
        )
        
        if len(np.unique(st.session_state.clusters)) > 1:
            silhouette_vals = silhouette_samples(X_scaled, st.session_state.clusters)
            df_clustered['Silhouette'] = silhouette_vals
            
            cluster_silhouette = df_clustered.groupby('Cluster')['Silhouette'].mean().sort_values(ascending=False)
            
            fig = go.Figure(data=[
                go.Bar(
                    x=cluster_silhouette.index,
                    y=cluster_silhouette.values,
                    marker_color=['green' if x > 0.5 else 'orange' if x > 0.3 else 'red' for x in cluster_silhouette.values],
                    text=cluster_silhouette.values.round(3),
                    textposition='auto'
                )
            ])
            
            fig.add_hline(y=0.5, line_dash="dash", line_color="green", 
                          annotation_text="Good Threshold (0.5)")
            fig.add_hline(y=st.session_state.metrics['silhouette'], line_dash="dot", 
                          line_color="blue", annotation_text="Average")
            
            fig.update_layout(
                title="Silhouette Score by Cluster",
                xaxis_title="Cluster",
                yaxis_title="Silhouette Score",
                height=400,
                template="plotly_white"
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("---")
            
            # Silhouette plot
            st.subheader("📊 Silhouette Analysis Plot")
            
            fig, ax = plt.subplots(figsize=(10, 6))
            
            y_lower = 10
            for i in sorted(df_clustered['Cluster'].unique()):
                cluster_silhouette_vals = silhouette_vals[st.session_state.clusters == i]
                cluster_silhouette_vals.sort()
                
                size_cluster_i = cluster_silhouette_vals.shape[0]
                y_upper = y_lower + size_cluster_i
                
                color = plt.cm.Set3(i / len(df_clustered['Cluster'].unique()))
                ax.fill_betweenx(np.arange(y_lower, y_upper),
                                0, cluster_silhouette_vals,
                                facecolor=color, edgecolor=color, alpha=0.7)
                
                ax.text(-0.05, y_lower + 0.5 * size_cluster_i, str(i))
                y_lower = y_upper + 10
            
            ax.set_title("Silhouette Plot for Each Cluster")
            ax.set_xlabel("Silhouette Coefficient")
            ax.set_ylabel("Cluster")
            ax.axvline(x=st.session_state.metrics['silhouette'], color="red", linestyle="--", label="Average")
            ax.set_xlim([-0.1, 1])
            ax.legend()
            
            st.pyplot(fig)
        
        st.markdown("---")
        
        # Export results
        st.subheader("💾 Export Results")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Export clustered data
            df_export = df_clustered.copy()
            csv_data = df_export.to_csv(index=False)
            
            st.download_button(
                label="📥 Download Clustered Dataset (CSV)",
                data=csv_data,
                file_name="music_clusters_with_labels.csv",
                mime="text/csv",
                help="Download the complete dataset with cluster assignments"
            )
        
        with col2:
            # Export cluster summary
            if 'Silhouette' in df_clustered.columns:
                cluster_summary = df_clustered.groupby('Cluster')[st.session_state.selected_features].mean()
                cluster_summary['Song_Count'] = df_clustered.groupby('Cluster').size()
                cluster_summary['Avg_Silhouette'] = df_clustered.groupby('Cluster')['Silhouette'].mean()
                
                csv_summary = cluster_summary.to_csv()
                
                st.download_button(
                    label="📥 Download Cluster Summary (CSV)",
                    data=csv_summary,
                    file_name="cluster_summary_statistics.csv",
                    mime="text/csv",
                    help="Download summary statistics for each cluster"
                )
        
        with col3:
            # Export evaluation metrics
            metrics_df = pd.DataFrame({
                'Metric': ['Silhouette Score', 'Davies-Bouldin Index', 'Calinski-Harabasz Score'],
                'Value': [
                    st.session_state.metrics['silhouette'],
                    st.session_state.metrics['davies_bouldin'],
                    st.session_state.metrics['calinski']
                ],
                'Algorithm': [st.session_state.get('algorithm', 'N/A')] * 3,
                'Features_Used': [', '.join(st.session_state.selected_features)] * 3
            })
            
            csv_metrics = metrics_df.to_csv(index=False)
            
            st.download_button(
                label="📥 Download Evaluation Metrics (CSV)",
                data=csv_metrics,
                file_name="clustering_evaluation_metrics.csv",
                mime="text/csv",
                help="Download clustering evaluation metrics"
            )

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 20px;'>
    <p><strong>Amazon Music Clustering Analytics Dashboard</strong></p>
    <p>Built with Streamlit | K-Means, DBSCAN, Hierarchical Clustering | PCA & t-SNE Visualization</p>
    <p>🎵 Powered by Unsupervised Machine Learning</p>
    <p style='font-size: 0.8em; margin-top: 10px;'>💡 Upload your CSV/Excel file with music features to begin clustering analysis</p>
</div>
""", unsafe_allow_html=True)