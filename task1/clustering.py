import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import hdbscan
import matplotlib.pyplot as plt
import seaborn as sns

class OperationalStateClustering:
    def __init__(self):
        self.scaler = StandardScaler()
        self.features = None
        self.labels = None
        
    def prepare_features(self, data):
        """Prepare features for clustering"""
        features = data.copy()
        
        # Add lag features
        for col in data.columns:
            features[f'{col}_lag1'] = data[col].shift(1)
            features[f'{col}_lag2'] = data[col].shift(2)
        
        # Add rolling statistics
        window = 12  # 1 hour window (12 * 5 minutes)
        for col in data.columns:
            features[f'{col}_rolling_mean'] = data[col].rolling(window).mean()
            features[f'{col}_rolling_std'] = data[col].rolling(window).std()
            features[f'{col}_rolling_min'] = data[col].rolling(window).min()
            features[f'{col}_rolling_max'] = data[col].rolling(window).max()
        
        # Add delta features (rate of change)
        for col in data.columns:
            features[f'{col}_delta'] = data[col].diff()
            features[f'{col}_delta2'] = data[col].diff().diff()
        
        # Remove rows with NaN values
        features = features.dropna()
        
        return features
    
    def kmeans_clustering(self, data, n_clusters=5, exclude_shutdown=True):
        """Perform K-Means clustering"""
        # Prepare features
        features = self.prepare_features(data)
        
        # Scale features
        features_scaled = self.scaler.fit_transform(features)
        
        # Apply K-Means
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(features_scaled)
        
        # Calculate silhouette score
        silhouette_avg = silhouette_score(features_scaled, labels)
        
        # Analyze clusters
        cluster_summary = self._analyze_clusters(data.loc[features.index], labels)
        
        return {
            'labels': labels,
            'cluster_centers': kmeans.cluster_centers_,
            'silhouette_score': silhouette_avg,
            'cluster_summary': cluster_summary,
            'features_used': features.columns.tolist(),
            'feature_index': features.index
        }
    
    def hdbscan_clustering(self, data, min_cluster_size=50):
        """Perform HDBSCAN clustering"""
        # Prepare features
        features = self.prepare_features(data)
        
        # Scale features
        features_scaled = self.scaler.fit_transform(features)
        
        # Apply HDBSCAN
        clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, 
                                   min_samples=10, 
                                   cluster_selection_epsilon=0.1)
        labels = clusterer.fit_predict(features_scaled)
        
        # Calculate cluster summary
        cluster_summary = self._analyze_clusters(data.loc[features.index], labels)
        
        return {
            'labels': labels,
            'cluster_probabilities': clusterer.probabilities_,
            'cluster_summary': cluster_summary,
            'features_used': features.columns.tolist(),
            'feature_index': features.index,
            'n_clusters': len(set(labels)) - (1 if -1 in labels else 0)
        }
    
    def _analyze_clusters(self, data, labels):
        """Analyze cluster characteristics"""
        cluster_summary = []
        
        unique_labels = sorted(set(labels))
        
        for label in unique_labels:
            cluster_data = data[labels == label]
            
            if len(cluster_data) == 0:
                continue
            
            # Basic statistics
            cluster_stats = {
                'cluster_id': label,
                'size': len(cluster_data),
                'percentage': len(cluster_data) / len(data) * 100,
            }
            
            # Mean values for each sensor
            for col in data.columns:
                cluster_stats[f'{col}_mean'] = cluster_data[col].mean()
                cluster_stats[f'{col}_std'] = cluster_data[col].std()
            
            # Duration analysis
            durations = self._calculate_state_durations(cluster_data.index, labels, label)
            cluster_stats['avg_duration_hours'] = np.mean(durations)
            cluster_stats['total_duration_hours'] = sum(durations)
            cluster_stats['frequency_events'] = len(durations)
            
            # Operational state description
            cluster_stats['description'] = self._describe_operational_state(cluster_stats)
            
            cluster_summary.append(cluster_stats)
        
        return pd.DataFrame(cluster_summary)
    
    def _calculate_state_durations(self, index, all_labels, target_label):
        """Calculate durations of continuous periods in a specific state"""
        durations = []
        current_duration = 0
        
        for i, label in enumerate(all_labels):
            if label == target_label:
                current_duration += 1
            else:
                if current_duration > 0:
                    # Convert to hours (5-minute intervals)
                    durations.append(current_duration * 5 / 60)
                    current_duration = 0
        
        # Handle case where sequence ends in target state
        if current_duration > 0:
            durations.append(current_duration * 5 / 60)
        
        return durations
    
    def _describe_operational_state(self, stats):
        """Generate description for operational state"""
        if stats['cluster_id'] == -1:
            return "Noise/Anomalous Operation"
        
        # Analyze temperature patterns
        inlet_temp = stats['Cyclone_Inlet_Gas_Temp_mean']
        outlet_temp = stats['Cyclone_Gas_Outlet_Temp_mean']
        material_temp = stats['Cyclone_Material_Temp_mean']
        
        # Analyze draft patterns
        inlet_draft = abs(stats['Cyclone_Inlet_Draft_mean'])
        outlet_draft = abs(stats['Cyclone_Outlet_Gas_draft_mean'])
        cone_draft = abs(stats['Cyclone_cone_draft_mean'])
        
        description_parts = []
        
        # Temperature analysis
        if inlet_temp > 400:
            description_parts.append("High Inlet Temperature")
        elif inlet_temp < 200:
            description_parts.append("Low Inlet Temperature")
        else:
            description_parts.append("Moderate Inlet Temperature")
        
        # Draft analysis
        avg_draft = (inlet_draft + outlet_draft + cone_draft) / 3
        if avg_draft > 50:
            description_parts.append("High Draft Pressure")
        elif avg_draft < 20:
            description_parts.append("Low Draft Pressure")
        else:
            description_parts.append("Normal Draft Pressure")
        
        # Load analysis based on temperature differential
        temp_diff = inlet_temp - outlet_temp
        if temp_diff > 100:
            description_parts.append("High Heat Transfer/Load")
        elif temp_diff < 50:
            description_parts.append("Low Heat Transfer/Load")
        else:
            description_parts.append("Normal Load Operation")
        
        # Duration-based classification
        if stats['avg_duration_hours'] > 2:
            description_parts.append("Stable Operation")
        else:
            description_parts.append("Transient State")
        
        return " | ".join(description_parts)
    
    def plot_cluster_analysis(self, data, labels):
        """Create comprehensive cluster visualization"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # PCA visualization
        features = self.prepare_features(data)
        features_scaled = self.scaler.fit_transform(features)
        
        pca = PCA(n_components=2)
        features_pca = pca.fit_transform(features_scaled)
        
        # Plot 1: PCA scatter plot
        scatter = axes[0,0].scatter(features_pca[:, 0], features_pca[:, 1], 
                                   c=labels, cmap='viridis', alpha=0.6)
        axes[0,0].set_title('Clusters in PCA Space')
        axes[0,0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        axes[0,0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        plt.colorbar(scatter, ax=axes[0,0])
        
        # Plot 2: Cluster sizes
        unique_labels, counts = np.unique(labels, return_counts=True)
        axes[0,1].bar(unique_labels, counts)
        axes[0,1].set_title('Cluster Sizes')
        axes[0,1].set_xlabel('Cluster ID')
        axes[0,1].set_ylabel('Number of Points')
        
        # Plot 3: Time series with clusters
        sample_size = min(len(data), 7*288)  # One week
        sample_data = data.iloc[:sample_size]
        sample_labels = labels[:sample_size]
        
        axes[1,0].scatter(range(len(sample_data)), 
                         sample_data['Cyclone_Inlet_Gas_Temp'],
                         c=sample_labels, cmap='viridis', alpha=0.7, s=1)
        axes[1,0].set_title('Time Series Colored by Cluster')
        axes[1,0].set_xlabel('Time Steps')
        axes[1,0].set_ylabel('Inlet Temperature')
        
        # Plot 4: Feature importance (loadings)
        loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
        feature_names = [col.replace('Cyclone_', '') for col in data.columns]
        
        # Show top 10 most important features
        feature_importance = np.sqrt(loadings[:len(feature_names), 0]**2 + loadings[:len(feature_names), 1]**2)
        top_features = np.argsort(feature_importance)[-10:]
        
        axes[1,1].barh(range(len(top_features)), feature_importance[top_features])
        axes[1,1].set_yticks(range(len(top_features)))
        axes[1,1].set_yticklabels([feature_names[i] for i in top_features])
        axes[1,1].set_title('Top Feature Importance in PCA')
        axes[1,1].set_xlabel('Importance Score')
        
        plt.tight_layout()
        return fig
