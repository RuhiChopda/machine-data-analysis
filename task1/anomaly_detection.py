import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
import seaborn as sns
from datetime import timedelta

class AnomalyDetector:
    def __init__(self):
        self.scaler = StandardScaler()
        self.detectors = {}
        
    def detect_anomalies(self, data, cluster_labels, contamination=0.05):
        """Detect contextual anomalies based on cluster states"""
        anomaly_results = {
            'anomaly_periods': [],
            'anomaly_scores': [],
            'root_cause_analysis': []
        }
        
        unique_clusters = set(cluster_labels)
        if -1 in unique_clusters:
            unique_clusters.remove(-1)  # Remove noise cluster
        
        all_anomaly_scores = np.zeros(len(data))
        
        # Train cluster-specific anomaly detectors
        for cluster_id in unique_clusters:
            cluster_mask = cluster_labels == cluster_id
            cluster_data = data[cluster_mask]
            
            if len(cluster_data) < 50:  # Skip small clusters
                continue
            
            # Prepare features for this cluster
            features = self._prepare_anomaly_features(cluster_data)
            features_scaled = self.scaler.fit_transform(features)
            
            # Train Isolation Forest for this cluster
            detector = IsolationForest(
                contamination=contamination,
                random_state=42,
                n_estimators=100
            )
            
            cluster_scores = detector.fit_predict(features_scaled)
            anomaly_scores = detector.score_samples(features_scaled)
            
            # Store anomaly scores
            all_anomaly_scores[cluster_mask] = anomaly_scores
            
            # Find anomalous periods in this cluster
            anomaly_mask = cluster_scores == -1
            anomaly_periods = self._extract_anomaly_periods(
                cluster_data[anomaly_mask], 
                cluster_id
            )
            
            anomaly_results['anomaly_periods'].extend(anomaly_periods)
        
        anomaly_results['anomaly_scores'] = all_anomaly_scores
        
        # Perform root cause analysis for most significant anomalies
        anomaly_results['root_cause_analysis'] = self._perform_root_cause_analysis(
            data, anomaly_results['anomaly_periods'][:6]  # Analyze top 6 anomalies
        )
        
        return anomaly_results
    
    def _prepare_anomaly_features(self, data):
        """Prepare features for anomaly detection"""
        features = pd.DataFrame(index=data.index)
        
        # Original features
        for col in data.columns:
            features[col] = data[col]
        
        # Statistical features
        window = 12  # 1-hour rolling window
        for col in data.columns:
            features[f'{col}_rolling_mean'] = data[col].rolling(window).mean()
            features[f'{col}_rolling_std'] = data[col].rolling(window).std()
            features[f'{col}_z_score'] = (data[col] - data[col].rolling(window).mean()) / data[col].rolling(window).std()
        
        # Rate of change features
        for col in data.columns:
            features[f'{col}_diff'] = data[col].diff()
            features[f'{col}_diff2'] = data[col].diff().diff()
        
        # Cross-variable relationships
        features['temp_efficiency'] = data['Cyclone_Inlet_Gas_Temp'] - data['Cyclone_Gas_Outlet_Temp']
        features['draft_balance'] = data['Cyclone_Inlet_Draft'] - data['Cyclone_Outlet_Gas_draft']
        features['material_temp_ratio'] = data['Cyclone_Material_Temp'] / (data['Cyclone_Gas_Outlet_Temp'] + 1e-6)
        
        return features.dropna()
    
    def _extract_anomaly_periods(self, anomaly_data, cluster_id):
        """Extract continuous anomaly periods"""
        if len(anomaly_data) == 0:
            return []
        
        periods = []
        
        # Group consecutive anomalous points
        time_diffs = anomaly_data.index.to_series().diff()
        expected_interval = pd.Timedelta(minutes=5)
        
        current_period_start = anomaly_data.index[0]
        current_period_end = anomaly_data.index[0]
        
        for i in range(1, len(anomaly_data)):
            if time_diffs.iloc[i] <= expected_interval * 2:  # Allow small gaps
                current_period_end = anomaly_data.index[i]
            else:
                # End current period, start new one
                period_duration = (current_period_end - current_period_start).total_seconds() / 60
                if period_duration >= 10:  # Minimum 10 minutes
                    periods.append({
                        'start': current_period_start,
                        'end': current_period_end,
                        'duration_minutes': period_duration,
                        'cluster_id': cluster_id,
                        'severity': 'moderate'  # Will be updated in root cause analysis
                    })
                
                current_period_start = anomaly_data.index[i]
                current_period_end = anomaly_data.index[i]
        
        # Handle final period
        period_duration = (current_period_end - current_period_start).total_seconds() / 60
        if period_duration >= 10:
            periods.append({
                'start': current_period_start,
                'end': current_period_end,
                'duration_minutes': period_duration,
                'cluster_id': cluster_id,
                'severity': 'moderate'
            })
        
        return periods
    
    def _perform_root_cause_analysis(self, data, anomaly_periods):
        """Perform root cause analysis for significant anomalies"""
        analyses = []
        
        for period in anomaly_periods:
            if len(analyses) >= 6:  # Limit to 6 analyses
                break
                
            analysis = {
                'timestamp': period['start'].strftime('%Y-%m-%d %H:%M:%S'),
                'start': period['start'],
                'end': period['end'],
                'duration': period['duration_minutes'],
                'cluster_id': period['cluster_id']
            }
            
            # Get context data (before, during, after anomaly)
            context_start = period['start'] - timedelta(hours=1)
            context_end = period['end'] + timedelta(hours=1)
            
            context_data = data[context_start:context_end]
            anomaly_data = data[period['start']:period['end']]
            
            if len(context_data) == 0 or len(anomaly_data) == 0:
                continue
            
            # Analyze variable changes
            variable_changes = {}
            for col in data.columns:
                before_mean = context_data[col][:len(context_data)//3].mean()
                during_mean = anomaly_data[col].mean()
                after_mean = context_data[col][-len(context_data)//3:].mean()
                
                change_during = during_mean - before_mean
                change_after = after_mean - during_mean
                
                variable_changes[col] = {
                    'change_during': change_during,
                    'change_after': change_after,
                    'relative_change': abs(change_during) / (abs(before_mean) + 1e-6)
                }
            
            # Find most implicated variables
            implicated_vars = sorted(
                variable_changes.items(),
                key=lambda x: x[1]['relative_change'],
                reverse=True
            )[:3]
            
            # Generate hypothesis based on patterns
            hypothesis, evidence = self._generate_hypothesis(
                implicated_vars, variable_changes, period
            )
            
            analysis['hypothesis'] = hypothesis
            analysis['evidence'] = evidence
            analysis['implicated_variables'] = [var[0] for var in implicated_vars]
            analysis['variable_changes'] = variable_changes
            
            analyses.append(analysis)
        
        return analyses
    
    def _generate_hypothesis(self, implicated_vars, variable_changes, period):
        """Generate root cause hypothesis based on variable patterns"""
        primary_var = implicated_vars[0]
        var_name = primary_var[0]
        change_info = primary_var[1]
        
        hypothesis = ""
        evidence = []
        
        # Temperature-based anomalies
        if 'Temp' in var_name:
            if change_info['change_during'] > 0:
                if 'Inlet' in var_name:
                    hypothesis = "Sudden increase in inlet gas temperature suggests upstream process disturbance or fuel composition change"
                    evidence.append(f"Inlet temperature increased by {change_info['change_during']:.1f}°C during anomaly")
                elif 'Outlet' in var_name:
                    hypothesis = "Outlet temperature spike indicates potential heat exchanger fouling or flow restriction"
                    evidence.append(f"Outlet temperature rose by {change_info['change_during']:.1f}°C")
                else:
                    hypothesis = "Material temperature increase suggests cyclone efficiency degradation or overloading"
                    evidence.append(f"Material temperature increased by {change_info['change_during']:.1f}°C")
            else:
                if 'Inlet' in var_name:
                    hypothesis = "Sudden drop in inlet temperature indicates upstream feed interruption or combustion issues"
                    evidence.append(f"Inlet temperature dropped by {abs(change_info['change_during']):.1f}°C")
                else:
                    hypothesis = "Temperature drop suggests possible bypass flow or heat loss"
                    evidence.append(f"Temperature decreased by {abs(change_info['change_during']):.1f}°C")
        
        # Draft-based anomalies
        elif 'draft' in var_name or 'Draft' in var_name:
            if change_info['change_during'] > 0:
                hypothesis = "Draft pressure increase indicates potential blockage or fan performance issues"
                evidence.append(f"Draft pressure increased by {change_info['change_during']:.1f} units")
            else:
                hypothesis = "Draft pressure drop suggests possible leak, damper malfunction, or fan issues"
                evidence.append(f"Draft pressure decreased by {abs(change_info['change_during']):.1f} units")
        
        # Add secondary evidence
        for var, info in variable_changes.items():
            if abs(info['relative_change']) > 0.1:  # 10% change threshold
                if info['change_during'] > 0:
                    evidence.append(f"{var} increased by {info['relative_change']*100:.1f}% during event")
                else:
                    evidence.append(f"{var} decreased by {info['relative_change']*100:.1f}% during event")
        
        # Add timing information
        evidence.append(f"Anomaly duration: {period['duration_minutes']:.1f} minutes")
        evidence.append(f"Occurred in operational state {period['cluster_id']}")
        
        return hypothesis, evidence
    
    def plot_anomaly_context(self, data, start_time, end_time):
        """Plot anomaly with surrounding context"""
        # Extend context window
        context_start = start_time - timedelta(hours=2)
        context_end = end_time + timedelta(hours=2)
        
        context_data = data[context_start:context_end]
        
        if len(context_data) == 0:
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.text(0.5, 0.5, 'No data available for this time period', 
                   ha='center', va='center', transform=ax.transAxes)
            return fig
        
        fig, axes = plt.subplots(3, 2, figsize=(15, 12))
        axes = axes.ravel()
        
        variables = data.columns[:6]
        
        for i, var in enumerate(variables):
            if i < len(axes):
                # Plot context data
                axes[i].plot(context_data.index, context_data[var], 
                           linewidth=1, alpha=0.7, color='blue', label='Normal')
                
                # Highlight anomaly period
                anomaly_data = context_data[start_time:end_time]
                if len(anomaly_data) > 0:
                    axes[i].plot(anomaly_data.index, anomaly_data[var], 
                               linewidth=2, color='red', label='Anomaly')
                
                axes[i].set_title(var.replace('Cyclone_', ''))
                axes[i].grid(True, alpha=0.3)
                axes[i].legend()
                axes[i].tick_params(axis='x', rotation=45)
        
        plt.suptitle(f'Anomaly Context: {start_time} to {end_time}')
        plt.tight_layout()
        return fig
