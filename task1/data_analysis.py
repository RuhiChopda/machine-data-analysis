import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class DataAnalyzer:
    def __init__(self):
        self.summary_stats = None
        self.correlation_matrix = None
        
    def analyze(self, data):
        """Perform comprehensive exploratory data analysis"""
        results = {}
        
        # Basic statistics
        results['summary_stats'] = data.describe()
        results['missing_values'] = data.isnull().sum()
        results['data_types'] = data.dtypes
        
        # Correlation analysis
        results['correlation_matrix'] = data.corr()
        
        # Data quality checks
        results['outliers'] = self._detect_outliers(data)
        results['data_gaps'] = self._detect_time_gaps(data)
        
        return results
    
    def _detect_outliers(self, data):
        """Detect outliers using IQR method"""
        outliers = {}
        for column in data.select_dtypes(include=[np.number]).columns:
            Q1 = data[column].quantile(0.25)
            Q3 = data[column].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outlier_mask = (data[column] < lower_bound) | (data[column] > upper_bound)
            outliers[column] = {
                'count': outlier_mask.sum(),
                'percentage': (outlier_mask.sum() / len(data)) * 100
            }
        
        return outliers
    
    def _detect_time_gaps(self, data):
        """Detect gaps in time series data"""
        if not isinstance(data.index, pd.DatetimeIndex):
            return {"error": "Index is not datetime"}
        
        expected_freq = pd.Timedelta(minutes=5)
        time_diffs = data.index.to_series().diff()[1:]
        gaps = time_diffs[time_diffs > expected_freq * 1.5]
        
        return {
            'gap_count': len(gaps),
            'total_gap_time': gaps.sum(),
            'largest_gap': gaps.max() if len(gaps) > 0 else pd.Timedelta(0)
        }
    
    def detect_shutdowns(self, data, threshold_std=2.0):
        """Detect shutdown/idle periods based on low activity"""
        # Calculate combined activity score
        activity_score = np.sqrt(
            data['Cyclone_Inlet_Gas_Temp'].rolling(window=12).std()**2 +
            data['Cyclone_Gas_Outlet_Temp'].rolling(window=12).std()**2 +
            np.abs(data['Cyclone_Outlet_Gas_draft']).rolling(window=12).mean()
        )
        
        # Determine shutdown threshold
        threshold = activity_score.mean() - threshold_std * activity_score.std()
        shutdown_mask = activity_score < threshold
        
        # Find continuous shutdown periods
        shutdown_periods = []
        in_shutdown = False
        start_time = None
        
        for i, is_shutdown in enumerate(shutdown_mask):
            if is_shutdown and not in_shutdown:
                # Start of shutdown
                in_shutdown = True
                start_time = data.index[i]
            elif not is_shutdown and in_shutdown:
                # End of shutdown
                in_shutdown = False
                end_time = data.index[i-1]
                duration = (end_time - start_time).total_seconds() / 3600  # hours
                
                if duration >= 0.5:  # Minimum 30 minutes
                    shutdown_periods.append({
                        'start': start_time,
                        'end': end_time,
                        'duration_hours': duration
                    })
        
        # Handle case where data ends during shutdown
        if in_shutdown and start_time:
            end_time = data.index[-1]
            duration = (end_time - start_time).total_seconds() / 3600
            if duration >= 0.5:
                shutdown_periods.append({
                    'start': start_time,
                    'end': end_time,
                    'duration_hours': duration
                })
        
        total_downtime = sum([period['duration_hours'] for period in shutdown_periods])
        
        return {
            'shutdown_periods': shutdown_periods,
            'total_downtime': total_downtime,
            'shutdown_mask': shutdown_mask
        }
    
    def plot_correlation_matrix(self, data):
        """Create correlation matrix heatmap"""
        plt.figure(figsize=(10, 8))
        correlation_matrix = data.corr()
        
        # Create mask for upper triangle
        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
        
        # Generate heatmap
        sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='coolwarm',
                   center=0, square=True, fmt='.2f', cbar_kws={"shrink": .8})
        
        plt.title('Sensor Variables Correlation Matrix')
        plt.tight_layout()
        return plt.gcf()
    
    def plot_time_series(self, data, sample_days=7):
        """Plot time series data for visualization"""
        # Sample a week of data for visualization
        sample_data = data.iloc[:sample_days*288]  # 288 = 24*60/5 (5-minute intervals per day)
        
        fig, axes = plt.subplots(3, 2, figsize=(15, 12))
        axes = axes.ravel()
        
        variables = data.columns[:6]  # Plot first 6 variables
        
        for i, var in enumerate(variables):
            if i < len(axes):
                axes[i].plot(sample_data.index, sample_data[var], linewidth=1)
                axes[i].set_title(f'{var}')
                axes[i].grid(True, alpha=0.3)
                axes[i].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        return fig
    
    def plot_shutdowns(self, data, shutdown_periods):
        """Visualize shutdown periods over time"""
        # Sample one year of data for visualization
        sample_size = min(len(data), 365 * 288)  # 365 days * 288 intervals per day
        sample_data = data.iloc[:sample_size]
        
        fig, ax = plt.subplots(figsize=(15, 6))
        
        # Plot main temperature variable
        ax.plot(sample_data.index, sample_data['Cyclone_Inlet_Gas_Temp'], 
                linewidth=1, alpha=0.7, label='Inlet Gas Temperature')
        
        # Highlight shutdown periods
        for period in shutdown_periods:
            if period['start'] <= sample_data.index[-1]:
                shutdown_start = max(period['start'], sample_data.index[0])
                shutdown_end = min(period['end'], sample_data.index[-1])
                
                ax.axvspan(shutdown_start, shutdown_end, 
                          alpha=0.3, color='red', label='Shutdown Period')
        
        ax.set_title('Cyclone Operation with Shutdown Periods Highlighted')
        ax.set_xlabel('Time')
        ax.set_ylabel('Temperature (°C)')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        plt.tight_layout()
        return fig
