import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def generate_cyclone_data(duration_years=3, interval_minutes=5, seed=42):
    """
    Generate realistic cyclone sensor data with proper time series characteristics
    """
    np.random.seed(seed)
    
    # Calculate total number of records
    total_minutes = duration_years * 365 * 24 * 60
    num_records = int(total_minutes / interval_minutes)
    
    print(f"Generating {num_records:,} records of cyclone sensor data...")
    
    # Create datetime index
    start_date = datetime(2021, 1, 1)
    date_range = pd.date_range(
        start=start_date,
        periods=num_records,
        freq=f'{interval_minutes}T'
    )
    
    # Initialize data storage
    data = {}
    
    # Generate base operational patterns
    time_hours = np.array([(dt.hour + dt.minute/60) for dt in date_range])
    day_of_year = np.array([dt.dayofyear for dt in date_range])
    
    # Seasonal patterns (annual cycle)
    seasonal_cycle = np.sin(2 * np.pi * day_of_year / 365.25)
    
    # Daily patterns (higher activity during day shift)
    daily_cycle = 0.3 * np.sin(2 * np.pi * time_hours / 24 - np.pi/2) + 0.3
    
    # Weekly patterns (lower activity on weekends)
    weekly_cycle = np.array([0.8 if dt.weekday() >= 5 else 1.0 for dt in date_range])
    
    # Generate shutdown periods (maintenance windows)
    shutdown_periods = generate_shutdown_periods(date_range, num_records)
    
    # Generate operational states
    operational_states = generate_operational_states(num_records, shutdown_periods)
    
    # Generate Cyclone_Inlet_Gas_Temp
    base_inlet_temp = 350  # Base temperature in Celsius
    
    # State-based temperature adjustments
    state_temp_adjustments = {
        'normal': 0,
        'high_load': 50,
        'low_load': -30,
        'startup': -20,
        'degraded': 15,
        'shutdown': -300
    }
    
    inlet_temp = base_inlet_temp + 30 * seasonal_cycle + 20 * daily_cycle
    
    for i, state in enumerate(operational_states):
        inlet_temp[i] += state_temp_adjustments.get(state, 0)
    
    # Add realistic noise and trends
    inlet_temp += np.random.normal(0, 8, num_records)  # Measurement noise
    inlet_temp += np.cumsum(np.random.normal(0, 0.02, num_records))  # Long-term drift
    
    # Ensure physical limits
    inlet_temp = np.clip(inlet_temp, 20, 500)
    
    data['Cyclone_Inlet_Gas_Temp'] = inlet_temp
    
    # Generate Cyclone_Gas_Outlet_Temp (correlated with inlet)
    thermal_efficiency = 0.6 + 0.1 * np.random.normal(0, 1, num_records)
    thermal_efficiency = np.clip(thermal_efficiency, 0.4, 0.8)
    
    outlet_temp = inlet_temp * (1 - thermal_efficiency) + np.random.normal(0, 5, num_records)
    outlet_temp = np.clip(outlet_temp, 20, 400)
    
    data['Cyclone_Gas_Outlet_Temp'] = outlet_temp
    
    # Generate Cyclone_Material_Temp (related to outlet temp)
    material_temp = outlet_temp * 0.7 + 30 + np.random.normal(0, 3, num_records)
    material_temp = np.clip(material_temp, 20, 300)
    
    data['Cyclone_Material_Temp'] = material_temp
    
    # Generate Draft Pressures
    base_inlet_draft = 30
    inlet_draft_variation = 10 * (seasonal_cycle + daily_cycle * weekly_cycle)
    
    # State-based draft adjustments
    state_draft_adjustments = {
        'normal': 0,
        'high_load': 8,
        'low_load': -5,
        'startup': -10,
        'degraded': 12,
        'shutdown': -25
    }
    
    inlet_draft = base_inlet_draft + inlet_draft_variation
    for i, state in enumerate(operational_states):
        inlet_draft[i] += state_draft_adjustments.get(state, 0)
    
    inlet_draft += np.random.normal(0, 2, num_records)
    inlet_draft = np.clip(inlet_draft, 0, 60)
    
    data['Cyclone_Inlet_Draft'] = inlet_draft
    
    # Generate Cyclone_Outlet_Gas_draft (pressure drop relationship)
    pressure_drop = 5 + 0.1 * inlet_temp + np.random.normal(0, 1, num_records)
    outlet_draft = inlet_draft - pressure_drop
    outlet_draft = np.clip(outlet_draft, 0, 50)
    
    data['Cyclone_Outlet_Gas_draft'] = outlet_draft
    
    # Generate Cyclone_cone_draft (intermediate pressure)
    cone_draft = (inlet_draft + outlet_draft) / 2 + np.random.normal(0, 1.5, num_records)
    cone_draft = np.clip(cone_draft, 0, 55)
    
    data['Cyclone_cone_draft'] = cone_draft
    
    # Add realistic anomalies
    data = add_realistic_anomalies(data, date_range, operational_states)
    
    # Create DataFrame
    df = pd.DataFrame(data, index=date_range)
    
    # Add some missing values (realistic for sensor data)
    missing_probability = 0.001  # 0.1% missing data
    for column in df.columns:
        missing_mask = np.random.random(len(df)) < missing_probability
        df.loc[missing_mask, column] = np.nan
    
    # Ensure data quality
    df = df.interpolate(method='linear', limit=3)  # Fill small gaps
    
    print(f"Generated {len(df):,} records with {len(df.columns)} variables")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    
    return df

def generate_shutdown_periods(date_range, num_records):
    """Generate realistic shutdown periods for maintenance"""
    shutdown_periods = []
    
    # Monthly maintenance windows (typically 2-4 hours)
    for month in range(1, 37):  # 3 years
        # Scheduled maintenance (usually on weekends)
        maintenance_date = datetime(2021, 1, 1) + timedelta(days=30*month + np.random.randint(-5, 5))
        
        # Adjust to weekend
        while maintenance_date.weekday() < 5:  # Move to weekend
            maintenance_date += timedelta(days=1)
        
        # Random maintenance duration (2-6 hours)
        duration_hours = np.random.uniform(2, 6)
        start_idx = None
        
        # Find index in date range
        for i, dt in enumerate(date_range):
            if abs((dt - maintenance_date).total_seconds()) < 3600:  # Within 1 hour
                start_idx = i
                break
        
        if start_idx is not None:
            duration_steps = int(duration_hours * 12)  # 5-minute intervals
            end_idx = min(start_idx + duration_steps, num_records - 1)
            shutdown_periods.append((start_idx, end_idx, 'maintenance'))
    
    # Random unscheduled shutdowns (equipment issues)
    num_unscheduled = np.random.randint(8, 15)  # 8-15 unscheduled shutdowns over 3 years
    
    for _ in range(num_unscheduled):
        start_idx = np.random.randint(1000, num_records - 1000)
        duration_hours = np.random.uniform(0.5, 3)  # 30 minutes to 3 hours
        duration_steps = int(duration_hours * 12)
        end_idx = min(start_idx + duration_steps, num_records - 1)
        
        # Check for overlap with existing shutdowns
        overlap = False
        for existing_start, existing_end, _ in shutdown_periods:
            if not (end_idx < existing_start or start_idx > existing_end):
                overlap = True
                break
        
        if not overlap:
            shutdown_periods.append((start_idx, end_idx, 'unscheduled'))
    
    return shutdown_periods

def generate_operational_states(num_records, shutdown_periods):
    """Generate operational states for each time point"""
    states = ['normal'] * num_records
    
    # Apply shutdown periods
    for start_idx, end_idx, shutdown_type in shutdown_periods:
        for i in range(start_idx, end_idx + 1):
            if i < num_records:
                states[i] = 'shutdown'
        
        # Add startup/shutdown transitions
        startup_duration = min(24, start_idx)  # 2 hours startup
        shutdown_duration = min(24, num_records - end_idx - 1)  # 2 hours shutdown
        
        for i in range(max(0, start_idx - startup_duration), start_idx):
            if states[i] != 'shutdown':
                states[i] = 'startup'
        
        for i in range(end_idx + 1, min(num_records, end_idx + 1 + startup_duration)):
            if states[i] != 'shutdown':
                states[i] = 'startup'
    
    # Generate load variations during normal operation
    for i in range(num_records):
        if states[i] == 'normal':
            # Randomly assign load states
            rand = np.random.random()
            if rand < 0.15:
                states[i] = 'high_load'
            elif rand < 0.25:
                states[i] = 'low_load'
            elif rand < 0.05:
                states[i] = 'degraded'
    
    return states

def add_realistic_anomalies(data, date_range, operational_states):
    """Add realistic anomalies to the generated data"""
    num_records = len(date_range)
    
    # Temperature spikes (heat exchanger issues)
    num_temp_anomalies = np.random.randint(15, 25)
    for _ in range(num_temp_anomalies):
        start_idx = np.random.randint(100, num_records - 100)
        if operational_states[start_idx] not in ['shutdown', 'startup']:
            duration = np.random.randint(3, 12)  # 15 minutes to 1 hour
            
            # Temperature spike
            spike_magnitude = np.random.uniform(30, 80)
            for i in range(start_idx, min(start_idx + duration, num_records)):
                data['Cyclone_Gas_Outlet_Temp'][i] += spike_magnitude * np.exp(-(i - start_idx) / 3)
    
    # Draft pressure drops (air leaks, fan issues)
    num_draft_anomalies = np.random.randint(10, 20)
    for _ in range(num_draft_anomalies):
        start_idx = np.random.randint(100, num_records - 100)
        if operational_states[start_idx] not in ['shutdown', 'startup']:
            duration = np.random.randint(2, 8)  # 10-40 minutes
            
            # Draft drop
            drop_magnitude = np.random.uniform(10, 25)
            for i in range(start_idx, min(start_idx + duration, num_records)):
                reduction_factor = 1 - (drop_magnitude / 100) * np.exp(-(i - start_idx) / 2)
                data['Cyclone_Inlet_Draft'][i] *= reduction_factor
                data['Cyclone_Outlet_Gas_draft'][i] *= reduction_factor
                data['Cyclone_cone_draft'][i] *= reduction_factor
    
    # Material temperature irregularities
    num_material_anomalies = np.random.randint(8, 15)
    for _ in range(num_material_anomalies):
        start_idx = np.random.randint(100, num_records - 100)
        if operational_states[start_idx] not in ['shutdown', 'startup']:
            duration = np.random.randint(4, 15)  # 20 minutes to 1.25 hours
            
            # Material temperature deviation
            deviation = np.random.uniform(-20, 30)
            for i in range(start_idx, min(start_idx + duration, num_records)):
                data['Cyclone_Material_Temp'][i] += deviation * np.exp(-(i - start_idx) / 5)
    
    return data

def add_sensor_noise_and_drift(data):
    """Add realistic sensor noise and drift patterns"""
    for column in data.keys():
        # Add measurement noise (different for each sensor type)
        if 'Temp' in column:
            noise_std = 2.0  # Temperature sensors have ±2°C noise
        elif 'draft' in column or 'Draft' in column:
            noise_std = 1.0  # Pressure sensors have ±1 unit noise
        else:
            noise_std = 1.0
        
        noise = np.random.normal(0, noise_std, len(data[column]))
        data[column] += noise
        
        # Add sensor drift (slow changes over time)
        drift_rate = np.random.normal(0, 0.001, len(data[column]))  # Very slow drift
        drift = np.cumsum(drift_rate)
        data[column] += drift
        
        # Add occasional sensor calibration corrections (step changes)
        num_calibrations = np.random.randint(2, 6)  # 2-6 calibrations over 3 years
        for _ in range(num_calibrations):
            calib_idx = np.random.randint(1000, len(data[column]) - 1000)
            calib_correction = np.random.normal(0, 3)  # Calibration correction
            data[column][calib_idx:] += calib_correction
    
    return data

def generate_test_scenarios():
    """Generate specific test scenarios for validation"""
    scenarios = {
        'normal_operation': {
            'description': 'Normal operational data for baseline testing',
            'duration_hours': 168,  # 1 week
            'patterns': ['daily_cycle', 'stable_operation']
        },
        'maintenance_window': {
            'description': 'Planned maintenance shutdown and restart',
            'duration_hours': 48,  # 2 days
            'patterns': ['shutdown', 'cooldown', 'startup']
        },
        'equipment_degradation': {
            'description': 'Gradual equipment performance degradation',
            'duration_hours': 720,  # 30 days
            'patterns': ['efficiency_decline', 'increased_variability']
        },
        'emergency_shutdown': {
            'description': 'Unplanned emergency shutdown event',
            'duration_hours': 24,  # 1 day
            'patterns': ['rapid_shutdown', 'emergency_cooling']
        }
    }
    
    return scenarios

if __name__ == "__main__":
    # Generate sample data for testing
    test_data = generate_cyclone_data(duration_years=1, interval_minutes=5)
    print("Sample data generated successfully!")
    print(test_data.head())
    print(test_data.describe())
