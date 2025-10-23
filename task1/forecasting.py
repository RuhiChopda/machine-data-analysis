import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')

# Try importing optional forecasting libraries
try:
    from statsmodels.tsa.arima.model import ARIMA
    ARIMA_AVAILABLE = True
except ImportError:
    ARIMA_AVAILABLE = False

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False

class TimeSeriesForecaster:
    def __init__(self):
        self.scaler = StandardScaler()
        
    def arima_forecast(self, data, target_column='Cyclone_Inlet_Gas_Temp', horizon=12, test_size=0.2):
        """ARIMA forecasting"""
        if not ARIMA_AVAILABLE:
            return self._fallback_forecast(data, target_column, horizon, test_size, method='persistence')
        
        # Prepare data
        ts_data = data[target_column].dropna()
        
        # Train-test split
        split_point = int(len(ts_data) * (1 - test_size))
        train_data = ts_data[:split_point]
        test_data = ts_data[split_point:]
        
        forecasts = []
        actuals = []
        forecast_index = []
        
        # Rolling forecast
        for i in range(0, min(len(test_data), horizon * 10), horizon):
            if i + horizon > len(test_data):
                break
                
            # Fit ARIMA model
            try:
                model = ARIMA(train_data, order=(2, 1, 2))
                fitted_model = model.fit()
                
                # Forecast
                forecast = fitted_model.forecast(steps=horizon)
                actual = test_data.iloc[i:i+horizon].values
                
                forecasts.extend(forecast)
                actuals.extend(actual)
                forecast_index.extend(test_data.index[i:i+horizon])
                
                # Update training data
                train_data = pd.concat([train_data, test_data.iloc[i:i+horizon]])
                
            except Exception as e:
                # Fallback to simple forecasting if ARIMA fails
                last_value = train_data.iloc[-1]
                forecast = [last_value] * horizon
                actual = test_data.iloc[i:i+horizon].values
                
                forecasts.extend(forecast)
                actuals.extend(actual)
                forecast_index.extend(test_data.index[i:i+horizon])
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(actuals, forecasts))
        mae = mean_absolute_error(actuals, forecasts)
        
        return {
            'method': 'ARIMA',
            'predictions': forecasts,
            'y_test': actuals,
            'forecast_index': forecast_index,
            'rmse': rmse,
            'mae': mae,
            'model_info': 'ARIMA(2,1,2)'
        }
    
    def lstm_forecast(self, data, target_column='Cyclone_Inlet_Gas_Temp', horizon=12, test_size=0.2):
        """LSTM forecasting"""
        if not TENSORFLOW_AVAILABLE:
            return self._fallback_forecast(data, target_column, horizon, test_size, method='linear_regression')
        
        # Prepare data
        ts_data = data[target_column].dropna().values
        
        # Scale data
        ts_scaled = self.scaler.fit_transform(ts_data.reshape(-1, 1)).flatten()
        
        # Create sequences
        def create_sequences(data, seq_length):
            X, y = [], []
            for i in range(len(data) - seq_length):
                X.append(data[i:(i + seq_length)])
                y.append(data[i + seq_length])
            return np.array(X), np.array(y)
        
        seq_length = 24  # Use 2 hours of history (24 * 5 minutes)
        X, y = create_sequences(ts_scaled, seq_length)
        
        # Train-test split
        split_point = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_point], X[split_point:]
        y_train, y_test = y[:split_point], y[split_point:]
        
        # Reshape for LSTM
        X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
        X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
        
        # Build LSTM model
        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=(seq_length, 1)),
            Dropout(0.2),
            LSTM(50, return_sequences=False),
            Dropout(0.2),
            Dense(25),
            Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mse')
        
        # Train model
        try:
            history = model.fit(X_train, y_train, 
                              batch_size=32, epochs=20, 
                              validation_split=0.1, 
                              verbose=0)
            
            # Make predictions
            predictions = model.predict(X_test[:horizon*5], verbose=0)  # Predict multiple steps
            predictions = self.scaler.inverse_transform(predictions.reshape(-1, 1)).flatten()
            
            # Get actual values
            y_test_actual = self.scaler.inverse_transform(y_test[:len(predictions)].reshape(-1, 1)).flatten()
            
            # Create forecast index
            start_idx = split_point + seq_length
            forecast_index = data.index[start_idx:start_idx + len(predictions)]
            
            # Calculate metrics
            rmse = np.sqrt(mean_squared_error(y_test_actual, predictions))
            mae = mean_absolute_error(y_test_actual, predictions)
            
            return {
                'method': 'LSTM',
                'predictions': predictions,
                'y_test': y_test_actual,
                'forecast_index': forecast_index,
                'rmse': rmse,
                'mae': mae,
                'model_info': f'LSTM layers: 50-50, sequence length: {seq_length}'
            }
            
        except Exception as e:
            return self._fallback_forecast(data, target_column, horizon, test_size, method='persistence')
    
    def prophet_forecast(self, data, target_column='Cyclone_Inlet_Gas_Temp', horizon=12, test_size=0.2):
        """Prophet forecasting"""
        if not PROPHET_AVAILABLE:
            return self._fallback_forecast(data, target_column, horizon, test_size, method='linear_trend')
        
        # Prepare data for Prophet
        df = pd.DataFrame({
            'ds': data.index,
            'y': data[target_column]
        }).dropna()
        
        # Train-test split
        split_point = int(len(df) * (1 - test_size))
        train_df = df[:split_point]
        test_df = df[split_point:]
        
        try:
            # Initialize and fit Prophet model
            model = Prophet(
                changepoint_prior_scale=0.05,
                seasonality_prior_scale=10,
                seasonality_mode='additive',
                daily_seasonality=True,
                weekly_seasonality=True,
                yearly_seasonality=False,
                interval_width=0.8
            )
            
            model.fit(train_df)
            
            # Create future dataframe
            future_periods = min(len(test_df), horizon * 10)
            future = model.make_future_dataframe(periods=future_periods, freq='5T')
            
            # Make forecast
            forecast = model.predict(future)
            
            # Extract predictions for test period
            predictions = forecast['yhat'].iloc[len(train_df):len(train_df) + future_periods].values
            actuals = test_df['y'].iloc[:future_periods].values
            forecast_index = test_df['ds'].iloc[:future_periods]
            
            # Calculate metrics
            rmse = np.sqrt(mean_squared_error(actuals, predictions))
            mae = mean_absolute_error(actuals, predictions)
            
            return {
                'method': 'Prophet',
                'predictions': predictions,
                'y_test': actuals,
                'forecast_index': forecast_index,
                'rmse': rmse,
                'mae': mae,
                'model_info': 'Prophet with daily/weekly seasonality'
            }
            
        except Exception as e:
            return self._fallback_forecast(data, target_column, horizon, test_size, method='seasonal_naive')
    
    def _fallback_forecast(self, data, target_column, horizon, test_size, method='persistence'):
        """Fallback forecasting methods when main libraries are unavailable"""
        ts_data = data[target_column].dropna()
        
        # Train-test split
        split_point = int(len(ts_data) * (1 - test_size))
        train_data = ts_data[:split_point]
        test_data = ts_data[split_point:]
        
        forecasts = []
        actuals = []
        forecast_index = []
        
        # Rolling forecast
        for i in range(0, min(len(test_data), horizon * 5), horizon):
            if i + horizon > len(test_data):
                break
            
            if method == 'persistence':
                # Naive persistence model
                forecast = [train_data.iloc[-1]] * horizon
            
            elif method == 'linear_regression':
                # Simple linear regression on recent trend
                recent_data = train_data.iloc[-48:] if len(train_data) > 48 else train_data
                X = np.arange(len(recent_data)).reshape(-1, 1)
                y = recent_data.values
                
                # Fit linear regression
                from sklearn.linear_model import LinearRegression
                lr = LinearRegression()
                lr.fit(X, y)
                
                # Predict future
                future_X = np.arange(len(recent_data), len(recent_data) + horizon).reshape(-1, 1)
                forecast = lr.predict(future_X)
            
            elif method == 'linear_trend':
                # Linear trend extrapolation
                recent_data = train_data.iloc[-24:] if len(train_data) > 24 else train_data
                trend = (recent_data.iloc[-1] - recent_data.iloc[0]) / len(recent_data)
                forecast = [train_data.iloc[-1] + trend * (j + 1) for j in range(horizon)]
            
            elif method == 'seasonal_naive':
                # Seasonal naive (use values from same time yesterday)
                seasonal_period = 288  # 24 hours * 12 intervals per hour
                if len(train_data) >= seasonal_period:
                    forecast = train_data.iloc[-seasonal_period:-seasonal_period+horizon].values
                    if len(forecast) < horizon:
                        forecast = list(forecast) + [forecast[-1]] * (horizon - len(forecast))
                else:
                    forecast = [train_data.iloc[-1]] * horizon
            
            else:  # Default to persistence
                forecast = [train_data.iloc[-1]] * horizon
            
            actual = test_data.iloc[i:i+horizon].values
            
            forecasts.extend(forecast[:len(actual)])
            actuals.extend(actual)
            forecast_index.extend(test_data.index[i:i+len(actual)])
            
            # Update training data
            train_data = pd.concat([train_data, test_data.iloc[i:i+horizon]])
        
        # Calculate metrics
        if len(forecasts) > 0 and len(actuals) > 0:
            rmse = np.sqrt(mean_squared_error(actuals, forecasts))
            mae = mean_absolute_error(actuals, forecasts)
        else:
            rmse = mae = float('inf')
        
        return {
            'method': f'Fallback_{method}',
            'predictions': forecasts,
            'y_test': actuals,
            'forecast_index': forecast_index,
            'rmse': rmse,
            'mae': mae,
            'model_info': f'Fallback method: {method}'
        }
    
    def plot_forecast(self, forecast_results, show_points=100):
        """Plot forecast results"""
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))
        
        # Main forecast plot
        predictions = forecast_results['predictions'][:show_points]
        actuals = forecast_results['y_test'][:show_points]
        forecast_index = forecast_results['forecast_index'][:show_points]
        
        axes[0].plot(forecast_index, actuals, label='Actual', linewidth=2, alpha=0.8)
        axes[0].plot(forecast_index, predictions, label='Predicted', linewidth=2, alpha=0.8)
        axes[0].set_title(f'{forecast_results["method"]} Forecast Results')
        axes[0].set_ylabel('Temperature (°C)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Error plot
        errors = np.array(actuals) - np.array(predictions)
        axes[1].plot(forecast_index, errors, color='red', alpha=0.7)
        axes[1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
        axes[1].set_title('Prediction Errors')
        axes[1].set_xlabel('Time')
        axes[1].set_ylabel('Error (Actual - Predicted)')
        axes[1].grid(True, alpha=0.3)
        
        # Add metrics text
        rmse = forecast_results['rmse']
        mae = forecast_results['mae']
        axes[0].text(0.02, 0.98, f'RMSE: {rmse:.3f}\nMAE: {mae:.3f}', 
                    transform=axes[0].transAxes, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        return fig
    
    def compare_methods(self, data, target_column='Cyclone_Inlet_Gas_Temp', horizon=12):
        """Compare multiple forecasting methods"""
        results = {}
        
        # Test ARIMA
        results['ARIMA'] = self.arima_forecast(data, target_column, horizon)
        
        # Test LSTM
        results['LSTM'] = self.lstm_forecast(data, target_column, horizon)
        
        # Test Prophet
        results['Prophet'] = self.prophet_forecast(data, target_column, horizon)
        
        # Create comparison summary
        comparison = pd.DataFrame({
            'Method': list(results.keys()),
            'RMSE': [results[method]['rmse'] for method in results.keys()],
            'MAE': [results[method]['mae'] for method in results.keys()],
            'Model Info': [results[method]['model_info'] for method in results.keys()]
        })
        
        comparison = comparison.sort_values('RMSE')
        
        return results, comparison
