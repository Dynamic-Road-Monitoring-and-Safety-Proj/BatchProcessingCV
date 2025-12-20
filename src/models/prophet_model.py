"""
Facebook Prophet model for time-series classification.
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path as _Path
from typing import List, Dict, Any, Optional
from prophet import Prophet

_project_root = str(_Path(__file__).parent.parent.parent.resolve())
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.config.processing_config import ProcessingConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ProphetModel:
    """Handles time-series analysis and classification using Facebook Prophet."""
    
    def __init__(self, config: ProcessingConfig):
        """
        Initialize ProphetModel.
        
        Args:
            config: Processing configuration
        """
        self.config = config
        self.threshold_severe = config.prophet_damage_threshold_severe
        self.threshold_moderate = config.prophet_damage_threshold_moderate
        self.changepoint_prior_scale = config.prophet_changepoint_prior_scale
        self.seasonality_prior_scale = config.prophet_seasonality_prior_scale
        logger.info("ProphetModel initialized")
    
    def classify_damage(
        self,
        historical_data: List[Dict[str, Any]],
        current_damage_area: float
    ) -> str:
        """
        Classify damage level using Prophet time-series analysis.
        
        Args:
            historical_data: List of historical damage measurements
            current_damage_area: Current damage area percentage
        
        Returns:
            Classification: "severe", "moderate", or "good"
        """
        try:
            # If not enough historical data, use simple threshold classification
            if len(historical_data) < 5:
                return self._simple_classification(current_damage_area)
            
            # Prepare data for Prophet
            df = self._prepare_prophet_data(historical_data)
            
            if df is None or len(df) < 2:
                return self._simple_classification(current_damage_area)
            
            # Train Prophet model
            model = Prophet(
                changepoint_prior_scale=self.changepoint_prior_scale,
                seasonality_prior_scale=self.seasonality_prior_scale,
                daily_seasonality=False,
                weekly_seasonality=False,
                yearly_seasonality=False
            )
            
            model.fit(df)
            
            # Make forecast for current period
            future = model.make_future_dataframe(periods=1)
            forecast = model.predict(future)
            
            # Get trend and forecast value
            trend = forecast['trend'].iloc[-1]
            predicted = forecast['yhat'].iloc[-1]
            
            # Analyze trend
            if len(forecast) >= 2:
                trend_change = forecast['trend'].iloc[-1] - forecast['trend'].iloc[-2]
                is_worsening = trend_change > 0  # Positive trend = worsening damage
            else:
                is_worsening = False
            
            # Classify based on current value and trend
            classification = self._classify_with_trend(
                current_damage_area,
                predicted,
                is_worsening
            )
            
            logger.debug(f"Prophet classification: {classification} "
                        f"(current: {current_damage_area:.2f}%, predicted: {predicted:.2f}%, "
                        f"worsening: {is_worsening})")
            
            return classification
            
        except Exception as e:
            logger.error(f"Error in Prophet classification: {e}")
            return self._simple_classification(current_damage_area)
    
    def _prepare_prophet_data(self, historical_data: List[Dict[str, Any]]) -> Optional[pd.DataFrame]:
        """
        Prepare data for Prophet model.
        
        Args:
            historical_data: List of historical measurements
            
        Returns:
            DataFrame with 'ds' and 'y' columns for Prophet
        """
        try:
            data = []
            
            for entry in historical_data:
                timestamp = entry.get('timestamp')
                damage_area = entry.get('road_damage_area_avg', 0)
                
                if timestamp and damage_area is not None:
                    data.append({
                        'ds': pd.to_datetime(timestamp),
                        'y': float(damage_area)
                    })
            
            if not data:
                return None
            
            df = pd.DataFrame(data)
            df = df.sort_values('ds')
            
            # Remove duplicates
            df = df.drop_duplicates(subset=['ds'])
            
            return df
            
        except Exception as e:
            logger.error(f"Error preparing Prophet data: {e}")
            return None
    
    def _simple_classification(self, damage_area: float) -> str:
        """
        Simple threshold-based classification.
        
        Args:
            damage_area: Damage area percentage
            
        Returns:
            Classification: "severe", "moderate", or "good"
        """
        if damage_area >= self.threshold_severe:
            return "severe"
        elif damage_area >= self.threshold_moderate:
            return "moderate"
        else:
            return "good"
    
    def _classify_with_trend(
        self,
        current_value: float,
        predicted_value: float,
        is_worsening: bool
    ) -> str:
        """
        Classify damage considering trend.
        
        Args:
            current_value: Current damage area
            predicted_value: Predicted damage area
            is_worsening: Whether trend is worsening
            
        Returns:
            Classification: "severe", "moderate", or "good"
        """
        # Use average of current and predicted for classification
        avg_value = (current_value + predicted_value) / 2
        
        # Base classification
        if avg_value >= self.threshold_severe:
            classification = "severe"
        elif avg_value >= self.threshold_moderate:
            classification = "moderate"
        else:
            classification = "good"
        
        # Adjust for worsening trend
        if is_worsening:
            if classification == "good" and avg_value >= self.threshold_moderate * 0.8:
                classification = "moderate"
            elif classification == "moderate" and avg_value >= self.threshold_severe * 0.8:
                classification = "severe"
        
        return classification
    
    def analyze_time_series(
        self,
        historical_data: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Perform detailed time-series analysis.
        
        Args:
            historical_data: List of historical measurements
            
        Returns:
            Dictionary with analysis results
        """
        try:
            df = self._prepare_prophet_data(historical_data)
            
            if df is None or len(df) < 2:
                return {
                    'has_data': False,
                    'error': 'Insufficient data for analysis'
                }
            
            # Train Prophet model
            model = Prophet(
                changepoint_prior_scale=self.changepoint_prior_scale,
                seasonality_prior_scale=self.seasonality_prior_scale
            )
            
            model.fit(df)
            
            # Make forecast
            future = model.make_future_dataframe(periods=7)  # Forecast 7 periods ahead
            forecast = model.predict(future)
            
            # Extract insights
            analysis = {
                'has_data': True,
                'current_value': float(df['y'].iloc[-1]),
                'predicted_value': float(forecast['yhat'].iloc[-1]),
                'trend': float(forecast['trend'].iloc[-1]),
                'trend_change': float(forecast['trend'].iloc[-1] - forecast['trend'].iloc[0]),
                'upper_bound': float(forecast['yhat_upper'].iloc[-1]),
                'lower_bound': float(forecast['yhat_lower'].iloc[-1]),
                'is_worsening': forecast['trend'].iloc[-1] > forecast['trend'].iloc[-2]
            }
            
            return analysis
            
        except Exception as e:
            logger.error(f"Error in time-series analysis: {e}")
            return {
                'has_data': False,
                'error': str(e)
            }
    
    def detect_anomalies(
        self,
        historical_data: List[Dict[str, Any]],
        current_value: float
    ) -> bool:
        """
        Detect if current value is anomalous compared to historical pattern.
        
        Args:
            historical_data: List of historical measurements
            current_value: Current measurement value
            
        Returns:
            True if anomalous
        """
        try:
            df = self._prepare_prophet_data(historical_data)
            
            if df is None or len(df) < 3:
                return False
            
            # Calculate statistics
            mean = df['y'].mean()
            std = df['y'].std()
            
            # Check if current value is beyond 2 standard deviations
            z_score = abs((current_value - mean) / std) if std > 0 else 0
            is_anomaly = z_score > 2
            
            logger.debug(f"Anomaly detection: value={current_value:.2f}, "
                        f"mean={mean:.2f}, std={std:.2f}, z_score={z_score:.2f}, "
                        f"anomaly={is_anomaly}")
            
            return is_anomaly
            
        except Exception as e:
            logger.error(f"Error in anomaly detection: {e}")
            return False
