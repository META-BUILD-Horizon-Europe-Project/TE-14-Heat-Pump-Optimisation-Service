"""Data preprocessing pipeline."""
import numpy as np
import pandas as pd
from typing import Tuple, Optional
from sklearn.preprocessing import StandardScaler
import pickle
from pathlib import Path

from ..utils.logger import get_logger


logger = get_logger(__name__)


class DataPreprocessor:
    """Preprocess sensor data for model training and inference."""
    
    def __init__(self, scaler_path: Optional[Path] = Path("data/models/scaler.pkl")):
        """Initialize preprocessor and attempt to load saved scaler state."""
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.is_fitted = False
        self.scaler_path = scaler_path
        
        # Auto-load fitted weights if file exists
        if self.scaler_path and Path(self.scaler_path).exists():
            self.load_from_path(self.scaler_path)

    def load_from_path(self, path: Path) -> None:
        """Load fitted scaler from pickle file."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        
        # Handle both dict format and direct scaler format
        if isinstance(data, dict):
            self.scaler = data["scaler"]
            self.feature_columns = data.get("feature_columns")
        else:
            # Direct scaler object (new format from notebook)
            self.scaler = data
            # Try to load feature columns from separate file
            feature_info_path = Path(path).parent / "feature_info.pkl"
            if feature_info_path.exists():
                with open(feature_info_path, "rb") as f:
                    feature_info = pickle.load(f)
                    self.feature_columns = feature_info.get("feature_columns")
        
        self.is_fitted = True
        logger.info("preprocessor_loaded", path=str(path))
    
    def merge_sensor_data(
        self,
        netatmo_df: pd.DataFrame,
        heatpump_df: pd.DataFrame,
        building_mapping_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Merge Netatmo and heat pump sensor data with building mapping.
        
        Args:
            netatmo_df: Netatmo sensor data
            heatpump_df: Heat pump sensor data
            building_mapping_df: Device-building mapping
        
        Returns:
            Merged DataFrame
        """
        logger.info("merging_sensor_data")
        
        # Merge Netatmo with building mapping
        netatmo_merged = netatmo_df.merge(
            building_mapping_df,
            on="netatmo_id",
            how="inner",
        )
        
        # Ensure timestamps are datetime
        netatmo_merged["timestamp"] = pd.to_datetime(netatmo_merged["timestamp"])
        heatpump_df["timestamp"] = pd.to_datetime(heatpump_df["timestamp"])
        
        # Resample to 15-minute intervals
        netatmo_merged = netatmo_merged.set_index("timestamp")
        heatpump_df = heatpump_df.set_index("timestamp")
        
        # Merge on building_id and timestamp
        merged_df = pd.merge(
            netatmo_merged,
            heatpump_df,
            left_index=True,
            right_index=True,
            how="outer",
            suffixes=("_netatmo", "_hp"),
        )
        
        merged_df = merged_df.reset_index()
        
        logger.info("sensor_data_merged", total_rows=len(merged_df))
        return merged_df
    
    def resample_to_15min(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Resample data to 15-minute intervals.
        
        Args:
            df: Input DataFrame with timestamp index
        
        Returns:
            Resampled DataFrame
        """
        logger.info("resampling_to_15min")
        
        if not isinstance(df.index, pd.DatetimeIndex):
            df = df.set_index("timestamp")
        
        # Resample with appropriate aggregation
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        resampled = df[numeric_cols].resample("15min").mean()
        
        logger.info("resampling_complete", rows=len(resampled))
        return resampled.reset_index()
    
    def handle_missing_values(
        self,
        df: pd.DataFrame,
        method: str = "interpolate",
        limit: int = 4,
    ) -> pd.DataFrame:
        """
        Handle missing values in the dataset.
        
        Args:
            df: Input DataFrame
            method: Method for handling missing values ('interpolate', 'forward_fill', 'drop')
            limit: Maximum number of consecutive NaNs to fill
        
        Returns:
            DataFrame with missing values handled
        """
        logger.info("handling_missing_values", method=method, initial_nulls=int(df.isnull().sum().sum()))
        
        if method == "interpolate":
            # Check if 'timestamp' is in the columns instead of the index
            has_timestamp_col = "timestamp" in df.columns
            
            if has_timestamp_col:
                df["timestamp"] = pd.to_datetime(df["timestamp"])
                df = df.set_index("timestamp")
            
            # Ensure the index is a DatetimeIndex before using method="time"
            if isinstance(df.index, pd.DatetimeIndex):
                df = df.interpolate(method="time", limit=limit)
            else:
                # Fallback to linear interpolation if no datetime index exists
                logger.warning("datetime_index_missing_for_time_interpolation", using_method="linear")
                df = df.interpolate(method="linear", limit=limit)
                
            # Restore timestamp column if it was originally present
            if has_timestamp_col:
                df = df.reset_index()

        elif method == "forward_fill":
            df = df.ffill(limit=limit)
        elif method == "drop":
            df = df.dropna()
        
        # Drop remaining NaNs (e.g., NaNs at the leading boundaries that couldn't be filled)
        remaining_nulls = int(df.isnull().sum().sum())
        if remaining_nulls > 0:
            logger.warning("dropping_remaining_nulls", count=remaining_nulls)
            df = df.dropna()
        
        logger.info("missing_values_handled", final_rows=len(df))
        return df
    
    def fit(self, df: pd.DataFrame, target_column: str = "hp_power_kw") -> "DataPreprocessor":
        """
        Fit the preprocessor on training data.
        
        Args:
            df: Training DataFrame
            target_column: Name of target column
        
        Returns:
            Self
        """
        logger.info("fitting_preprocessor", rows=len(df))
        
        # Identify feature columns (exclude target and metadata)
        exclude_cols = [target_column, "timestamp", "building_id", "netatmo_id", "heatpump_id"]
        self.feature_columns = [col for col in df.columns if col not in exclude_cols]
        
        # Fit scaler on features
        self.scaler.fit(df[self.feature_columns])
        self.is_fitted = True
        
        logger.info("preprocessor_fitted", feature_count=len(self.feature_columns))
        return self
    
    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Transform data using fitted preprocessor.
        
        Args:
            df: Input DataFrame
        
        Returns:
            Tuple of (features, target) as numpy arrays
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transforming")
        
        logger.info("transforming_data", rows=len(df))
        
        # Scale features
        X = self.scaler.transform(df[self.feature_columns])
        
        # Extract target if present
        y = df["hp_power_kw"].values if "hp_power_kw" in df.columns else None
        
        logger.info("data_transformed", feature_shape=X.shape)
        return X, y
    
    def fit_transform(
        self,
        df: pd.DataFrame,
        target_column: str = "hp_power_kw",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit and transform in one step.
        
        Args:
            df: Input DataFrame
            target_column: Name of target column
        
        Returns:
            Tuple of (features, target) as numpy arrays
        """
        self.fit(df, target_column)
        return self.transform(df)
    
    def save(self, path: Path) -> None:
        """
        Save fitted preprocessor to disk.
        
        Args:
            path: File path to save to
        """
        if not self.is_fitted:
            raise ValueError("Cannot save unfitted preprocessor")
        
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, "wb") as f:
            pickle.dump({
                "scaler": self.scaler,
                "feature_columns": self.feature_columns,
            }, f)
        
        logger.info("preprocessor_saved", path=str(path))
    
    @classmethod
    def load(cls, path: Path) -> "DataPreprocessor":
        """
        Load fitted preprocessor from disk.
        
        Args:
            path: File path to load from
        
        Returns:
            Loaded DataPreprocessor instance
        """
        with open(path, "rb") as f:
            data = pickle.load(f)
        
        preprocessor = cls()
        preprocessor.scaler = data["scaler"]
        preprocessor.feature_columns = data["feature_columns"]
        preprocessor.is_fitted = True
        
        logger.info("preprocessor_loaded", path=str(path))
        return preprocessor
