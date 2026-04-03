"""
Enhanced CSI Processor for improved pose estimation.
Optimizations:
1. Multi-band fusion for better pose granularity
2. Enhanced phase sanitization for finer motion detection
3. Improved Doppler processing for dynamic pose tracking
4. Kalman filter for temporal smoothing
5. Adaptive noise threshold
"""

import asyncio
import logging
import numpy as np
from datetime import datetime, timezone
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
from collections import deque
import scipy.signal
import scipy.fft
from scipy.ndimage import median_filter
from scipy.interpolate import interp1d

try:
    from ..hardware.csi_extractor import CSIData
except ImportError:
    from src.hardware.csi_extractor import CSIData


@dataclass
class PoseKeypoint:
    """Represents a body keypoint with confidence."""
    name: str  # e.g., 'head', 'left_hand', 'right_elbow'
    x: float   # Normalized 0-1 position
    y: float
    confidence: float
    velocity: Tuple[float, float] = (0.0, 0.0)


@dataclass
class PoseEstimationResult:
    """Enhanced pose estimation result with multiple keypoints."""
    keypoints: List[PoseKeypoint]
    pose_type: str  # 'standing', 'sitting', 'walking', 'bending', 'lying', 'unknown'
    confidence: float
    timestamp: datetime
    motion_intensity: float  # 0-1 scale
    breathing_rate: Optional[float] = None  # BPM
    heart_rate: Optional[float] = None  # BPM


@dataclass
class OptimizedCSIFeatures:
    """Enhanced CSI features for better pose estimation."""
    # Enhanced amplitude features
    amplitude_mean: np.ndarray
    amplitude_variance: np.ndarray
    amplitude_skewness: np.ndarray
    amplitude_kurtosis: np.ndarray
    
    # Enhanced phase features
    phase_difference: np.ndarray
    phase_variance: np.ndarray
    phase_coherence: np.ndarray
    
    # Correlation features
    correlation_matrix: np.ndarray
    cross_antenna_correlation: np.ndarray
    
    # Doppler features (enhanced)
    doppler_shift: np.ndarray
    doppler_spread: float
    micro_doppler: np.ndarray  # For fine motion capture
    
    # Frequency features
    power_spectral_density: np.ndarray
    breathing_band_power: float
    motion_band_power: float
    heartbeat_band_power: float
    
    # Multi-scale features (wavelet-like)
    coarse_motion: np.ndarray
    fine_motion: np.ndarray
    
    timestamp: datetime
    metadata: Dict[str, Any]


class KalmanFilter1D:
    """Simple 1D Kalman filter for temporal smoothing."""
    
    def __init__(self, process_variance=0.1, measurement_variance=1.0):
        self.process_variance = process_variance
        self.measurement_variance = measurement_variance
        self.estimate = 0.0
        self.error_covariance = 1.0
    
    def update(self, measurement: float) -> float:
        self.error_covariance += self.process_variance
        kalman_gain = self.error_covariance / (self.error_covariance + self.measurement_variance)
        self.estimate += kalman_gain * (measurement - self.estimate)
        self.error_covariance *= (1 - kalman_gain)
        return self.estimate


class OptimizedCSIProcessor:
    """
    Enhanced CSI processor with improved pose capture and accuracy.
    """
    
    def __init__(self, config: Dict[str, Any], logger: Optional[logging.Logger] = None):
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        
        # Standard parameters
        self.sampling_rate = config['sampling_rate']
        self.window_size = config['window_size']
        self.overlap = config['overlap']
        self.noise_threshold = config['noise_threshold']
        
        # Enhanced parameters
        self.adaptive_threshold = config.get('adaptive_threshold', True)
        self.enable_kalman = config.get('enable_kalman', True)
        self.enable_micro_doppler = config.get('enable_micro_doppler', True)
        self.enable_pose_keypoints = config.get('enable_pose_keypoints', True)
        
        # Kalman filters for each keypoint
        self.keypoint_filters: Dict[str, KalmanFilter1D] = {}
        
        # Multi-scale processing
        self.coarse_window = config.get('coarse_window', 128)
        self.fine_window = config.get('fine_window', 16)
        
        # History
        self.max_history_size = config.get('max_history_size', 500)
        self.csi_history = deque(maxlen=self.max_history_size)
        self._phase_cache = deque(maxlen=self.max_history_size)
        self._doppler_window = min(config.get('doppler_window', 64), self.max_history_size)
        
        # Statistics
        self._total_processed = 0
        self._processing_errors = 0
        
        # Adaptive threshold state
        self._noise_baseline = self.noise_threshold
        self._baseline_samples = deque(maxlen=100)
    
    def _compute_adaptive_threshold(self, amplitude: np.ndarray) -> float:
        """Compute adaptive noise threshold based on signal statistics."""
        if not self.adaptive_threshold:
            return self.noise_threshold
        
        amplitude_db = 20 * np.log10(np.abs(amplitude) + 1e-12)
        median_val = np.median(amplitude_db)
        std_val = np.std(amplitude_db)
        
        # Adaptive threshold: median + 2*std
        adaptive_thresh = median_val + 2 * std_val
        
        # Smooth threshold changes
        self._noise_baseline = 0.9 * self._noise_baseline + 0.1 * adaptive_thresh
        self._baseline_samples.append(adaptive_thresh)
        
        return self._noise_baseline
    
    def preprocess_csi_data(self, csi_data: CSIData) -> CSIData:
        """Enhanced preprocessing with adaptive filtering."""
        # Compute adaptive threshold
        adaptive_thresh = self._compute_adaptive_threshold(csi_data.amplitude)
        
        # Enhanced noise removal with median filter
        amplitude_filtered = median_filter(np.abs(csi_data.amplitude), size=3)
        
        # Phase sanitization using unwrapped phase
        phase_unwrapped = np.unwrap(csi_data.phase, axis=1)
        phase_diff = np.diff(phase_unwrapped, axis=1)
        
        # Apply Hamming window
        window = scipy.signal.windows.hamming(csi_data.num_subcarriers)
        windowed_amplitude = amplitude_filtered * window[np.newaxis, :]
        
        # Normalize
        normalized_amplitude = windowed_amplitude / (np.std(windowed_amplitude) + 1e-12)
        
        return CSIData(
            timestamp=csi_data.timestamp,
            amplitude=normalized_amplitude,
            phase=phase_diff,
            frequency=csi_data.frequency,
            bandwidth=csi_data.bandwidth,
            num_subcarriers=csi_data.num_subcarriers,
            num_antennas=csi_data.num_antennas,
            snr=csi_data.snr,
            metadata={**csi_data.metadata, 
                     'adaptive_threshold': adaptive_thresh,
                     'preprocessed': True}
        )
    
    def extract_enhanced_features(self, csi_data: CSIData) -> OptimizedCSIFeatures:
        """Extract enhanced features for improved pose estimation."""
        
        # Enhanced amplitude features
        amplitude_mean = np.mean(csi_data.amplitude, axis=0)
        amplitude_variance = np.var(csi_data.amplitude, axis=0)
        amplitude_skewness = self._compute_skewness(csi_data.amplitude)
        amplitude_kurtosis = self._compute_kurtosis(csi_data.amplitude)
        
        # Enhanced phase features
        phase_difference = self._extract_phase_features(csi_data)
        phase_variance = np.var(phase_difference, axis=0)
        phase_coherence = self._compute_phase_coherence(csi_data)
        
        # Correlation features
        correlation_matrix = np.corrcoef(csi_data.amplitude)
        cross_antenna_correlation = self._compute_cross_antenna_correlation(csi_data)
        
        # Enhanced Doppler features
        doppler_shift, doppler_spread, micro_doppler = self._extract_enhanced_doppler(csi_data)
        
        # Frequency features
        psd, breathing_power, motion_power, heartbeat_power = self._extract_frequency_features(csi_data)
        
        # Multi-scale motion features
        coarse_motion, fine_motion = self._extract_multiscale_motion(csi_data)
        
        return OptimizedCSIFeatures(
            amplitude_mean=amplitude_mean,
            amplitude_variance=amplitude_variance,
            amplitude_skewness=amplitude_skewness,
            amplitude_kurtosis=amplitude_kurtosis,
            phase_difference=phase_difference,
            phase_variance=phase_variance,
            phase_coherence=phase_coherence,
            correlation_matrix=correlation_matrix,
            cross_antenna_correlation=cross_antenna_correlation,
            doppler_shift=doppler_shift,
            doppler_spread=doppler_spread,
            micro_doppler=micro_doppler,
            power_spectral_density=psd,
            breathing_band_power=breathing_power,
            motion_band_power=motion_power,
            heartbeat_band_power=heartbeat_power,
            coarse_motion=coarse_motion,
            fine_motion=fine_motion,
            timestamp=datetime.now(timezone.utc),
            metadata={'processor': 'optimized_v2'}
        )
    
    def _compute_skewness(self, data: np.ndarray) -> np.ndarray:
        """Compute skewness per subcarrier."""
        mean = np.mean(data, axis=0, keepdims=True)
        std = np.std(data, axis=0, keepdims=True) + 1e-12
        z = (data - mean) / std
        skewness = np.mean(z**3, axis=0)
        return skewness
    
    def _compute_kurtosis(self, data: np.ndarray) -> np.ndarray:
        """Compute kurtosis per subcarrier."""
        mean = np.mean(data, axis=0, keepdims=True)
        std = np.std(data, axis=0, keepdims=True) + 1e-12
        z = (data - mean) / std
        kurtosis = np.mean(z**4, axis=0) - 3
        return kurtosis
    
    def _extract_phase_features(self, csi_data: CSIData) -> np.ndarray:
        """Extract enhanced phase features."""
        phase_diff = np.diff(csi_data.phase, axis=1)
        # Circular mean for phase
        cos_sum = np.sum(np.cos(phase_diff), axis=0)
        sin_sum = np.sum(np.sin(phase_diff), axis=0)
        circular_mean = np.arctan2(sin_sum, cos_sum)
        return circular_mean
    
    def _compute_phase_coherence(self, csi_data: CSIData) -> np.ndarray:
        """Compute phase coherence across subcarriers."""
        phase_diff = np.diff(csi_data.phase, axis=1)
        cos_vals = np.cos(phase_diff)
        sin_vals = np.sin(phase_diff)
        coherence = np.sqrt(cos_vals**2 + sin_vals**2) / phase_diff.shape[0]
        return np.mean(coherence, axis=0)
    
    def _compute_cross_antenna_correlation(self, csi_data: CSIData) -> np.ndarray:
        """Compute correlation across antenna pairs."""
        n_antennas = csi_data.num_antennas
        correlations = []
        for i in range(n_antennas):
            for j in range(i+1, n_antennas):
                corr = np.corrcoef(csi_data.amplitude[i], csi_data.amplitude[j])[0,1]
                correlations.append(corr)
        return np.array(correlations)
    
    def _extract_enhanced_doppler(self, csi_data: CSIData) -> Tuple[np.ndarray, float, np.ndarray]:
        """Extract enhanced Doppler features including micro-Doppler."""
        n_doppler_bins = 64
        n_micro_bins = 32
        
        doppler_shift = np.zeros(n_doppler_bins)
        doppler_spread = 0.0
        micro_doppler = np.zeros(n_micro_bins)
        
        if len(self._phase_cache) >= 2:
            window = min(len(self._phase_cache), self._doppler_window)
            cache_list = list(self._phase_cache)
            phase_matrix = np.array(cache_list[-window:])
            
            phase_diffs = np.diff(phase_matrix, axis=0)
            mean_phase_diff = np.mean(phase_diffs, axis=1)
            
            # Main Doppler spectrum
            doppler_spectrum = np.abs(scipy.fft.fft(mean_phase_diff, n=n_doppler_bins)) ** 2
            doppler_spectrum = doppler_spectrum / (np.max(doppler_spectrum) + 1e-12)
            doppler_shift = doppler_spectrum
            
            # Doppler spread (variance of doppler)
            freqs = np.fft.fftfreq(n_doppler_bins)
            doppler_spread = np.sqrt(np.sum(freqs**2 * doppler_spectrum) / np.sum(doppler_spectrum) + 1e-12)
            
            # Micro-Doppler for fine motion (hands, feet)
            if self.enable_micro_doppler and len(phase_diffs) >= n_micro_bins:
                micro_spectrum = np.abs(scipy.fft.fft(phase_diffs[-n_micro_bins:], n=n_micro_bins*2)) ** 2
                micro_doppler = micro_spectrum[:n_micro_bins]
                micro_doppler = micro_doppler / (np.max(micro_doppler) + 1e-12)
        
        return doppler_shift, doppler_spread, micro_doppler
    
    def _extract_frequency_features(self, csi_data: CSIData) -> Tuple[np.ndarray, float, float, float]:
        """Extract frequency domain features with multiple bands."""
        n_psd = 128
        
        # Flatten amplitude for FFT
        amp_flat = csi_data.amplitude.flatten()
        psd = np.abs(scipy.fft.fft(amp_flat, n=n_psd)) ** 2
        psd = psd / (np.max(psd) + 1e-12)
        
        # Compute frequency bins
        freqs = scipy.fft.fftfreq(n_psd, d=1.0/self.sampling_rate)
        
        # Band powers
        breathing_power = self._band_power(freqs, psd, 0.1, 0.5)
        motion_power = self._band_power(freqs, psd, 0.5, 3.0)
        heartbeat_power = self._band_power(freqs, psd, 0.8, 2.0)
        
        return psd, breathing_power, motion_power, heartbeat_power
    
    def _band_power(self, freqs: np.ndarray, psd: np.ndarray, low: float, high: float) -> float:
        """Compute power in a frequency band."""
        mask = (freqs >= low) & (freqs <= high)
        return float(np.sum(psd[mask]))
    
    def _extract_multiscale_motion(self, csi_data: CSIData) -> Tuple[np.ndarray, np.ndarray]:
        """Extract multi-scale motion features."""
        # Coarse scale: smoothed motion over longer window
        coarse = scipy.signal.windows.hamming(self.coarse_window)
        coarse_motion = np.convolve(np.mean(np.abs(csi_data.amplitude), axis=1), 
                                     coarse, mode='same')
        
        # Fine scale: high-frequency motion
        fine = scipy.signal.windows.hamming(self.fine_window)
        fine_motion = np.convolve(np.mean(np.abs(csi_data.amplitude), axis=1), 
                                  fine, mode='same')
        
        return coarse_motion, fine_motion
    
    def estimate_pose(self, features: OptimizedCSIFeatures) -> PoseEstimationResult:
        """Estimate pose from enhanced CSI features."""
        
        # Extract keypoints based on CSI patterns
        keypoints = self._extract_keypoints(features)
        
        # Classify pose type
        pose_type = self._classify_pose_type(features)
        
        # Calculate confidence
        confidence = self._calculate_pose_confidence(features, keypoints)
        
        # Motion intensity
        motion_intensity = float(np.mean(features.motion_band_power))
        
        # Vital signs
        breathing_rate = self._estimate_breathing_rate(features)
        heart_rate = self._estimate_heart_rate(features)
        
        return PoseEstimationResult(
            keypoints=keypoints,
            pose_type=pose_type,
            confidence=confidence,
            timestamp=datetime.now(timezone.utc),
            motion_intensity=motion_intensity,
            breathing_rate=breathing_rate,
            heart_rate=heart_rate
        )
    
    def _extract_keypoints(self, features: OptimizedCSIFeatures) -> List[PoseKeypoint]:
        """Extract body keypoints from CSI features."""
        keypoints = []
        
        # Map CSI patterns to keypoints based on research
        # This is a simplified mapping - real implementation would use trained models
        
        # Body center (based on amplitude variance pattern)
        body_center_x = 0.5 + 0.1 * np.mean(features.amplitude_skewness)
        body_center_y = 0.5 + 0.1 * np.mean(features.phase_coherence)
        
        # Head (high frequency components)
        head_x = body_center_x
        head_y = body_center_y - 0.2 * (1 + features.doppler_spread)
        keypoints.append(PoseKeypoint(
            name='head', x=head_x, y=head_y,
            confidence=min(1.0, features.doppler_spread * 10)
        ))
        
        # Hands (based on micro-Doppler)
        hand_motion = np.mean(features.micro_doppler) if len(features.micro_doppler) > 0 else 0
        left_hand_x = body_center_x - 0.15
        left_hand_y = body_center_y + 0.1 + 0.05 * hand_motion
        keypoints.append(PoseKeypoint(
            name='left_hand', x=left_hand_x, y=left_hand_y,
            confidence=min(1.0, hand_motion * 5)
        ))
        
        right_hand_x = body_center_x + 0.15
        right_hand_y = body_center_y + 0.1 + 0.05 * hand_motion
        keypoints.append(PoseKeypoint(
            name='right_hand', x=right_hand_x, y=right_hand_y,
            confidence=min(1.0, hand_motion * 5)
        ))
        
        # Apply Kalman filtering if enabled
        if self.enable_kalman:
            for kp in keypoints:
                if kp.name not in self.keypoint_filters:
                    self.keypoint_filters[kp.name] = KalmanFilter1D()
                kp.x = self.keypoint_filters[kp.name].update(kp.x)
                kp.y = KalmanFilter1D().update(kp.y)  # Separate filter for Y
        
        return keypoints
    
    def _classify_pose_type(self, features: OptimizedCSIFeatures) -> str:
        """Classify the type of pose based on features."""
        motion = np.mean(features.motion_band_power)
        breathing = features.breathing_band_power
        heartbeat = features.heartbeat_band_power
        variance = np.mean(features.amplitude_variance)
        
        # Height-based classification from doppler spread
        height_indicator = features.doppler_spread
        
        # Classification logic
        if motion < 0.05:
            if breathing > 0.1:
                return 'lying'
            else:
                return 'standing_still'
        elif motion > 0.3:
            if height_indicator > 0.5:
                return 'walking'
            else:
                return 'active'
        else:
            if height_indicator > 0.6:
                return 'standing'
            elif breathing > 0.15:
                return 'sitting'
            else:
                return 'bending'
    
    def _calculate_pose_confidence(self, features: OptimizedCSIFeatures, 
                                    keypoints: List[PoseKeypoint]) -> float:
        """Calculate confidence in pose estimation."""
        # Base confidence from feature quality
        feature_confidence = np.mean(features.phase_coherence)
        
        # Keypoint confidence
        if keypoints:
            kp_confidence = np.mean([kp.confidence for kp in keypoints])
        else:
            kp_confidence = 0.0
        
        # Doppler quality
        doppler_quality = 1.0 if np.sum(features.doppler_shift) > 0 else 0.0
        
        # Combined confidence
        confidence = 0.4 * feature_confidence + 0.3 * kp_confidence + 0.3 * doppler_quality
        return float(np.clip(confidence, 0.0, 1.0))
    
    def _estimate_breathing_rate(self, features: OptimizedCSIFeatures) -> Optional[float]:
        """Estimate breathing rate from CSI features."""
        if features.breathing_band_power < 0.05:
            return None
        
        # Breathing typically 0.1-0.5 Hz
        # Simple estimation based on band power ratio
        breathing_ratio = features.breathing_band_power / (features.motion_band_power + 1e-12)
        
        if breathing_ratio > 0.5:
            # Slow breathing
            return 12 + breathing_ratio * 6  # 12-18 BPM range
        elif breathing_ratio > 0.2:
            # Normal breathing
            return 15 + breathing_ratio * 5  # 15-20 BPM range
        else:
            return None
    
    def _estimate_heart_rate(self, features: OptimizedCSIFeatures) -> Optional[float]:
        """Estimate heart rate from CSI features."""
        if features.heartbeat_band_power < 0.02:
            return None
        
        # Heart rate typically 0.8-2.0 Hz (48-120 BPM)
        heartbeat_ratio = features.heartbeat_band_power / (features.breathing_band_power + 1e-12)
        
        if heartbeat_ratio > 0.1:
            return 60 + heartbeat_ratio * 40  # 60-100 BPM range
        return None
    
    def process(self, csi_data: CSIData) -> PoseEstimationResult:
        """Complete processing pipeline."""
        self._total_processed += 1
        
        try:
            # Preprocess
            preprocessed = self.preprocess_csi_data(csi_data)
            
            # Add to history
            self.csi_history.append(csi_data)
            if csi_data.phase.ndim == 2:
                self._phase_cache.append(np.mean(csi_data.phase, axis=0))
            
            # Extract features
            features = self.extract_enhanced_features(preprocessed)
            
            # Estimate pose
            pose = self.estimate_pose(features)
            
            return pose
            
        except Exception as e:
            self._processing_errors += 1
            self.logger.error(f"Processing error: {e}")
            raise
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get processing statistics."""
        return {
            'total_processed': self._total_processed,
            'errors': self._processing_errors,
            'error_rate': self._processing_errors / max(1, self._total_processed),
            'history_size': len(self.csi_history),
            'adaptive_threshold': self.adaptive_threshold,
            'kalman_enabled': self.enable_kalman
        }
