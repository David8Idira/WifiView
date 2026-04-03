"""
Enhanced Feature Extractor for improved pose capture.
Optimizations:
1. Multi-band frequency analysis for better pose classification
2. Wavelet-like multi-scale analysis
3. Enhanced CUSUM for subtle motion detection
4. Pose-specific feature extraction
5. Cross-receiver fusion support
"""

from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
import numpy as np
from numpy.typing import NDArray
from scipy import fft as scipy_fft
from scipy import stats as scipy_stats
from scipy.signal import hilbert
from scipy.interpolate import interp1d

from v1.src.sensing.rssi_collector import WifiSample

logger = logging.getLogger(__name__)


# Pose types for classification
POSE_TYPES = [
    'standing', 'standing_still', 'sitting', 'sitting_still',
    'walking', 'running', 'bending', 'lying', 'lying_still',
    'falling', 'unknown'
]


@dataclass
class EnhancedRssiFeatures:
    """Enhanced RSSI features for better pose estimation."""
    
    # Time-domain features
    mean: float = 0.0
    variance: float = 0.0
    std: float = 0.0
    skewness: float = 0.0
    kurtosis: float = 0.0
    range_val: float = 0.0
    iqr: float = 0.0
    
    # Enhanced frequency-domain features
    dominant_freq_hz: float = 0.0
    breathing_band_power: float = 0.0   # 0.1-0.5 Hz
    motion_band_power: float = 0.0     # 0.5-3.0 Hz
    heartbeat_band_power: float = 0.0  # 0.8-2.0 Hz
    limb_band_power: float = 0.0       # 3.0-8.0 Hz (hands, feet)
    total_spectral_power: float = 0.0
    
    # Wavelet-like multi-scale features
    coarse_energy: float = 0.0    # Slow variations (body position)
    medium_energy: float = 0.0   # Medium variations (breathing)
    fine_energy: float = 0.0     # Fast variations (limb movement)
    
    # Phase features (from analytic signal)
    instantaneous_phase: float = 0.0
    phase_velocity: float = 0.0
    
    # Statistical features
    entropy: float = 0.0
    crest_factor: float = 0.0    # Peak-to-RMS ratio
    
    # Change detection
    change_points: List[int] = field(default_factory=list)
    n_change_points: int = 0
    
    # Velocity features
    velocity_estimate: float = 0.0
    acceleration_estimate: float = 0.0
    
    # Metadata
    n_samples: int = 0
    duration_seconds: float = 0.0
    sample_rate_hz: float = 0.0


class EnhancedRssiFeatureExtractor:
    """
    Enhanced feature extractor with improved pose detection.
    """
    
    def __init__(
        self,
        window_seconds: float = 30.0,
        cusum_threshold: float = 3.0,
        cusum_drift: float = 0.5,
        enable_wavelet: bool = True,
        enable_hilbert: bool = True,
    ) -> None:
        self._window_seconds = window_seconds
        self._cusum_threshold = cusum_threshold
        self._cusum_drift = cusum_drift
        self._enable_wavelet = enable_wavelet
        self._enable_hilbert = enable_hilbert
        
        # Previous values for velocity calculation
        self._prev_mean: Optional[float] = None
        self._prev_velocity: Optional[float] = None
    
    def extract(self, samples: List[WifiSample]) -> EnhancedRssiFeatures:
        """Extract enhanced features from WiFi samples."""
        if len(samples) < 4:
            logger.warning(f"Not enough samples: {len(samples)} < 4")
            return EnhancedRssiFeatures(n_samples=len(samples))
        
        samples = self._trim_to_window(samples)
        if len(samples) < 4:
            return EnhancedRssiFeatures(n_samples=len(samples))
        
        rssi = np.array([s.rssi_dbm for s in samples], dtype=np.float64)
        timestamps = np.array([s.timestamp for s in samples], dtype=np.float64)
        
        dt = np.diff(timestamps)
        sample_rate = 1.0 / np.mean(dt) if len(dt) > 0 and np.mean(dt) > 0 else 10.0
        duration = timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 0.0
        
        features = EnhancedRssiFeatures(
            n_samples=len(rssi),
            duration_seconds=float(duration),
            sample_rate_hz=float(sample_rate),
        )
        
        self._compute_time_domain(rssi, features)
        self._compute_frequency_domain(rssi, sample_rate, features)
        self._compute_multiscale_features(rssi, sample_rate, features)
        
        if self._enable_hilbert:
            self._compute_hilbert_features(rssi, features)
        
        self._compute_change_points(rssi, features)
        self._compute_velocity_features(rssi, features)
        
        return features
    
    def _trim_to_window(self, samples: List[WifiSample]) -> List[WifiSample]:
        """Keep only samples within the most recent window."""
        if not samples:
            return samples
        latest_ts = samples[-1].timestamp
        cutoff = latest_ts - self._window_seconds
        return [s for s in samples if s.timestamp >= cutoff]
    
    def _compute_time_domain(self, rssi: NDArray[np.float64], features: EnhancedRssiFeatures) -> None:
        """Compute enhanced time-domain statistics."""
        features.mean = float(np.mean(rssi))
        features.variance = float(np.var(rssi, ddof=1)) if len(rssi) > 1 else 0.0
        features.std = float(np.std(rssi, ddof=1)) if len(rssi) > 1 else 0.0
        features.range_val = float(np.ptp(rssi))
        
        if features.std < 1e-12:
            features.skewness = 0.0
            features.kurtosis = 0.0
        else:
            if len(rssi) > 2:
                features.skewness = float(scipy_stats.skew(rssi, bias=False))
            if len(rssi) > 3:
                features.kurtosis = float(scipy_stats.kurtosis(rssi, bias=False))
        
        q75, q25 = np.percentile(rssi, [75, 25])
        features.iqr = float(q75 - q25)
        
        # Entropy
        hist, _ = np.histogram(rssi, bins=min(50, len(rssi)//4), density=True)
        hist = hist[hist > 0]
        features.entropy = float(-np.sum(hist * np.log2(hist + 1e-12)))
        
        # Crest factor
        rms = np.sqrt(np.mean(rssi**2))
        peak = np.max(np.abs(rssi))
        features.crest_factor = float(peak / (rms + 1e-12))
    
    def _compute_frequency_domain(
        self,
        rssi: NDArray[np.float64],
        sample_rate: float,
        features: EnhancedRssiFeatures
    ) -> None:
        """Compute enhanced frequency-domain features with pose-relevant bands."""
        n = len(rssi)
        if n < 4:
            return
        
        signal = rssi - np.mean(rssi)
        window = np.hanning(n)
        windowed = signal * window
        
        fft_vals = scipy_fft.rfft(windowed)
        freqs = scipy_fft.rfftfreq(n, d=1.0 / sample_rate)
        
        psd = (np.abs(fft_vals) ** 2) / n
        
        if len(freqs) > 1:
            freqs_no_dc = freqs[1:]
            psd_no_dc = psd[1:]
        else:
            return
        
        features.total_spectral_power = float(np.sum(psd_no_dc))
        
        # Dominant frequency
        if len(psd_no_dc) > 0:
            peak_idx = int(np.argmax(psd_no_dc))
            features.dominant_freq_hz = float(freqs_no_dc[peak_idx])
        
        # Enhanced band powers for pose detection
        features.breathing_band_power = float(_band_power(freqs_no_dc, psd_no_dc, 0.1, 0.5))
        features.motion_band_power = float(_band_power(freqs_no_dc, psd_no_dc, 0.5, 3.0))
        features.heartbeat_band_power = float(_band_power(freqs_no_dc, psd_no_dc, 0.8, 2.0))
        features.limb_band_power = float(_band_power(freqs_no_dc, psd_no_dc, 3.0, 8.0))
    
    def _compute_multiscale_features(
        self,
        rssi: NDArray[np.float64],
        sample_rate: float,
        features: EnhancedRssiFeatures
    ) -> None:
        """
        Compute wavelet-like multi-scale energy features.
        Uses simple box filter approximations of wavelet decomposition.
        """
        n = len(rssi)
        
        # Coarse scale (low-pass equivalent) - body position
        coarse = np.convolve(rssi, np.ones(8)/8, mode='same')
        features.coarse_energy = float(np.var(coarse))
        
        # Medium scale (band-pass equivalent) - breathing
        medium = np.convolve(rssi, np.ones(3)/3, mode='same') - coarse
        features.medium_energy = float(np.var(medium))
        
        # Fine scale (high-pass equivalent) - limb movement
        fine = rssi - coarse
        features.fine_energy = float(np.var(fine))
    
    def _compute_hilbert_features(self, rssi: NDArray[np.float64], features: EnhancedRssiFeatures) -> None:
        """Compute Hilbert transform for instantaneous phase features."""
        try:
            analytic_signal = hilbert(rssi)
            instantaneous_phase = np.angle(analytic_signal)
            
            # Unwrap phase
            phase_unwrapped = np.unwrap(instantaneous_phase)
            
            features.instantaneous_phase = float(np.mean(instantaneous_phase))
            features.phase_velocity = float(np.mean(np.diff(phase_unwrapped)))
        except Exception:
            # Hilbert transform can fail for short signals
            pass
    
    def _compute_change_points(self, rssi: NDArray[np.float64], features: EnhancedRssiFeatures) -> None:
        """Enhanced change-point detection with adaptive thresholds."""
        if len(rssi) < 4:
            return
        
        mean_val = np.mean(rssi)
        std_val = np.std(rssi, ddof=1)
        if std_val < 1e-12:
            features.change_points = []
            features.n_change_points = 0
            return
        
        threshold = self._cusum_threshold * std_val
        drift = self._cusum_drift * std_val
        
        change_points = enhanced_cusum_detect(rssi, mean_val, threshold, drift)
        features.change_points = change_points
        features.n_change_points = len(change_points)
    
    def _compute_velocity_features(self, rssi: NDArray[np.float64], features: EnhancedRssiFeatures) -> None:
        """Compute velocity and acceleration estimates from RSSI changes."""
        current_mean = float(np.mean(rssi))
        
        if self._prev_mean is not None:
            dt = 1.0 / features.sample_rate_hz if features.sample_rate_hz > 0 else 1.0
            features.velocity_estimate = (current_mean - self._prev_mean) / dt
            
            if self._prev_velocity is not None:
                features.acceleration_estimate = (features.velocity_estimate - self._prev_velocity) / dt
        
        self._prev_mean = current_mean
        self._prev_velocity = features.velocity_estimate


def _band_power(
    freqs: NDArray[np.float64],
    psd: NDArray[np.float64],
    low_hz: float,
    high_hz: float,
) -> float:
    """Sum PSD within a frequency band."""
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    return float(np.sum(psd[mask]))


def enhanced_cusum_detect(
    signal: NDArray[np.float64],
    target: float,
    threshold: float,
    drift: float,
    min_segment_length: int = 5
) -> List[int]:
    """
    Enhanced CUSUM with drift correction and minimum segment length.
    """
    n = len(signal)
    s_pos = 0.0
    s_neg = 0.0
    change_points: List[int] = []
    last_change = 0
    
    for i in range(n):
        # Skip if within min_segment_length of last change
        if i - last_change < min_segment_length:
            continue
        
        deviation = signal[i] - target
        s_pos = max(0.0, s_pos + deviation - drift)
        s_neg = max(0.0, s_neg - deviation - drift)
        
        if s_pos > threshold or s_neg > threshold:
            change_points.append(i)
            last_change = i
            s_pos = 0.0
            s_neg = 0.0
    
    return change_points


class PoseClassifier:
    """
    Enhanced pose classifier using multiple features.
    """
    
    def __init__(self):
        self._thresholds = {
            'presence_variance': 0.5,
            'motion_energy': 0.1,
            'breathing_ratio': 0.15,
            'limb_ratio': 0.05
        }
    
    def classify_pose(
        self,
        features: EnhancedRssiFeatures,
        prev_features: Optional[EnhancedRssiFeatures] = None
    ) -> Tuple[str, float, Dict[str, Any]]:
        """
        Classify pose type and return confidence and details.
        
        Returns:
            Tuple of (pose_type, confidence, details_dict)
        """
        variance = features.variance
        motion = features.motion_band_power
        breathing = features.breathing_band_power
        heartbeat = features.heartbeat_band_power
        limb = features.limb_band_power
        
        # Energy ratios
        total_energy = features.total_spectral_power + 1e-12
        breathing_ratio = breathing / total_energy
        motion_ratio = motion / total_energy
        limb_ratio = limb / total_energy
        
        # Multi-scale motion
        coarse = features.coarse_energy
        medium = features.medium_energy
        fine = features.fine_energy
        
        # Determine pose
        if variance < self._thresholds['presence_variance']:
            if breathing_ratio > 0.3:
                pose = 'lying_still'
            else:
                pose = 'standing_still'
        elif limb_ratio > self._thresholds['limb_ratio'] and motion_ratio > 0.2:
            if features.velocity_estimate > 5.0:
                pose = 'running'
            elif features.velocity_estimate > 1.0:
                pose = 'walking'
            else:
                pose = 'active'
        elif breathing_ratio > self._thresholds['breathing_ratio']:
            if coarse > medium * 2:
                pose = 'standing'
            elif medium > fine:
                pose = 'sitting'
            else:
                pose = 'bending'
        elif fine > medium:
            pose = 'lying'
        else:
            pose = 'unknown'
        
        # Compute confidence
        confidence = self._compute_confidence(features, pose)
        
        details = {
            'variance': variance,
            'motion_ratio': motion_ratio,
            'breathing_ratio': breathing_ratio,
            'limb_ratio': limb_ratio,
            'velocity': features.velocity_estimate,
            'coarse_energy': coarse,
            'medium_energy': medium,
            'fine_energy': fine
        }
        
        return pose, confidence, details
    
    def _compute_confidence(self, features: EnhancedRssiFeatures, pose: str) -> float:
        """Compute classification confidence."""
        total_power = features.total_spectral_power
        
        if total_power < 1e-12:
            return 0.0
        
        # Base confidence from signal quality
        snr_estimate = features.variance / (features.breathing_band_power + 1e-12)
        base_conf = min(1.0, snr_estimate / 10.0)
        
        # Pose-specific confidence
        if pose == 'unknown':
            pose_conf = 0.3
        elif pose in ['standing_still', 'lying_still']:
            pose_conf = 0.9
        elif pose in ['walking', 'running']:
            pose_conf = 0.8 if features.velocity_estimate > 2.0 else 0.6
        else:
            pose_conf = 0.7
        
        return 0.6 * base_conf + 0.4 * pose_conf


def fuse_features(
    features_list: List[EnhancedRssiFeatures],
    weights: Optional[List[float]] = None
) -> EnhancedRssiFeatures:
    """
    Fuse features from multiple receivers for improved accuracy.
    """
    if not features_list:
        return EnhancedRssiFeatures()
    
    if weights is None:
        weights = [1.0 / len(features_list)] * len(features_list)
    
    weights = np.array(weights) / np.sum(weights)
    
    fused = EnhancedRssiFeatures()
    fused.n_samples = int(np.sum([f.n_samples * w for f, w in zip(features_list, weights)]))
    fused.duration_seconds = float(np.max([f.duration_seconds for f in features_list]))
    fused.sample_rate_hz = float(np.mean([f.sample_rate_hz for f in features_list]))
    
    # Weighted average of scalar features
    fused.mean = float(np.sum([f.mean * w for f, w in zip(features_list, weights)]))
    fused.variance = float(np.sum([f.variance * w for f, w in zip(features_list, weights)]))
    fused.std = float(np.sum([f.std * w for f, w in zip(features_list, weights)]))
    fused.skewness = float(np.sum([f.skewness * w for f, w in zip(features_list, weights)]))
    fused.kurtosis = float(np.sum([f.kurtosis * w for f, w in zip(features_list, weights)]))
    
    # Band powers
    fused.breathing_band_power = float(np.sum([f.breathing_band_power * w for f, w in zip(features_list, weights)]))
    fused.motion_band_power = float(np.sum([f.motion_band_power * w for f, w in zip(features_list, weights)]))
    fused.heartbeat_band_power = float(np.sum([f.heartbeat_band_power * w for f, w in zip(features_list, weights)]))
    fused.limb_band_power = float(np.sum([f.limb_band_power * w for f, w in zip(features_list, weights)]))
    
    # Multi-scale energies
    fused.coarse_energy = float(np.sum([f.coarse_energy * w for f, w in zip(features_list, weights)]))
    fused.medium_energy = float(np.sum([f.medium_energy * w for f, w in zip(features_list, weights)]))
    fused.fine_energy = float(np.sum([f.fine_energy * w for f, w in zip(features_list, weights)]))
    
    # Velocity (max to capture actual motion)
    fused.velocity_estimate = float(np.max([f.velocity_estimate * w for f, w in zip(features_list, weights)]))
    
    return fused
