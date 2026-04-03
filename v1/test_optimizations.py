#!/usr/bin/env python3
"""Test script for optimized CSI processing and pose estimation."""

import sys
import os

# Add v1 directory to path
v1_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, v1_dir)
sys.path.insert(0, os.path.join(v1_dir, '..'))

import numpy as np
from datetime import datetime, timezone

# Import optimized modules
from src.core.csi_processor_optimized import (
    OptimizedCSIProcessor, CSIData, PoseEstimationResult
)
from src.sensing.enhanced_feature_extractor import (
    EnhancedRssiFeatureExtractor, PoseClassifier
)
from src.sensing.rssi_collector import WifiSample


def create_test_csi_data(num_antennas=3, num_subcarriers=56):
    """Create synthetic CSI data for testing."""
    timestamp = datetime.now(timezone.utc)
    
    # Simulate CSI amplitude (some movement detected)
    t = np.linspace(0, 2*np.pi, num_subcarriers)
    amplitude = np.zeros((num_antennas, num_subcarriers))
    for i in range(num_antennas):
        amplitude[i] = 0.5 + 0.3 * np.sin(t + i*0.5) + 0.1 * np.random.randn(num_subcarriers)
    
    # Simulate CSI phase
    phase = np.zeros((num_antennas, num_subcarriers))
    for i in range(num_antennas):
        phase[i] = 0.2 * np.cos(t + i*0.3) + 0.05 * np.random.randn(num_subcarriers)
    
    return CSIData(
        timestamp=timestamp,
        amplitude=amplitude,
        phase=phase,
        frequency=2.437e9,  # 2.437 GHz
        bandwidth=20e6,    # 20 MHz
        num_subcarriers=num_subcarriers,
        num_antennas=num_antennas,
        snr=15.0,
        metadata={'source': 'test'}
    )


def create_test_wifi_samples(n_samples=100):
    """Create synthetic WiFi RSSI samples for testing."""
    samples = []
    base_rssi = -50.0
    
    for i in range(n_samples):
        # Simulate some motion
        motion = 0.5 * np.sin(i / 10.0)
        rssi = base_rssi + motion + 0.1 * np.random.randn()
        
        sample = WifiSample(
            timestamp=float(i) / 10.0,  # 10 Hz sampling
            rssi_dbm=float(rssi),
            noise_dbm=-90.0,
            link_quality=0.8,
            tx_bytes=1000,
            rx_bytes=2000,
            retry_count=0,
            interface='wlan0'
        )
        samples.append(sample)
    
    return samples


def test_optimized_csi_processor():
    """Test the optimized CSI processor."""
    print("=" * 60)
    print("Testing Optimized CSI Processor")
    print("=" * 60)
    
    config = {
        'sampling_rate': 100,
        'window_size': 256,
        'overlap': 0.5,
        'noise_threshold': -60,
        'adaptive_threshold': True,
        'enable_kalman': True,
        'enable_micro_doppler': True,
        'enable_pose_keypoints': True,
        'doppler_window': 64,
        'coarse_window': 128,
        'fine_window': 16,
        'max_history_size': 500
    }
    
    processor = OptimizedCSIProcessor(config)
    
    # Process multiple frames to build history
    for frame_idx in range(10):
        csi_data = create_test_csi_data()
        result = processor.process(csi_data)
        print(f"Frame {frame_idx}: Pose={result.pose_type}, Confidence={result.confidence:.2f}")
    
    print("\nStatistics:")
    stats = processor.get_statistics()
    for key, val in stats.items():
        print(f"  {key}: {val}")
    
    print("\n✅ Optimized CSI Processor test passed!")
    return True


def test_enhanced_feature_extractor():
    """Test the enhanced feature extractor."""
    print("\n" + "=" * 60)
    print("Testing Enhanced Feature Extractor")
    print("=" * 60)
    
    extractor = EnhancedRssiFeatureExtractor(
        window_seconds=30.0,
        enable_wavelet=True,
        enable_hilbert=True
    )
    
    # Create test samples (simulating time series)
    samples = create_test_wifi_samples(200)
    
    features = extractor.extract(samples)
    
    print("\nExtracted Features:")
    print(f"  Mean RSSI: {features.mean:.2f} dBm")
    print(f"  Variance: {features.variance:.4f}")
    print(f"  Breathing band: {features.breathing_band_power:.4f}")
    print(f"  Motion band: {features.motion_band_power:.4f}")
    print(f"  Heartbeat band: {features.heartbeat_band_power:.4f}")
    print(f"  Limb band: {features.limb_band_power:.4f}")
    print(f"  Coarse energy: {features.coarse_energy:.4f}")
    print(f"  Medium energy: {features.medium_energy:.4f}")
    print(f"  Fine energy: {features.fine_energy:.4f}")
    print(f"  Velocity estimate: {features.velocity_estimate:.4f}")
    print(f"  Change points: {features.n_change_points}")
    
    # Test classifier
    classifier = PoseClassifier()
    pose_type, confidence, details = classifier.classify_pose(features)
    
    print(f"\nPose Classification:")
    print(f"  Pose type: {pose_type}")
    print(f"  Confidence: {confidence:.2f}")
    
    print("\n✅ Enhanced Feature Extractor test passed!")
    return True


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("RuView Optimization Tests")
    print("=" * 60 + "\n")
    
    try:
        test_optimized_csi_processor()
        test_enhanced_feature_extractor()
        
        print("\n" + "=" * 60)
        print("🎉 ALL TESTS PASSED!")
        print("=" * 60)
        return 0
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
