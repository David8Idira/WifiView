"""
Person Characteristic Classifier for WiFi-DensePose.
Identifies person types: children, elderly, women, men, and general characteristics.

Features:
- Age group classification (child, adult, elderly)
- Gender classification (male, female)
- Physical characteristics estimation (height, build)
- Movement pattern analysis
- Vital sign patterns
- Simulated human profiles with realistic data
"""

from __future__ import annotations
import logging
import random
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List, Tuple
from enum import Enum
import numpy as np
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


# =============================================================================
# Person Types and Enums
# =============================================================================

class AgeGroup(Enum):
    """Age group classification (中文: 小孩/少年/青年/老年)."""
    CHILD = "child"           # 小孩 0-12 years
    YOUNGSTER = "youngster"   # 少年 10-18 years
    YOUTH = "youth"           # 青年 18-45 years
    ELDERLY = "elderly"       # 老年 60+ years
    UNKNOWN = "unknown"


class Gender(Enum):
    """Gender classification."""
    MALE = "male"
    FEMALE = "female"
    UNKNOWN = "unknown"


class PhysicalBuild(Enum):
    """Physical build classification."""
    SLIM = "slim"
    AVERAGE = "average"
    ATHLETIC = "athletic"
    HEAVY = "heavy"
    UNKNOWN = "unknown"


class ActivityLevel(Enum):
    """Activity level classification."""
    SEDENTARY = "sedentary"       # Very little movement
    LIGHT = "light"               # Occasional movement
    MODERATE = "moderate"        # Regular movement
    ACTIVE = "active"            # Frequent movement
    VERY_ACTIVE = "very_active"  # Intense movement


# =============================================================================
# Person Profile and Characteristics
# =============================================================================

@dataclass
class PersonProfile:
    """Complete person profile with all characteristics."""
    # Identity
    person_id: str = "unknown"
    age_group: AgeGroup = AgeGroup.UNKNOWN
    gender: Gender = Gender.UNKNOWN
    physical_build: PhysicalBuild = PhysicalBuild.UNKNOWN
    
    # Physical characteristics
    estimated_height_cm: float = 170.0      # Height in cm
    estimated_weight_kg: float = 65.0      # Weight in kg
    bmi: float = 22.0                      # Body Mass Index
    
    # Body proportions (ratios relative to height)
    arm_length_ratio: float = 0.45         # Arm length / height
    leg_length_ratio: float = 0.52          # Leg length / height
    shoulder_width_ratio: float = 0.25      # Shoulder width / height
    
    # Movement characteristics
    walking_speed_mps: float = 1.4         # Walking speed (m/s)
    step_frequency_hz: float = 2.0         # Steps per second
    breathing_rate_bpm: float = 15.0       # Breathing rate (breaths/min)
    heart_rate_bpm: float = 70.0            # Heart rate (beats/min)
    
    # CSI reflection characteristics
    csi_amplitude_base: float = 0.5        # Base CSI amplitude
    csi_reflection_strength: float = 1.0    # Reflection strength
    body_motion_range: float = 0.1         # Motion range in meters
    
    # Activity patterns
    activity_level: ActivityLevel = ActivityLevel.MODERATE
    most_active_hours: List[int] = field(default_factory=lambda: [9, 10, 11, 14, 15, 16])
    
    # Metadata
    confidence: float = 0.0
    last_updated: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'person_id': self.person_id,
            'age_group': self.age_group.value,
            'gender': self.gender.value,
            'physical_build': self.physical_build.value,
            'estimated_height_cm': self.estimated_height_cm,
            'estimated_weight_kg': self.estimated_weight_kg,
            'bmi': self.bmi,
            'walking_speed_mps': self.walking_speed_mps,
            'breathing_rate_bpm': self.breathing_rate_bpm,
            'heart_rate_bpm': self.heart_rate_bpm,
            'activity_level': self.activity_level.value,
            'confidence': self.confidence,
            'last_updated': self.last_updated.isoformat(),
        }


@dataclass
class PersonClassificationResult:
    """Result of person classification."""
    person_id: str
    age_group: AgeGroup
    age_confidence: float
    gender: Gender
    gender_confidence: float
    physical_build: PhysicalBuild
    build_confidence: float
    activity_level: ActivityLevel
    activity_confidence: float
    profile: PersonProfile
    overall_confidence: float
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    details: Dict[str, Any] = field(default_factory=dict)


# =============================================================================
# Characteristic Extractors
# =============================================================================

class PhysicalCharacteristicExtractor:
    """
    Extract physical characteristics from CSI features.
    
    Uses CSI signal characteristics to estimate:
    - Body size/reflection area
    - Movement patterns
    - Breathing patterns
    - Heart rate patterns
    """
    
    # Age group characteristics
    # 年龄组特征 (Age Group Characteristics)
    AGE_CHARACTERISTICS = {
        # 小孩 (CHILD): 0-12 years
        AgeGroup.CHILD: {
            'height_range': (100, 150),  # cm
            'weight_range': (20, 50),   # kg
            'breathing_range': (18, 30), # bpm
            'heart_range': (80, 120),    # bpm
            'walking_speed_range': (0.8, 1.4),  # m/s
            'step_frequency_range': (2.0, 3.0),  # Hz
            'body_motion_range': (0.05, 0.15),   # m
            'csi_reflection': (0.3, 0.6),       # relative
        },
        # 少年 (YOUNGSTER): 10-18 years
        AgeGroup.YOUNGSTER: {
            'height_range': (145, 180),
            'weight_range': (40, 85),
            'breathing_range': (14, 22),
            'heart_range': (60, 100),
            'walking_speed_range': (1.0, 1.6),
            'step_frequency_range': (1.8, 2.6),
            'body_motion_range': (0.08, 0.18),
            'csi_reflection': (0.5, 0.8),
        },
        # 青年 (YOUTH): 18-45 years
        AgeGroup.YOUTH: {
            'height_range': (155, 190),
            'weight_range': (50, 100),
            'breathing_range': (12, 18),
            'heart_range': (60, 90),
            'walking_speed_range': (1.2, 1.8),
            'step_frequency_range': (1.6, 2.2),
            'body_motion_range': (0.08, 0.15),
            'csi_reflection': (0.6, 1.0),
        },
        # 老年 (ELDERLY): 60+ years
        AgeGroup.ELDERLY: {
            'height_range': (150, 175),
            'weight_range': (55, 95),
            'breathing_range': (12, 18),
            'heart_range': (60, 90),
            'walking_speed_range': (0.6, 1.2),
            'step_frequency_range': (1.4, 2.0),
            'body_motion_range': (0.05, 0.12),
            'csi_reflection': (0.5, 0.9),
        },
    }
    
    # Gender characteristics
    GENDER_CHARACTERISTICS = {
        Gender.MALE: {
            'height_offset': 10,    # cm taller than female average
            'weight_offset': 10,    # kg heavier
            'shoulder_width_ratio': (0.26, 0.30),
            'hip_width_ratio': (0.18, 0.22),
            'arm_length_ratio': (0.46, 0.48),
            'walking_speed_offset': 0.2,  # m/s faster
            'step_length_offset': 0.1,    # m longer
            'csi_amplitude_offset': 0.1,   # slightly higher
        },
        Gender.FEMALE: {
            'height_offset': 0,
            'weight_offset': 0,
            'shoulder_width_ratio': (0.22, 0.26),
            'hip_width_ratio': (0.20, 0.26),
            'arm_length_ratio': (0.44, 0.46),
            'walking_speed_offset': 0,
            'step_length_offset': 0,
            'csi_amplitude_offset': 0,
        },
    }
    
    @classmethod
    def extract_from_features(
        cls,
        amplitude_variance: float,
        breathing_rate: Optional[float],
        heart_rate: Optional[float],
        motion_intensity: float,
        walking_speed: Optional[float],
        doppler_spread: float,
        micro_doppler_energy: float
    ) -> Dict[str, Any]:
        """
        Extract physical characteristics from CSI features.
        
        Returns:
            Dictionary with extracted characteristics
        """
        characteristics = {
            'body_size_indicator': cls._estimate_body_size(amplitude_variance),
            'movement_regularity': cls._estimate_movement_regularity(motion_intensity, doppler_spread),
            'breathing_regularity': cls._estimate_breathing_regularity(breathing_rate),
            'heart_rate_stability': cls._estimate_heart_stability(heart_rate),
            'micro_motion_indicator': micro_doppler_energy,
            'postural_stability': cls._estimate_postural_stability(doppler_spread),
        }
        
        return characteristics
    
    @staticmethod
    def _estimate_body_size(variance: float) -> float:
        """Estimate relative body size from signal variance."""
        # Larger bodies produce stronger reflections
        # Normalize to 0-1 range
        size = min(1.0, max(0.0, variance / 0.5))
        return size
    
    @staticmethod
    def _estimate_movement_regularity(motion_intensity: float, doppler_spread: float) -> float:
        """Estimate movement regularity (0-1, higher = more regular)."""
        # Regular movements (walking) have narrow Doppler spread
        # Irregular movements (fidgeting) have wide spread
        regularity = 1.0 - min(1.0, doppler_spread / 2.0)
        return (regularity + (1.0 - motion_intensity)) / 2.0
    
    @staticmethod
    def _estimate_breathing_regularity(breathing_rate: Optional[float]) -> float:
        """Estimate breathing regularity (0-1)."""
        if breathing_rate is None:
            return 0.0
        # Normal breathing is regular, 12-20 bpm for adults
        if 12 <= breathing_rate <= 20:
            return 1.0
        elif 10 <= breathing_rate <= 25:
            return 0.7
        else:
            return 0.3
    
    @staticmethod
    def _estimate_heart_stability(heart_rate: Optional[float]) -> float:
        """Estimate heart rate stability (0-1)."""
        if heart_rate is None:
            return 0.0
        # Normal resting HR: 60-100 bpm for adults
        if 60 <= heart_rate <= 100:
            return 1.0
        elif 50 <= heart_rate <= 110:
            return 0.7
        else:
            return 0.4
    
    @staticmethod
    def _estimate_postural_stability(doppler_spread: float) -> float:
        """Estimate postural stability (0-1, higher = more stable)."""
        # Stable posture = low Doppler spread
        return max(0.0, 1.0 - doppler_spread)


class AgeGroupClassifier:
    """
    Classify age group from physical and movement characteristics.
    """
    
    # Decision thresholds for age classification
    CHILD_INDICATORS = {
        'low_height': 0.7,          # Small body size
        'high_step_frequency': 0.8, # Fast, short steps
        'irregular_motion': 0.6,    # Less regular gait
        'fast_breathing': 0.7,      # Faster breathing rate
        'high_heart_rate': 0.7,     # Faster heart rate
    }
    
    ELDERLY_INDICATORS = {
        'slow_walking': 0.8,        # Slower walking speed
        'low_step_frequency': 0.7,  # Slower step rate
        'irregular_gait': 0.6,      # Less regular gait
        'postural_sway': 0.7,       # More postural instability
        'low_motion_range': 0.6,    # Smaller motion range
    }
    
    @classmethod
    def classify(
        cls,
        height_cm: float,
        breathing_rate: Optional[float],
        walking_speed: Optional[float],
        step_frequency: Optional[float],
        motion_regularity: float,
        postural_stability: float,
        micro_motion_energy: float
    ) -> Tuple[AgeGroup, float, Dict[str, float]]:
        """
        Classify age group from characteristics.
        
        Returns:
            Tuple of (age_group, confidence, indicator_scores)
        """
        indicators = {}
        
        # Height-based indicators
        if height_cm < 150:
            indicators['low_height'] = 0.9
        elif height_cm < 160:
            indicators['low_height'] = 0.5
        else:
            indicators['low_height'] = 0.1
        
        # Walking speed indicators
        if walking_speed is not None:
            if walking_speed < 0.8:
                indicators['slow_walking'] = 0.9
            elif walking_speed < 1.0:
                indicators['slow_walking'] = 0.6
            elif walking_speed > 1.6:
                indicators['slow_walking'] = 0.2
            else:
                indicators['slow_walking'] = 0.4
        else:
            indicators['slow_walking'] = 0.0
        
        # Step frequency indicators
        if step_frequency is not None:
            if step_frequency > 2.5:
                indicators['high_step_frequency'] = 0.9
            elif step_frequency > 2.0:
                indicators['high_step_frequency'] = 0.6
            else:
                indicators['high_step_frequency'] = 0.2
        else:
            indicators['high_step_frequency'] = 0.0
        
        # Breathing rate indicators
        if breathing_rate is not None:
            if breathing_rate > 20:
                indicators['fast_breathing'] = 0.8
            elif breathing_rate > 18:
                indicators['fast_breathing'] = 0.5
            elif breathing_rate < 14:
                indicators['fast_breathing'] = 0.3
            else:
                indicators['fast_breathing'] = 0.2
        else:
            indicators['fast_breathing'] = 0.0
        
        # Motion regularity
        if motion_regularity < 0.4:
            indicators['irregular_motion'] = 0.7
        elif motion_regularity > 0.7:
            indicators['irregular_motion'] = 0.2
        else:
            indicators['irregular_motion'] = 0.4
        
        # Postural stability
        if postural_stability < 0.5:
            indicators['postural_sway'] = 0.7
        else:
            indicators['postural_sway'] = 0.3
        
        # Classify based on indicators
        child_score = (
            indicators['low_height'] * 0.3 +
            indicators['high_step_frequency'] * 0.3 +
            indicators['fast_breathing'] * 0.2 +
            indicators['irregular_motion'] * 0.2
        )
        
        elderly_score = (
            indicators['slow_walking'] * 0.35 +
            indicators['high_step_frequency'] * 0.25 +
            indicators['postural_sway'] * 0.25 +
            indicators['irregular_motion'] * 0.15
        )
        
        adult_score = 1.0 - (child_score + elderly_score) / 2
        
        # Determine age group
        scores = {
            AgeGroup.CHILD: child_score,
            AgeGroup.YOUNGSTER: (child_score + adult_score) / 2,
            AgeGroup.YOUTH: adult_score,
            AgeGroup.ELDERLY: elderly_score,
        }
        
        max_group = max(scores, key=scores.get)
        confidence = scores[max_group]
        
        return max_group, confidence, indicators


class GenderClassifier:
    """
    Classify gender from physical and movement characteristics.
    
    性别分类器 - 基于人体生理特征和运动模式识别男性/女性
    
    识别依据:
    1. 身高: 男性平均比女性高约10-12cm
    2. 肩臀比: 男性肩膀更宽(肩宽/髋宽 > 1.1), 女性髋部更宽(比值 < 1.0)
    3. 步速: 男性步速通常比女性快约0.1-0.2 m/s
    4. 步长: 男性步长通常比女性长约0.1-0.15m
    5. 身体反射强度: 与体型和体脂率相关
    6. 呼吸频率: 女性呼吸频率略高于男性
    """
    
    # Gender-specific physical characteristics
    MALE_CHARACTERISTICS = {
        'height_avg': 175.0,           # cm
        'height_range': (160, 195),    # cm
        'shoulder_width_ratio': (0.26, 0.32),   # 肩膀宽/身高
        'hip_width_ratio': (0.18, 0.22),         # 髋宽/身高
        'walking_speed_avg': 1.45,     # m/s
        'walking_speed_range': (1.2, 1.8),
        'step_length_avg': 0.72,       # m
        'breathing_rate_avg': 14.0,    # bpm
        'csi_reflection': (0.6, 1.0),  # 相对反射强度
    }
    
    FEMALE_CHARACTERISTICS = {
        'height_avg': 162.0,           # cm
        'height_range': (148, 180),     # cm
        'shoulder_width_ratio': (0.22, 0.26),   # 肩膀宽/身高
        'hip_width_ratio': (0.20, 0.27),         # 髋宽/身高 (相对更宽)
        'walking_speed_avg': 1.30,     # m/s
        'walking_speed_range': (1.0, 1.6),
        'step_length_avg': 0.60,       # m
        'breathing_rate_avg': 16.0,    # bpm (略高于男性)
        'csi_reflection': (0.4, 0.8),  # 相对反射强度
    }
    
    @classmethod
    def classify(
        cls,
        height_cm: float,
        shoulder_width_ratio: float,
        hip_width_ratio: float,
        walking_speed: Optional[float],
        csi_amplitude: float,
        body_size: float,
        breathing_rate: Optional[float] = None,
        step_length: Optional[float] = None,
        body_motion_range: Optional[float] = None,
    ) -> Tuple[Gender, float, Dict[str, float]]:
        """
        Classify gender from characteristics.
        
        Args:
            height_cm: 身高 (cm)
            shoulder_width_ratio: 肩宽/身高比
            hip_width_ratio: 髋宽/身高比
            walking_speed: 步速 (m/s)
            csi_amplitude: CSI振幅
            body_size: 身体大小指标 (0-1)
            breathing_rate: 呼吸频率 (bpm)
            step_length: 步长 (m)
            body_motion_range: 身体运动范围 (m)
        
        Returns:
            Tuple of (gender, confidence, indicator_scores)
        """
        indicators = {}
        
        # ========== 1. 身高分析 (权重: 0.25) ==========
        # 男性平均身高175cm, 女性162cm
        male_char = cls.MALE_CHARACTERISTICS
        female_char = cls.FEMALE_CHARACTERISTICS
        
        if height_cm >= male_char['height_avg']:
            # 明显男性身高
            height_male_score = min(1.0, (height_cm - 160) / (195 - 160))
            indicators['height'] = height_male_score
        elif height_cm <= female_char['height_avg']:
            # 明显女性身高
            height_female_score = min(1.0, (180 - height_cm) / (180 - 148))
            indicators['height'] = 1.0 - height_female_score
        else:
            # 中间范围，根据与平均值的距离判断
            dist_to_male = abs(height_cm - male_char['height_avg'])
            dist_to_female = abs(height_cm - female_char['height_avg'])
            if dist_to_male < dist_to_female:
                indicators['height'] = 0.6
            else:
                indicators['height'] = 0.4
        
        # ========== 2. 肩臀比分析 (权重: 0.30) - 最重要的性别特征 ==========
        # 男性: 肩宽 > 髋宽 (ratio > 1.0)
        # 女性: 髋宽 ≈ 肩宽或更宽 (ratio ≈ 0.9-1.0)
        if shoulder_width_ratio > 0 and hip_width_ratio > 0:
            shoulder_hip_ratio = shoulder_width_ratio / hip_width_ratio
            
            if shoulder_hip_ratio >= 1.15:
                # 明显男性肩宽
                indicators['shoulder_hip_ratio'] = min(1.0, (shoulder_hip_ratio - 0.9) / 0.3)
            elif shoulder_hip_ratio <= 1.0:
                # 女性特征: 髋部同肩宽或更宽
                # ratio越小，女性特征越明显
                if shoulder_hip_ratio < 0.9:
                    indicators['shoulder_hip_ratio'] = 0.05  # 强女性特征
                elif shoulder_hip_ratio < 0.95:
                    indicators['shoulder_hip_ratio'] = 0.15  # 中等女性特征
                else:
                    indicators['shoulder_hip_ratio'] = 0.25  # 轻微女性特征
            else:
                # 1.0 < ratio < 1.15: 中间范围
                if shoulder_hip_ratio > 1.08:
                    indicators['shoulder_hip_ratio'] = 0.8
                elif shoulder_hip_ratio > 1.03:
                    indicators['shoulder_hip_ratio'] = 0.6
                else:
                    indicators['shoulder_hip_ratio'] = 0.4
        else:
            # 如果没有精确的肩臀数据，使用单独的肩膀宽度
            if shoulder_width_ratio > 0:
                if shoulder_width_ratio > 0.27:
                    indicators['shoulder_hip_ratio'] = 0.85
                elif shoulder_width_ratio > 0.25:
                    indicators['shoulder_hip_ratio'] = 0.65
                elif shoulder_width_ratio < 0.23:
                    indicators['shoulder_hip_ratio'] = 0.15
                else:
                    indicators['shoulder_hip_ratio'] = 0.5
            else:
                indicators['shoulder_hip_ratio'] = 0.5
        
        # ========== 3. 步速分析 (权重: 0.15) ==========
        # 男性步速平均1.45 m/s, 女性1.30 m/s
        if walking_speed is not None:
            if walking_speed >= 1.5:
                # 快速 → 强男性特征
                indicators['walking_speed'] = min(1.0, 0.8 + (walking_speed - 1.5) * 0.4)
            elif walking_speed >= 1.4:
                # 较快 → 中等男性特征
                indicators['walking_speed'] = 0.7
            elif walking_speed >= 1.3:
                # 中等 → 轻微男性倾向
                indicators['walking_speed'] = 0.55
            elif walking_speed >= 1.2:
                # 中等 → 轻微女性倾向
                indicators['walking_speed'] = 0.45
            elif walking_speed >= 1.0:
                # 较慢 → 中等女性特征
                indicators['walking_speed'] = 0.3
            else:
                # 慢速 → 强女性特征
                indicators['walking_speed'] = max(0.1, 0.2 - (1.0 - walking_speed) * 0.3)
        else:
            indicators['walking_speed'] = 0.5
        
        # ========== 4. 步长分析 (权重: 0.10) ==========
        if step_length is not None:
            if step_length > 0.70:
                indicators['step_length'] = 0.85
            elif step_length > 0.65:
                indicators['step_length'] = 0.6
            elif step_length < 0.60:
                indicators['step_length'] = 0.15
            else:
                indicators['step_length'] = 0.4
        else:
            # 从步速推断步长 (step_length ≈ walking_speed / step_frequency)
            # 假设步频约1.8Hz
            if walking_speed is not None:
                inferred_step = walking_speed / 1.8
                if inferred_step > 0.72:
                    indicators['step_length'] = 0.8
                elif inferred_step > 0.65:
                    indicators['step_length'] = 0.5
                else:
                    indicators['step_length'] = 0.2
            else:
                indicators['step_length'] = 0.5
        
        # ========== 5. 呼吸频率分析 (权重: 0.10) ==========
        # 女性呼吸频率略高于男性约2-3 bpm
        if breathing_rate is not None:
            if breathing_rate >= female_char['breathing_rate_avg']:
                indicators['breathing_rate'] = max(0.0, (20 - breathing_rate) / 6)
            elif breathing_rate <= male_char['breathing_rate_avg']:
                indicators['breathing_rate'] = min(1.0, (breathing_rate - 10) / 6)
            else:
                indicators['breathing_rate'] = 0.5
        else:
            indicators['breathing_rate'] = 0.5
        
        # ========== 6. CSI身体反射强度 (权重: 0.10) ==========
        # 与身体大小和体脂率相关
        if csi_amplitude > 0:
            if csi_amplitude > 0.7:
                indicators['csi_reflection'] = 0.75
            elif csi_amplitude > 0.5:
                indicators['csi_reflection'] = 0.5
            else:
                indicators['csi_reflection'] = 0.25
        else:
            indicators['csi_reflection'] = 0.5
        
        # ========== 综合评分 ==========
        # 男性特征得分
        male_score = (
            indicators['height'] * 0.25 +
            indicators['shoulder_hip_ratio'] * 0.30 +   # 肩臀比权重最高
            indicators['walking_speed'] * 0.15 +
            indicators['step_length'] * 0.10 +
            (1 - indicators['breathing_rate']) * 0.10 +  # 呼吸慢倾向男性
            indicators['csi_reflection'] * 0.10
        )
        
        # 女性特征得分
        female_score = (
            (1 - indicators['height']) * 0.25 +
            (1 - indicators['shoulder_hip_ratio']) * 0.30 +  # 肩臀比权重最高
            (1 - indicators['walking_speed']) * 0.15 +
            (1 - indicators['step_length']) * 0.10 +
            indicators['breathing_rate'] * 0.10 +  # 呼吸快倾向女性
            (1 - indicators['csi_reflection']) * 0.10
        )
        
        # 确定性别
        score_diff = male_score - female_score
        confidence_threshold = 0.12  # 降低阈值提高分类率
        
        if score_diff > confidence_threshold:
            gender = Gender.MALE
            confidence = min(0.95, 0.5 + score_diff)
        elif score_diff < -confidence_threshold:
            gender = Gender.FEMALE
            confidence = min(0.95, 0.5 + abs(score_diff))
        else:
            # 特征不明显，使用身高作为主要判断依据
            if height_cm > 168:
                gender = Gender.MALE
                confidence = 0.55
            elif height_cm < 163:
                gender = Gender.FEMALE
                confidence = 0.55
            else:
                gender = Gender.UNKNOWN
                confidence = 0.40
        
        # 增加详细指标
        indicators['male_score'] = male_score
        indicators['female_score'] = female_score
        indicators['score_difference'] = score_diff
        
        return gender, confidence, indicators


class ActivityClassifier:
    """
    Classify activity level from movement patterns.
    """
    
    @classmethod
    def classify(
        cls,
        motion_intensity: float,
        motion_regularity: float,
        breathing_rate: Optional[float],
        heart_rate: Optional[float],
        micro_motion_energy: float,
        postural_stability: float
    ) -> Tuple[ActivityLevel, float, Dict[str, float]]:
        """
        Classify activity level from movement patterns.
        
        Returns:
            Tuple of (activity_level, confidence, indicator_scores)
        """
        indicators = {
            'motion_intensity': motion_intensity,
            'motion_regularity': motion_regularity,
            'micro_motion': micro_motion_energy,
            'postural_stability': postural_stability,
        }
        
        # Calculate activity score
        base_score = motion_intensity * 0.4
        regularity_score = motion_regularity * 0.2
        micro_score = micro_motion_energy * 0.2
        stability_score = (1.0 - postural_stability) * 0.2
        
        activity_score = base_score + regularity_score + micro_score + stability_score
        
        # Classify activity level
        if activity_score > 0.75:
            level = ActivityLevel.VERY_ACTIVE
            confidence = 0.8
        elif activity_score > 0.5:
            level = ActivityLevel.ACTIVE
            confidence = 0.75
        elif activity_score > 0.3:
            level = ActivityLevel.MODERATE
            confidence = 0.7
        elif activity_score > 0.15:
            level = ActivityLevel.LIGHT
            confidence = 0.65
        else:
            level = ActivityLevel.SEDENTARY
            confidence = 0.7
        
        return level, confidence, indicators


# =============================================================================
# Person Classifier (Main Class)
# =============================================================================

class PersonClassifier:
    """
    Main person classification system.
    
    Combines age, gender, and activity classification
    to build complete person profiles.
    """
    
    def __init__(self, enable_age: bool = True, enable_gender: bool = True):
        self.enable_age = enable_age
        self.enable_gender = enable_gender
        
        self.age_classifier = AgeGroupClassifier()
        self.gender_classifier = GenderClassifier()
        self.activity_classifier = ActivityClassifier()
        self.physical_extractor = PhysicalCharacteristicExtractor()
        
        # Profile database for tracking individuals
        self._profiles: Dict[str, PersonProfile] = {}
        self._next_id = 1
    
    def classify(
        self,
        height_cm: float = 170.0,
        breathing_rate: Optional[float] = None,
        heart_rate: Optional[float] = None,
        walking_speed: Optional[float] = None,
        step_frequency: Optional[float] = None,
        motion_intensity: float = 0.5,
        motion_regularity: float = 0.5,
        doppler_spread: float = 0.5,
        micro_motion_energy: float = 0.3,
        postural_stability: float = 0.7,
        csi_amplitude: float = 0.5,
        shoulder_width_ratio: float = 0.25,
        hip_width_ratio: float = 0.22,
        existing_person_id: Optional[str] = None
    ) -> PersonClassificationResult:
        """
        Classify person characteristics.
        
        Args:
            height_cm: Estimated height in cm
            breathing_rate: Breathing rate in bpm
            heart_rate: Heart rate in bpm
            walking_speed: Walking speed in m/s
            step_frequency: Step frequency in Hz
            motion_intensity: Overall motion intensity (0-1)
            motion_regularity: Regularity of motion (0-1)
            doppler_spread: Doppler spread (0-1)
            micro_motion_energy: Micro motion energy (0-1)
            postural_stability: Postural stability (0-1)
            csi_amplitude: CSI amplitude (0-1)
            shoulder_width_ratio: Shoulder width / height
            hip_width_ratio: Hip width / height
            existing_person_id: Track existing person by ID
        
        Returns:
            PersonClassificationResult with all classifications
        """
        # Extract physical characteristics
        physical_chars = self.physical_extractor.extract_from_features(
            csi_amplitude,
            breathing_rate,
            heart_rate,
            motion_intensity,
            walking_speed,
            doppler_spread,
            micro_motion_energy
        )
        
        # Classify age group
        if self.enable_age:
            age_group, age_conf, age_indicators = self.age_classifier.classify(
                height_cm, breathing_rate, walking_speed,
                step_frequency, motion_regularity, postural_stability,
                micro_motion_energy
            )
        else:
            age_group = AgeGroup.UNKNOWN
            age_conf = 0.0
            age_indicators = {}
        
        # Classify gender
        if self.enable_gender:
            # Calculate step_length from walking_speed and step_frequency
            step_length = None
            if walking_speed is not None and step_frequency is not None and step_frequency > 0:
                step_length = walking_speed / step_frequency
            
            gender, gender_conf, gender_indicators = self.gender_classifier.classify(
                height_cm=height_cm,
                shoulder_width_ratio=shoulder_width_ratio,
                hip_width_ratio=hip_width_ratio,
                walking_speed=walking_speed,
                csi_amplitude=csi_amplitude,
                body_size=physical_chars['body_size_indicator'],
                breathing_rate=breathing_rate,
                step_length=step_length,
                body_motion_range=None  # 可用于后续分析
            )
        else:
            gender = Gender.UNKNOWN
            gender_conf = 0.0
            gender_indicators = {}
        
        # Classify activity
        activity, activity_conf, activity_indicators = self.activity_classifier.classify(
            motion_intensity, motion_regularity,
            breathing_rate, heart_rate,
            micro_motion_energy, postural_stability
        )
        
        # Build or update profile
        if existing_person_id and existing_person_id in self._profiles:
            profile = self._profiles[existing_person_id]
            self._update_profile(profile, age_group, gender, activity,
                               height_cm, breathing_rate, heart_rate,
                               walking_speed, step_frequency)
        else:
            person_id = f"person_{self._next_id}"
            self._next_id += 1
            profile = self._create_profile(
                person_id, age_group, gender, activity,
                height_cm, breathing_rate, heart_rate,
                walking_speed, step_frequency
            )
            self._profiles[person_id] = profile
        
        # Calculate overall confidence
        overall_conf = (age_conf * 0.3 + gender_conf * 0.3 + activity_conf * 0.4)
        
        return PersonClassificationResult(
            person_id=profile.person_id,
            age_group=age_group,
            age_confidence=age_conf,
            gender=gender,
            gender_confidence=gender_conf,
            physical_build=profile.physical_build,
            build_confidence=0.5,
            activity_level=activity,
            activity_confidence=activity_conf,
            profile=profile,
            overall_confidence=overall_conf,
            details={
                'age_indicators': age_indicators,
                'gender_indicators': gender_indicators,
                'activity_indicators': activity_indicators,
                'physical_characteristics': physical_chars,
            }
        )
    
    def _create_profile(
        self,
        person_id: str,
        age_group: AgeGroup,
        gender: Gender,
        activity: ActivityLevel,
        height_cm: float,
        breathing_rate: Optional[float],
        heart_rate: Optional[float],
        walking_speed: Optional[float],
        step_frequency: Optional[float]
    ) -> PersonProfile:
        """Create a new person profile."""
        # Get age characteristics
        age_chars = PhysicalCharacteristicExtractor.AGE_CHARACTERISTICS.get(
            age_group, PhysicalCharacteristicExtractor.AGE_CHARACTERISTICS[AgeGroup.YOUTH]
        )
        
        # Estimate weight from height and build
        if gender != Gender.UNKNOWN:
            gender_offset = (
                PhysicalCharacteristicExtractor.GENDER_CHARACTERISTICS[gender]['weight_offset']
            )
        else:
            gender_offset = 0
        
        estimated_height = height_cm if height_cm else random.uniform(*age_chars['height_range'])
        estimated_weight = (estimated_height - 100) * 0.9 + gender_offset + random.uniform(-5, 5)
        bmi = estimated_weight / ((estimated_height / 100) ** 2)
        
        # Determine build from BMI
        if bmi < 18.5:
            build = PhysicalBuild.SLIM
        elif bmi < 25:
            build = PhysicalBuild.AVERAGE
        elif bmi < 30:
            build = PhysicalBuild.ATHLETIC
        else:
            build = PhysicalBuild.HEAVY
        
        profile = PersonProfile(
            person_id=person_id,
            age_group=age_group,
            gender=gender,
            physical_build=build,
            estimated_height_cm=estimated_height,
            estimated_weight_kg=estimated_weight,
            bmi=bmi,
            breathing_rate_bpm=breathing_rate or random.uniform(*age_chars['breathing_range']),
            heart_rate_bpm=heart_rate or random.uniform(*age_chars['heart_range']),
            walking_speed_mps=walking_speed or random.uniform(*age_chars['walking_speed_range']),
            step_frequency_hz=step_frequency or random.uniform(*age_chars['step_frequency_range']),
            activity_level=activity,
            confidence=0.5,
            metadata={'source': 'csi_classification'}
        )
        
        return profile
    
    def _update_profile(
        self,
        profile: PersonProfile,
        age_group: AgeGroup,
        gender: Gender,
        activity: ActivityLevel,
        height_cm: float,
        breathing_rate: Optional[float],
        heart_rate: Optional[float],
        walking_speed: Optional[float],
        step_frequency: Optional[float]
    ):
        """Update existing profile with new observations."""
        # Smooth update with exponential moving average
        alpha = 0.3  # Smoothing factor
        
        if height_cm and profile.estimated_height_cm:
            profile.estimated_height_cm = alpha * height_cm + (1 - alpha) * profile.estimated_height_cm
        
        if breathing_rate and profile.breathing_rate_bpm:
            profile.breathing_rate_bpm = alpha * breathing_rate + (1 - alpha) * profile.breathing_rate_bpm
        
        if heart_rate and profile.heart_rate_bpm:
            profile.heart_rate_bpm = alpha * heart_rate + (1 - alpha) * profile.heart_rate_bpm
        
        if walking_speed and profile.walking_speed_mps:
            profile.walking_speed_mps = alpha * walking_speed + (1 - alpha) * profile.walking_speed_mps
        
        # Update classifications if confidence is higher
        profile.last_updated = datetime.now(timezone.utc)
    
    def get_profile(self, person_id: str) -> Optional[PersonProfile]:
        """Get person profile by ID."""
        return self._profiles.get(person_id)
    
    def get_all_profiles(self) -> List[PersonProfile]:
        """Get all tracked person profiles."""
        return list(self._profiles.values())


# =============================================================================
# Simulated Human Generator
# =============================================================================

class SimulatedHumanGenerator:
    """
    Generate realistic simulated human profiles for testing.
    """
    
    # Population statistics - 完整模拟人物数据库
    # 按年龄组分类: 小孩(0-12), 少年(10-18), 青年(18-45), 老年(60+)
    POPULATION_PROFILES = {
        # ========== 小孩 (CHILD) 0-12岁 ==========
        'child_male_1': PersonProfile(
            person_id='sim_child_m1',
            age_group=AgeGroup.CHILD,
            gender=Gender.MALE,
            estimated_height_cm=120.0,
            estimated_weight_kg=23.0,
            bmi=16.0,
            breathing_rate_bpm=24.0,
            heart_rate_bpm=100.0,
            walking_speed_mps=1.0,
            step_frequency_hz=2.8,
            body_motion_range=0.07,
            activity_level=ActivityLevel.VERY_ACTIVE,
        ),
        'child_male_2': PersonProfile(
            person_id='sim_child_m2',
            age_group=AgeGroup.CHILD,
            gender=Gender.MALE,
            estimated_height_cm=135.0,
            estimated_weight_kg=32.0,
            bmi=17.5,
            breathing_rate_bpm=22.0,
            heart_rate_bpm=95.0,
            walking_speed_mps=1.1,
            step_frequency_hz=2.5,
            body_motion_range=0.08,
            activity_level=ActivityLevel.VERY_ACTIVE,
        ),
        'child_female_1': PersonProfile(
            person_id='sim_child_f1',
            age_group=AgeGroup.CHILD,
            gender=Gender.FEMALE,
            estimated_height_cm=118.0,
            estimated_weight_kg=22.0,
            bmi=15.8,
            breathing_rate_bpm=24.0,
            heart_rate_bpm=100.0,
            walking_speed_mps=0.95,
            step_frequency_hz=2.9,
            body_motion_range=0.06,
            activity_level=ActivityLevel.VERY_ACTIVE,
        ),
        'child_female_2': PersonProfile(
            person_id='sim_child_f2',
            age_group=AgeGroup.CHILD,
            gender=Gender.FEMALE,
            estimated_height_cm=130.0,
            estimated_weight_kg=28.0,
            bmi=16.5,
            breathing_rate_bpm=22.0,
            heart_rate_bpm=95.0,
            walking_speed_mps=1.0,
            step_frequency_hz=2.6,
            body_motion_range=0.07,
            activity_level=ActivityLevel.VERY_ACTIVE,
        ),
        
        # ========== 少年 (YOUNGSTER) 10-18岁 ==========
        'youngster_male_1': PersonProfile(
            person_id='sim_young_m1',
            age_group=AgeGroup.YOUNGSTER,
            gender=Gender.MALE,
            estimated_height_cm=165.0,
            estimated_weight_kg=55.0,
            bmi=20.2,
            breathing_rate_bpm=16.0,
            heart_rate_bpm=75.0,
            walking_speed_mps=1.3,
            step_frequency_hz=2.1,
            body_motion_range=0.11,
            activity_level=ActivityLevel.ACTIVE,
        ),
        'youngster_male_2': PersonProfile(
            person_id='sim_young_m2',
            age_group=AgeGroup.YOUNGSTER,
            gender=Gender.MALE,
            estimated_height_cm=175.0,
            estimated_weight_kg=68.0,
            bmi=22.2,
            breathing_rate_bpm=15.0,
            heart_rate_bpm=70.0,
            walking_speed_mps=1.5,
            step_frequency_hz=1.9,
            body_motion_range=0.12,
            activity_level=ActivityLevel.ACTIVE,
        ),
        'youngster_female_1': PersonProfile(
            person_id='sim_young_f1',
            age_group=AgeGroup.YOUNGSTER,
            gender=Gender.FEMALE,
            estimated_height_cm=160.0,
            estimated_weight_kg=52.0,
            bmi=20.3,
            breathing_rate_bpm=16.0,
            heart_rate_bpm=78.0,
            walking_speed_mps=1.25,
            step_frequency_hz=2.2,
            body_motion_range=0.09,
            activity_level=ActivityLevel.ACTIVE,
        ),
        'youngster_female_2': PersonProfile(
            person_id='sim_young_f2',
            age_group=AgeGroup.YOUNGSTER,
            gender=Gender.FEMALE,
            estimated_height_cm=163.0,
            estimated_weight_kg=56.0,
            bmi=21.1,
            breathing_rate_bpm=15.0,
            heart_rate_bpm=75.0,
            walking_speed_mps=1.3,
            step_frequency_hz=2.1,
            body_motion_range=0.10,
            activity_level=ActivityLevel.ACTIVE,
        ),
        
        # ========== 青年 (YOUTH) 18-45岁 ==========
        'youth_male_1': PersonProfile(
            person_id='sim_youth_m1',
            age_group=AgeGroup.YOUTH,
            gender=Gender.MALE,
            physical_build=PhysicalBuild.AVERAGE,
            estimated_height_cm=172.0,
            estimated_weight_kg=70.0,
            bmi=23.7,
            breathing_rate_bpm=14.0,
            heart_rate_bpm=70.0,
            walking_speed_mps=1.4,
            step_frequency_hz=1.9,
            body_motion_range=0.10,
            activity_level=ActivityLevel.MODERATE,
        ),
        'youth_male_2': PersonProfile(
            person_id='sim_youth_m2',
            age_group=AgeGroup.YOUTH,
            gender=Gender.MALE,
            physical_build=PhysicalBuild.ATHLETIC,
            estimated_height_cm=180.0,
            estimated_weight_kg=78.0,
            bmi=24.1,
            breathing_rate_bpm=12.0,
            heart_rate_bpm=60.0,
            walking_speed_mps=1.6,
            step_frequency_hz=1.7,
            body_motion_range=0.12,
            activity_level=ActivityLevel.ACTIVE,
        ),
        'youth_male_3': PersonProfile(
            person_id='sim_youth_m3',
            age_group=AgeGroup.YOUTH,
            gender=Gender.MALE,
            physical_build=PhysicalBuild.SLIM,
            estimated_height_cm=178.0,
            estimated_weight_kg=65.0,
            bmi=20.5,
            breathing_rate_bpm=13.0,
            heart_rate_bpm=65.0,
            walking_speed_mps=1.5,
            step_frequency_hz=1.8,
            body_motion_range=0.09,
            activity_level=ActivityLevel.MODERATE,
        ),
        'youth_female_1': PersonProfile(
            person_id='sim_youth_f1',
            age_group=AgeGroup.YOUTH,
            gender=Gender.FEMALE,
            physical_build=PhysicalBuild.AVERAGE,
            estimated_height_cm=162.0,
            estimated_weight_kg=58.0,
            bmi=22.1,
            breathing_rate_bpm=14.0,
            heart_rate_bpm=72.0,
            walking_speed_mps=1.35,
            step_frequency_hz=2.0,
            body_motion_range=0.08,
            activity_level=ActivityLevel.MODERATE,
        ),
        'youth_female_2': PersonProfile(
            person_id='sim_youth_f2',
            age_group=AgeGroup.YOUTH,
            gender=Gender.FEMALE,
            physical_build=PhysicalBuild.SLIM,
            estimated_height_cm=165.0,
            estimated_weight_kg=55.0,
            bmi=20.2,
            breathing_rate_bpm=13.0,
            heart_rate_bpm=68.0,
            walking_speed_mps=1.4,
            step_frequency_hz=1.9,
            body_motion_range=0.07,
            activity_level=ActivityLevel.MODERATE,
        ),
        'youth_female_3': PersonProfile(
            person_id='sim_youth_f3',
            age_group=AgeGroup.YOUTH,
            gender=Gender.FEMALE,
            physical_build=PhysicalBuild.ATHLETIC,
            estimated_height_cm=170.0,
            estimated_weight_kg=62.0,
            bmi=21.5,
            breathing_rate_bpm=12.0,
            heart_rate_bpm=62.0,
            walking_speed_mps=1.5,
            step_frequency_hz=1.8,
            body_motion_range=0.10,
            activity_level=ActivityLevel.ACTIVE,
        ),
        
        # ========== 老年 (ELDERLY) 60+岁 ==========
        'elderly_male_1': PersonProfile(
            person_id='sim_elder_m1',
            age_group=AgeGroup.ELDERLY,
            gender=Gender.MALE,
            physical_build=PhysicalBuild.AVERAGE,
            estimated_height_cm=168.0,
            estimated_weight_kg=70.0,
            bmi=24.8,
            breathing_rate_bpm=14.0,
            heart_rate_bpm=72.0,
            walking_speed_mps=0.85,
            step_frequency_hz=1.6,
            body_motion_range=0.05,
            activity_level=ActivityLevel.LIGHT,
        ),
        'elderly_male_2': PersonProfile(
            person_id='sim_elder_m2',
            age_group=AgeGroup.ELDERLY,
            gender=Gender.MALE,
            physical_build=PhysicalBuild.SLIM,
            estimated_height_cm=170.0,
            estimated_weight_kg=62.0,
            bmi=21.5,
            breathing_rate_bpm=13.0,
            heart_rate_bpm=68.0,
            walking_speed_mps=0.9,
            step_frequency_hz=1.5,
            body_motion_range=0.06,
            activity_level=ActivityLevel.LIGHT,
        ),
        'elderly_female_1': PersonProfile(
            person_id='sim_elder_f1',
            age_group=AgeGroup.ELDERLY,
            gender=Gender.FEMALE,
            physical_build=PhysicalBuild.AVERAGE,
            estimated_height_cm=155.0,
            estimated_weight_kg=62.0,
            bmi=25.8,
            breathing_rate_bpm=14.0,
            heart_rate_bpm=74.0,
            walking_speed_mps=0.75,
            step_frequency_hz=1.5,
            body_motion_range=0.04,
            activity_level=ActivityLevel.SEDENTARY,
        ),
        'elderly_female_2': PersonProfile(
            person_id='sim_elder_f2',
            age_group=AgeGroup.ELDERLY,
            gender=Gender.FEMALE,
            physical_build=PhysicalBuild.SLIM,
            estimated_height_cm=158.0,
            estimated_weight_kg=55.0,
            bmi=22.0,
            breathing_rate_bpm=13.0,
            heart_rate_bpm=70.0,
            walking_speed_mps=0.8,
            step_frequency_hz=1.4,
            body_motion_range=0.05,
            activity_level=ActivityLevel.LIGHT,
        ),
    }
    
    @classmethod
    def generate_random_profile(cls) -> PersonProfile:
        """Generate a random human profile."""
        profiles = list(cls.POPULATION_PROFILES.values())
        return random.choice(profiles)
    
    @classmethod
    def generate_by_type(
        cls,
        age_group: Optional[AgeGroup] = None,
        gender: Optional[Gender] = None
    ) -> PersonProfile:
        """Generate a human profile of specific type."""
        candidates = []
        
        for profile in cls.POPULATION_PROFILES.values():
            if age_group and profile.age_group != age_group:
                continue
            if gender and profile.gender != gender:
                continue
            candidates.append(profile)
        
        if candidates:
            return random.choice(candidates)
        
        # Fallback to random
        return cls.generate_random_profile()
    
    @classmethod
    def generate_batch(
        cls,
        count: int,
        age_groups: Optional[List[AgeGroup]] = None,
        genders: Optional[List[Gender]] = None
    ) -> List[PersonProfile]:
        """Generate a batch of human profiles."""
        profiles = []
        
        for _ in range(count):
            profile = cls.generate_by_type(
                age_group=random.choice(age_groups) if age_groups else None,
                gender=random.choice(genders) if genders else None
            )
            # Create a copy with unique ID
            new_profile = PersonProfile(
                person_id=f"sim_{uuid.uuid4().hex[:8]}",
                age_group=profile.age_group,
                gender=profile.gender,
                physical_build=profile.physical_build,
                estimated_height_cm=profile.estimated_height_cm + random.uniform(-3, 3),
                estimated_weight_kg=profile.estimated_weight_kg + random.uniform(-3, 3),
                bmi=profile.bmi,
                breathing_rate_bpm=profile.breathing_rate_bpm + random.uniform(-1, 1),
                heart_rate_bpm=profile.heart_rate_bpm + random.uniform(-3, 3),
                walking_speed_mps=profile.walking_speed_mps + random.uniform(-0.1, 0.1),
                step_frequency_hz=profile.step_frequency_hz + random.uniform(-0.1, 0.1),
                body_motion_range=profile.body_motion_range + random.uniform(-0.01, 0.01),
                activity_level=profile.activity_level,
            )
            profiles.append(new_profile)
        
        return profiles
    
    @classmethod
    def get_all_profiles(cls) -> Dict[str, PersonProfile]:
        """Get all predefined profiles."""
        return cls.POPULATION_PROFILES.copy()


# Add uuid import
import uuid
