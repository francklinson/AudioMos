"""
MOS 评分计算器模块

提供音频质量评估的各种算法实现（并行计算方案）
"""

from .mos_calculator import (
    MOSCompute,
    DNSMOScore,
    NisqaMosScore,
    ScoreqScore,
    RefScore,
    WerScore,
    ToneColorFidelityScore,
    AudioCache,
    PerformanceTimer,
    compute_mos_scores,
    compute_final_mos_scores,
)

__all__ = [
    'MOSCompute',
    'DNSMOScore',
    'NisqaMosScore',
    'ScoreqScore',
    'RefScore',
    'WerScore',
    'ToneColorFidelityScore',
    'AudioCache',
    'PerformanceTimer',
    'compute_mos_scores',
    'compute_final_mos_scores',
]
