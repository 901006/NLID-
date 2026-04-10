# -*- coding: utf-8 -*-
"""
Created on Sat Nov 23 13:00:00 2024

@author: User
"""

# recurrence_analysis_example.py
import numpy as np
from NLIDOOP3 import RecurrenceAnalysis
import pandas as pd


# Original 1D signals
x = np.array([1, 2, 1, 2, 1], dtype=float)
y = np.array([1, 2, 2, 1, 2], dtype=float)


ra_x = RecurrenceAnalysis(x, m=2, tau=1)
phase_space_x = ra_x.reconstruct_phase_space()

ra_y = RecurrenceAnalysis(y, m=2, tau=1)
phase_space_y = ra_y.reconstruct_phase_space()

# 计算重建矩阵（动态阈值）
CR_BW = RecurrenceAnalysis.compute_reconstruction_matrix(
    np.concatenate([phase_space_x, phase_space_y], axis=1),
    threshold=0.1,
    threshold_type="dynamic"
)

AR_HR_BW = RecurrenceAnalysis.compute_reconstruction_matrix(
    phase_space_x, threshold=0.1, threshold_type="dynamic"
)

AR_RP_BW = RecurrenceAnalysis.compute_reconstruction_matrix(
    phase_space_y, threshold=0.1, threshold_type="dynamic"
)

# 可视化重现图
RecurrenceAnalysis.visualize_recurrence_plot(
    CR_BW, "Cross-Recurrence Plot", "X_i (HR)", "Y_i (RP)"
)
print(CR_BW)
RecurrenceAnalysis.visualize_recurrence_plot(
    AR_HR_BW, "Auto-Recurrence Plot (X)", "X_i (HR)", "X_i (HR)"
)
print(AR_HR_BW)
RecurrenceAnalysis.visualize_recurrence_plot(
    AR_RP_BW, "Auto-Recurrence Plot (Y)", "Y_i (RP)", "Y_i (RP)"
)
print()
print(AR_RP_BW)
# 计算 NLID
NLID_XY_avg, NLID_YX_avg = RecurrenceAnalysis.calculate_nlid(AR_HR_BW, AR_RP_BW)
print(f"NLID_XY_avg: {NLID_XY_avg}, NLID_YX_avg: {NLID_YX_avg}")
