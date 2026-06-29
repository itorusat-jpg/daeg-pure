"""
Copyright (c) 2026 Pavlov Kirill Leonidovich <itorusat@gmail.com>
All rights reserved. Proprietary and confidential.
Unauthorized use, copying or distribution is strictly prohibited.
See LICENSE file for details.

DAEG PURE — φ-гармонический оптимизатор.
"""
from daeg.core import DAEGOptimizer
from daeg.configs import CONFIG_DEFAULT, CONFIG_MASTER
from daeg._constants import PHI, PHI_INV, PHI_SQ

__version__ = "1.0.0"
__author__  = "Павлов Кирилл Леонидович"
__all__ = ["DAEGOptimizer", "CONFIG_DEFAULT", "CONFIG_MASTER", "PHI", "PHI_INV", "PHI_SQ"]
