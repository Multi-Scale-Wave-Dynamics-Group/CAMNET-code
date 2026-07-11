# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib
import sys

__version__ = "0.1.0"

from .utils.trainer import Trainer
from .utils.inferencer import Inferencer

# Checkpoints created before the CAMNET rename may contain a serialized
# ``makani.utils.YParams`` object. Alias only the modules needed to deserialize
# that metadata; the installed/source package itself remains named ``camnet``.
_utils_module = importlib.import_module("camnet.utils")
_yparams_module = importlib.import_module("camnet.utils.YParams")
sys.modules.setdefault("makani", sys.modules[__name__])
sys.modules.setdefault("makani.utils", _utils_module)
sys.modules.setdefault("makani.utils.YParams", _yparams_module)
