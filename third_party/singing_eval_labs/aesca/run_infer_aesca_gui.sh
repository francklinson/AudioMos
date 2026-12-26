# Copyright (c) 2026 CyberAgent, Inc.
# This source code is licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

#!/bin/bash

# Export PYTHONPATH to include rational_kat_cu
export PYTHONPATH="$PYTHONPATH:$(pwd)/rational_kat_cu"

# Execute the inference script with GUI
uv run python infer_aesca_gui.py