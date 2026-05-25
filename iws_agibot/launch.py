"""IWS training launcher with AgibotWorldDataset registered.

Patches `LatentDynExperiment.compatible_datasets` to include
`agibot_world_dataset=AgibotWorldDataset` before delegating to IWS's main.py.

Usage (via scripts/03_train.sh, do not invoke directly without env):
    PYTHONPATH=$PROJECT_DIR:$PROJECT_DIR/third_party/interactive_world_sim \\
    python -m iws_agibot.launch dataset=agibot_world ...
"""
from __future__ import annotations

import os
import sys

# 1) register AgibotWorldDataset with IWS experiment registry
from interactive_world_sim.experiments.exp_latent_dyn import LatentDynExperiment
from iws_agibot.agibot_world_dataset import AgibotWorldDataset

LatentDynExperiment.compatible_datasets["agibot_world"] = AgibotWorldDataset

# 2) invoke IWS's main() with hydra. We delegate by importing main.py from third_party.
THIRD_PARTY_IWS = os.path.join(os.environ["PROJECT_DIR"], "third_party", "interactive_world_sim")
if THIRD_PARTY_IWS not in sys.path:
    sys.path.insert(0, THIRD_PARTY_IWS)

# IWS main.py is at the repo root, run via importlib so __name__ == "__main__"
import runpy  # noqa: E402

if __name__ == "__main__":
    # Hydra reads CLI from sys.argv; pass through unchanged.
    # Set CWD so relative paths in IWS configs resolve.
    os.chdir(THIRD_PARTY_IWS)
    runpy.run_path(os.path.join(THIRD_PARTY_IWS, "main.py"), run_name="__main__")
