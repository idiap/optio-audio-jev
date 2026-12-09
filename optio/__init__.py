# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""Optio-Audio-Jev: decisions about audio from option tokens.

Optio is a decision readout for audio language models: every option of a question is followed by an [OPT]
token, and the option whose [OPT] state best matches the state at the decision position is chosen. One small
readout serves choice, yes/no and rating questions with any number of options or levels.

    from optio import OptioModel
    model = OptioModel.from_pretrained("idiap/Optio-Qwen2-Audio-7B")
"""
__version__ = "1.0.0"


def __getattr__(name):  # lazy: importing optio does not load torch
    if name in ("OptioModel", "DecisionError"):
        from . import api
        return getattr(api, name)
    raise AttributeError(f"module optio has no attribute {name!r}")
