"""Reproducible Oracle Demos for RoboRookie (5 search + 2 manipulation tasks).

Each task module drives the decoupled HTTP environment server (`roborookie/env_server.py`)
exclusively via real-physics atomic `move_arm` / `observe` / `done` calls (with `--track privileged`
`get_privileged_state()` queries for object coordinates) and verifies `BlackBoxVerifier` = `SUCCESS`.
"""
from .cabinet_gold import run_cabinet_gold
from .cat_litter import run_cat_litter
from .foam_parcel import run_foam_parcel
from .valet_tokens import run_valet_tokens
from .fruit_basket import run_fruit_basket
from .luban_lock import run_luban_lock
from .interlocked_claws import run_interlocked_claws

ORACLE_RUNNERS = {
    "cabinet_gold": run_cabinet_gold,
    "cat_litter": run_cat_litter,
    "foam_parcel": run_foam_parcel,
    "valet_tokens": run_valet_tokens,
    "fruit_basket": run_fruit_basket,
    "luban_lock": run_luban_lock,
    "interlocked_claws": run_interlocked_claws,
}

__all__ = [
    "ORACLE_RUNNERS",
    "run_cabinet_gold",
    "run_cat_litter",
    "run_foam_parcel",
    "run_valet_tokens",
    "run_fruit_basket",
    "run_luban_lock",
    "run_interlocked_claws",
]
