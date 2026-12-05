# -*- coding: utf-8 -*-
"""mechanisms/__init__.py — Registro de mecanismos de reparación."""

from .sr import mechanism_sr
from .raft import mechanism_raft
from .ens import mechanism_ens
from .cao import mechanism_cao
from .ale import mechanism_ale
from .ana import mechanism_ana
from .sr_rescale import mechanism_sr_rescale


MECHANISMS = {
    "SR": mechanism_sr,
    "RAFT": mechanism_raft,
    "ENS": mechanism_ens,
    "CAO": mechanism_cao,
    "ALE": mechanism_ale,
    "ANA": mechanism_ana,
    "SR-RS": mechanism_sr_rescale,
}
