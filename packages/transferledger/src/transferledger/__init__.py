"""transferledger: readable equations from tabular data, and which parts of a model still
hold under a named shift."""

from .baselines import AsProbability, Bounded, ThresholdRule, baseline_status, field_baselines
from .ceiling import Ceiling, unit_ceiling
from .curves import KANAdditive, ModelCurves, SplineAdditive
from .detection import Detection, detectable
from .forms import FORMS, Form, Piece, match_curve, register_form
from .identity import IdentityModel
from .known import KnownRows, known_rows
from .learning import LearningCurve, backtest, learning_curve
from .ledger import Ledger, transfer_ledger
from .model import PieceModel
from .preflight import Preflight, preflight
from .shifts import BeyondRange, ForwardInTime, NewGroups, Reference, Shift, Splitter
from .truth import scorecard

__version__ = "0.4.0"
__all__ = [
    "transfer_ledger", "Ledger", "learning_curve", "LearningCurve", "backtest", "detectable", "Detection", "unit_ceiling", "Ceiling", "known_rows", "KnownRows", "IdentityModel", "preflight", "Preflight", "PieceModel", "SplineAdditive", "KANAdditive", "ModelCurves", "Form", "Piece", "FORMS",
    "register_form", "match_curve", "Shift", "Reference", "NewGroups", "ForwardInTime",
    "BeyondRange", "Splitter", "scorecard", "field_baselines", "baseline_status", "ThresholdRule",
    "AsProbability", "Bounded",
]  # fmt: skip
