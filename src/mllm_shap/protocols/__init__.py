"""Protocol contracts for pipeline plugins.

@domain protocols
@see [[knowledge/architecture/protocols]]
"""

from .backend import (
    GenerationResult,
    GenerativeBackend,
    ProducesMedia,
    SupportsAclose,
    SupportsKvCache,
    SupportsLogprobs,
    SupportsTeacherForcing,
)
from .embedding import EmbeddingProvider
from .estimand import EstimandAggregator
from .estimator import EstimatorStrategy, ProvidesStandardErrors, TwoPhaseEstimator
from .masking import AbsencePolicy, Fills, RecordsFills
from .partition import PlayerPartitioner
from .plugin import DeclaresPluginOptions, PluginOptions
from .value import (
    DeclaresValueInfo,
    FittableValueFunction,
    PreparesScores,
    RequiresEmbeddings,
    RequiresLogprobs,
    RequiresTeacherForcing,
    ValueFunction,
    ValueInfo,
)

__all__ = [
    "AbsencePolicy",
    "DeclaresPluginOptions",
    "DeclaresValueInfo",
    "EmbeddingProvider",
    "EstimandAggregator",
    "EstimatorStrategy",
    "Fills",
    "FittableValueFunction",
    "GenerationResult",
    "GenerativeBackend",
    "PlayerPartitioner",
    "PluginOptions",
    "PreparesScores",
    "ProducesMedia",
    "ProvidesStandardErrors",
    "RecordsFills",
    "RequiresEmbeddings",
    "RequiresLogprobs",
    "RequiresTeacherForcing",
    "SupportsAclose",
    "SupportsKvCache",
    "SupportsLogprobs",
    "SupportsTeacherForcing",
    "TwoPhaseEstimator",
    "ValueFunction",
    "ValueInfo",
]
