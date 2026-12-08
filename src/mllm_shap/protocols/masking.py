"""Masking and absence policy protocols.

@domain protocols
@see [[knowledge/architecture/protocols]]
"""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from ..domain.coalition import CoalitionMask
from ..domain.conversation import ConversationSnapshot
from ..domain.players import PlayerSet


class AbsencePolicy(Protocol):
    """Render absent players when building a masked snapshot view."""

    @property
    def name(self) -> str:
        """Return the registered absence-policy identifier."""

    def apply(
        self,
        snapshot: ConversationSnapshot,
        players: PlayerSet,
        mask: CoalitionMask,
    ) -> ConversationSnapshot:
        """Return a masked snapshot view for coalition evaluation."""


Fills = tuple[tuple[str, ...], ...]
"""Words a fill policy wrote for one coalition, one tuple per filled message."""


@runtime_checkable
class RecordsFills(Protocol):
    """Absence policy whose fills depend on the draw and are archived."""

    def apply_draw(
        self,
        snapshot: ConversationSnapshot,
        players: PlayerSet,
        mask: CoalitionMask,
        draw: int,
        fills: Sequence[Sequence[str]] | None = None,
    ) -> tuple[ConversationSnapshot, Fills]:
        """Render draw ``draw`` of a coalition and return it with its fills.

        Given ``fills`` (archived ones) are used instead of the filler.
        """
