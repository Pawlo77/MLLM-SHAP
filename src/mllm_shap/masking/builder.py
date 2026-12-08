"""View-based masked snapshots with structural sharing.

@domain masking
@see [[knowledge/architecture/masking]]
@tested-by [[tests/masking/test_builder.py]]
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..domain.coalition import CoalitionMask
from ..domain.conversation import ConversationSnapshot
from ..domain.players import PlayerSet
from ..protocols.masking import AbsencePolicy, Fills, RecordsFills
from .codec import MaskCodec


@dataclass(frozen=True, slots=True)
class MaskedSnapshot:
    """Shared view over a conversation snapshot and coalition mask."""

    base: ConversationSnapshot
    """Underlying snapshot shared across coalition evaluations."""

    players: PlayerSet
    """Ordered players aligned with the coalition mask."""

    mask: CoalitionMask
    """Presence mask selecting which players remain in the coalition."""

    policy_name: str
    """Registered absence-policy identifier used to render the view."""

    draw: int = 0
    """Index of the coalition's sample; fill policies draw one fill per index."""

    def __post_init__(self) -> None:
        """Check that the mask matches the players."""
        self.mask.validate_against(self.players)

    @property
    def base_snapshot_id(self) -> str:
        """Return the shared base snapshot identifier."""
        return self.base.snapshot_id

    @property
    def mask_hash(self) -> int:
        """Return a stable hash for the coalition mask."""
        return MaskCodec.hash_mask(self.mask.present)


class MaskBuilder:
    """Build masked snapshot views without copying the base conversation."""

    def __init__(
        self, policy: AbsencePolicy, policy_options: Mapping[str, object] | None = None
    ) -> None:
        """Render coalitions with ``policy`` set up with ``policy_options``."""
        self._policy = policy
        self._policy_options = dict(policy_options or {})

    @property
    def policy_name(self) -> str:
        """Return the configured absence-policy identifier."""
        return self._policy.name

    @property
    def policy_options(self) -> Mapping[str, object]:
        """Return the policy's non-default options, which coalition keys hash."""
        return self._policy_options

    def view(
        self,
        snapshot: ConversationSnapshot,
        players: PlayerSet,
        mask: CoalitionMask,
        draw: int = 0,
    ) -> MaskedSnapshot:
        """Create a masked view that shares ``snapshot`` across coalitions."""
        mask.validate_against(players)
        return MaskedSnapshot(
            base=snapshot,
            players=players,
            mask=mask,
            policy_name=self._policy.name,
            draw=draw,
        )

    def render(self, masked: MaskedSnapshot) -> ConversationSnapshot:
        """Materialize a coalition-specific conversation snapshot."""
        return self.render_with_fills(masked)[0]

    def render_with_fills(
        self, masked: MaskedSnapshot, fills: Sequence[Sequence[str]] | None = None
    ) -> tuple[ConversationSnapshot, Fills]:
        """Materialize a coalition and return the words a fill policy wrote.

        Archived ``fills`` replace the filler; policies that write no fills
        return ``()``.
        """
        if masked.policy_name != self._policy.name:
            msg = (
                f"masked view policy {masked.policy_name!r} does not match "
                f"builder policy {self._policy.name!r}"
            )
            raise ValueError(msg)
        if isinstance(self._policy, RecordsFills):
            return self._policy.apply_draw(
                masked.base, masked.players, masked.mask, masked.draw, fills
            )
        return self._policy.apply(masked.base, masked.players, masked.mask), ()
