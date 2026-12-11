# Vendored from supervision 0.30.6, supervision/tracker/byte_tracker/utils.py (MIT, see LICENSE).
"""Track id counter of the vendored ByteTrack."""


class IdCounter:
    """Hands out increasing ids from start_id, -1 meaning no id yet."""

    def __init__(self, start_id: int = 0) -> None:
        self.start_id = start_id
        if self.start_id <= self.NO_ID:
            raise ValueError(f"start_id must be greater than {self.NO_ID}")
        self.reset()

    def reset(self) -> None:
        """Restart at start_id."""
        self._id = self.start_id

    def new_id(self) -> int:
        """The current id, then count up."""
        returned_id = self._id
        self._id += 1
        return returned_id

    @property
    def NO_ID(self) -> int:  # pylint: disable=invalid-name
        """The id of a track that has none yet."""
        return -1
