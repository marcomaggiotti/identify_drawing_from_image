"""Small helpers shared by the web UI's tabs."""

from __future__ import annotations


class Components:
    """A bag of Gradio components, reachable by name (``c.image``, ``c.go``...).

    Each tab builds its layout once and hands the bag to its event handlers, so the layout code
    and the handlers stay apart and the handlers name the components they use instead of
    passing a dozen variables around.
    """

    def __init__(self, **components):
        """Keep the components under their names."""
        self.__dict__.update(components)

    def pick(self, *names: str) -> list:
        """The named components, in that order (for an event's inputs or outputs)."""
        return [getattr(self, n) for n in names]
