"""The SDK's ParamsForm with CytoMetrics' units and channel pickers.

Size parameters (unit "length" or "area") are shown in µm / µm² (px / px²
when uncalibrated) and handed to the segmenter in pixels.
"""

from __future__ import annotations

from karcytics_sdk.plugin import ParamsForm as _SdkParamsForm

from ..analysis.units import area_unit, effective_scale, length_unit


class ParamsForm(_SdkParamsForm):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.set_scale(0.0)  # uncalibrated until the panel knows the image's scale

    def set_scale(self, scale: float) -> None:
        """Relabel size controls in µm or px. The numbers the user typed are kept."""
        eff = effective_scale(scale)
        units = {"length": (length_unit(scale), eff), "area": (area_unit(scale), eff**2)}
        self.set_unit_display(lambda unit: units.get(unit, (unit, 1.0)))

    def set_channels(self, names: list[str]) -> None:
        """Offer `names` in every channel picker, keeping each picker's choice if it still exists."""
        self.set_options("channel", names)
