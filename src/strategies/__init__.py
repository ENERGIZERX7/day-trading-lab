def registry():
    """name -> Strategy class, for every implemented family."""
    from .orb import ORB
    from .families import (GapGo, MAMomentum, MeanReversion, TimeOfDay, VolumeSpike,
                           VWAPReversion, VWAPTrend)
    return {c.name: c for c in (ORB, VWAPReversion, VWAPTrend, GapGo, MeanReversion,
                                MAMomentum, TimeOfDay, VolumeSpike)}
