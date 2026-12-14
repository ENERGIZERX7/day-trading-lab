def registry():
    """name -> Strategy class, for every implemented family."""
    from .orb import ORB
    return {c.name: c for c in (ORB,)}
