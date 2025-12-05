"""
Patch module for PyTorch 2.6+ compatibility with YOLOv8
This must be imported before any ultralytics imports
"""
import torch

# Patch torch.load to use weights_only=False for YOLO models
# This is safe because YOLO models are from trusted source (Ultralytics)
_original_load = torch.load

def _patched_load(*args, **kwargs):
    """Patched torch.load that uses weights_only=False for compatibility."""
    # If weights_only is not specified, set it to False for YOLO model compatibility
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)

# Apply patch
torch.load = _patched_load

# Also configure safe globals if available
try:
    import ultralytics.nn.tasks
    if hasattr(torch.serialization, 'add_safe_globals'):
        torch.serialization.add_safe_globals([
            ultralytics.nn.tasks.DetectionModel,
        ])
        # Add other common ultralytics classes
        for attr_name in dir(ultralytics.nn.tasks):
            attr = getattr(ultralytics.nn.tasks, attr_name)
            if isinstance(attr, type) and hasattr(attr, '__module__'):
                if attr.__module__.startswith('ultralytics'):
                    try:
                        torch.serialization.add_safe_globals([attr])
                    except:
                        pass
except (ImportError, AttributeError):
    pass

