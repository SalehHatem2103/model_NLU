"""
Patch torchvision to avoid the nms operator issue on Python 3.15.
This must be imported BEFORE transformers (which imports torchvision internally).
"""
import sys
import types
import importlib.util

# Create a mock InterpolationMode enum class
class MockInterpolationMode:
    NEAREST = "nearest"
    BOX = "box"
    BILINEAR = "bilinear"
    HAMMING = "hamming"
    BICUBIC = "bicubic"
    LANCZOS = "lanczos"

# Create a mock functional module for v2
class MockFunctional:
    @staticmethod
    def pil_to_tensor(img):
        return img
    @staticmethod
    def to_dtype(tensor, dtype, scale=False):
        return tensor

# Create a minimal torchvision stub BEFORE torchvision is imported
# This prevents the problematic _meta_registrations from running
torchvision_stub = types.ModuleType("torchvision")
torchvision_stub.__spec__ = importlib.util.spec_from_loader("torchvision", loader=None)
torchvision_stub.__path__ = []

torchvision_stub.transforms = types.ModuleType("torchvision.transforms")
torchvision_stub.transforms.__spec__ = importlib.util.spec_from_loader("torchvision.transforms", loader=None)
torchvision_stub.transforms.InterpolationMode = MockInterpolationMode

# Add v2 submodule
torchvision_stub.transforms.v2 = types.ModuleType("torchvision.transforms.v2")
torchvision_stub.transforms.v2.functional = MockFunctional()

# Register stubs in sys.modules to prevent actual torchvision import
sys.modules["torchvision"] = torchvision_stub
sys.modules["torchvision.transforms"] = torchvision_stub.transforms
sys.modules["torchvision.transforms.v2"] = torchvision_stub.transforms.v2
sys.modules["torchvision.transforms.v2.functional"] = torchvision_stub.transforms.v2.functional
sys.modules["torchvision._meta_registrations"] = types.ModuleType("torchvision._meta_registrations")

# Now patch torch.library.register_fake to skip nms
import torch
_original_register_fake = torch.library.register_fake

def _patched_register_fake(*args, **kwargs):
    # Handle both positional and keyword arguments
    op_name = args[0] if args else kwargs.get('op_name', kwargs.get('name', ''))
    if op_name == "torchvision::nms":
        # Skip registering fake for nms - it doesn't exist in this torchvision build
        return lambda f: f
    return _original_register_fake(*args, **kwargs)

torch.library.register_fake = _patched_register_fake