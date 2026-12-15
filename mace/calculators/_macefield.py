"""Device-aware deserialization of MACEField checkpoints."""

import io
import pickle
from types import SimpleNamespace

import torch
from e3nn.util.codegen import CodeGenMixin


def load_macefield_model(path, device) -> torch.nn.Module:
    """Load a trusted full model, including e3nn's nested TorchScript archives.

    e3nn 0.4.4 calls torch.jit.load without map_location inside __setstate__.
    MH-1 contains CUDA archives, so torch.load(map_location="cpu") alone still
    requires a GPU. Scope the remapping to this unpickler, leaving concurrent
    loads and torch.jit.load itself untouched.
    """

    class DeviceUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            cls = super().find_class(module, name)
            if getattr(cls, "__setstate__", None) is not CodeGenMixin.__setstate__:
                return cls

            class Remapped(cls):
                def __setstate__(self, state):
                    # pylint: disable=attribute-defined-outside-init
                    # Restore the original type for isinstance, export and
                    # re-saving. Delegate everything except the JIT buffers.
                    self.__class__ = cls
                    buffers = state.pop("__codegen__", None)
                    cls.__setstate__(self, state)
                    if buffers is not None:
                        for key, data in buffers.items():
                            submodule = torch.jit.load(
                                io.BytesIO(data), map_location=device
                            )
                            setattr(self, key, submodule)
                        self.__codegen__ = list(buffers)

            return Remapped

    loader = SimpleNamespace(
        __name__="pickle", Unpickler=DeviceUnpickler, load=pickle.load
    )
    return torch.load(
        path, map_location=device, weights_only=False, pickle_module=loader
    )
