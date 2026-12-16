from typing import TYPE_CHECKING

from transformers.utils import _LazyModule

_import_structure = {
    "configuration_hydrodiff": ["HydroDiffConfig", "HYDRODIFF_PRESETS"],
    "modeling_hydrodiff": [
        "HydroDiffPreTrainedModel",
        "HydroDiffModel",
        "HydroDiffForImageGeneration",
        "HydroDiffTokenCache",
        "HydroDiffModelOutput",
        "HydroDiffOutput",
        "HydroDiffGenerationOutput",
        "patchify",
        "unpatchify",
        "register_hydrodiff_auto_classes",
    ],
    "optimization_hydrodiff": ["Muon", "build_optimizers", "lr_factor", "set_lr_factor", "newton_schulz"],
    "pipeline_hydrodiff": [
        "HydroDiffPipeline",
        "HydroDiffPipelineOutput",
        "export_to_gif",
        "pil_to_tensor",
        "tensor_to_pil",
    ],
}


if TYPE_CHECKING:
    from .configuration_hydrodiff import *
    from .modeling_hydrodiff import *
    from .optimization_hydrodiff import *
    from .pipeline_hydrodiff import *
else:
    import sys

    _file = globals()["__file__"]
    sys.modules[__name__] = _LazyModule(__name__, _file, _import_structure, module_spec=__spec__)
