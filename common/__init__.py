"""
Shared helpers used by the chapter scripts.

Every chapter script adds the book folder to `sys.path` so it can do:

    from common import get_device, make_image_dataset, train, ...

Nothing magical lives here — each helper is a small, commented function
that was first written out in full inside a chapter (mostly Chapter 2).
"""

from common.utils import (
    BOOK_ROOT,
    DATA_ROOT,
    get_device,
    outputs_dir,
    set_seed,
    count_parameters,
    try_import_matplotlib,
)
from common.image_data import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    CLASSES,
    make_image_dataset,
    get_image_loaders,
    draw_cat,
    draw_fish,
)
from common.training import train, evaluate, accuracy
