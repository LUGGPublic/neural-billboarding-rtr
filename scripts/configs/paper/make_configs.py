"""Writes the training configs of the paper into this folder: python make_configs.py

Dataset paths are relative to the repository root, where train.py is assumed to run from; train.py --dataset
overrides them.
"""

import os

TREES = ("broadleaf", "jacaranda", "othonna")
CLOUDS = ("cloud3", "cloud5", "cloud7")

TREE_MODELS = {
    "latent": "encoding = latent\nlatent_resolution = 512\nlatent_feature_dim = 8",
    "freq": "encoding = freq\nfreq_dim = 10",
    "sixway": "decoder = sixway\nbasis_resolution = 512",
    "sh1": "decoder = sh\nsh_order = 1\nbasis_resolution = 512",
    "sh2": "decoder = sh\nsh_order = 2\nbasis_resolution = 512",
}
CLOUD_MODELS = {
    "latent": "encoding = phi_plane\nphi_plane_resolution = 512\nphi_plane_phi_dim = 8\nphi_plane_feature_dim = 8",
    # Smaller latent textures for the comparison of quality against memory
    "latent256": "encoding = phi_plane\nphi_plane_resolution = 256\nphi_plane_phi_dim = 8\nphi_plane_feature_dim = 8",
    "latent128": "encoding = phi_plane\nphi_plane_resolution = 128\nphi_plane_phi_dim = 8\nphi_plane_feature_dim = 8",
    "latent64": "encoding = phi_plane\nphi_plane_resolution = 64\nphi_plane_phi_dim = 8\nphi_plane_feature_dim = 8",
    "latent32": "encoding = phi_plane\nphi_plane_resolution = 32\nphi_plane_phi_dim = 8\nphi_plane_feature_dim = 8",
    "latent16": "encoding = phi_plane\nphi_plane_resolution = 16\nphi_plane_phi_dim = 8\nphi_plane_feature_dim = 8",
    "latent8": "encoding = phi_plane\nphi_plane_resolution = 8\nphi_plane_phi_dim = 8\nphi_plane_feature_dim = 8",
    "sixway": "decoder = sixway\nbasis_resolution = 512\nbasis_phi_dim = 8",
    "sh1": "decoder = sh\nsh_order = 1\nbasis_resolution = 512\nbasis_phi_dim = 8",
    "sh2": "decoder = sh\nsh_order = 2\nbasis_resolution = 512\nbasis_phi_dim = 8",
}

TEMPLATE = """# {name}. Hidden layers and width are ignored by the basis (decoder) baselines.
[general]
device = cuda
dtype = float32
model = {kind}

[model]
{model}
hidden_layers = {layers}
layer_width = 64

[training]
epochs = 250
batch_size = 1000000
keep_on_device = true
learning_rate = {lr}
lr_step_size = 50
lr_step_gamma = 0.5
{rates}dataset = {dataset}
validation = 0.1
"""


def write(name, kind, model, layers, dataset):
    # Feature grids need a larger step than MLP weights, and the basis baselines, which are all grid, use 1e-2
    if "decoder" in model:
        lr, rates = "1e-2", ""
    elif "freq" in model:
        lr, rates = "1e-3", ""
    else:
        lr, rates = "1e-3", "encoding_learning_rate = 1e-2\n"
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, f"{name}.cfg"), "w", newline="\n") as file:
        file.write(TEMPLATE.format(
            name=name, kind=kind, model=model, layers=layers, dataset=dataset, lr=lr, rates=rates))


def dataset(asset):
    return f"data/{asset}/{asset}_train.pt"


for tree in TREES:
    for name, model in TREE_MODELS.items():
        write(f"{tree}_{name}", "tree", model, 3, dataset(tree))

for cloud in CLOUDS:
    for name, model in CLOUD_MODELS.items():
        if name != "latent128" and cloud != "cloud3":
            continue  # Latent sizes and baselines only on cloud3; the other clouds at 128
        # The phi slices wrap around (model.PhiPlaneEncoding)
        write(f"{cloud}_{name}", "cloud", model + "\nperiodic_phi = true", 4, dataset(cloud))
