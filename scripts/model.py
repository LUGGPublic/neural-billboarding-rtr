import struct
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

# tiny-cuda-nn is only needed for the hash grid encoding
try:
    import tinycudann as tcnn
except ImportError:
    tcnn = None


def hash_grid(n_input_dims, encoding_config):
    if tcnn is None:
        raise ImportError(
            "Hash grid encodings need the tiny-cuda-nn extension: https://github.com/NVlabs/tiny-cuda-nn"
        )
    return tcnn.Encoding(n_input_dims=n_input_dims, encoding_config=encoding_config)


class FreqEnc(nn.Module):
    """Frequency encoding of the uv coordinates (Equation 3 in the paper), concatenated with the raw inputs."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        scaled = torch.pi * x[:, :2]
        freqs = 2 ** torch.linspace(0.0, self.dim - 1.0, self.dim, device=scaled.device)
        scaled = scaled[..., None] * freqs
        scaled = scaled.view(*scaled.shape[:-2], -1)
        encoded = torch.sin(torch.cat([scaled, scaled + torch.pi / 2.0], dim=-1))
        return torch.cat([encoded, x], dim=-1)


class Exp3(nn.Module):

    def forward(self, x):
        return torch.exp(x - 3.0)


def periodic_phi(config):
    """Whether the phi slices of a config's latent texture wrap around (see PhiPlaneEncoding). Defaults to false."""
    return config["model"].get("periodic_phi", "false").lower() in ("true", "yes", "1")


class PhiPlaneEncoding(nn.Module):
    """A latent texture over (u, v) with phi_dim slices over the azimuth phi in [0, 1).

    Periodic: slice k is at phi = (k + 0.5) / phi_dim, and the last slice interpolates with the first across the wrap,
    like REPEAT addressing. Not periodic: the slices span phi = 0 to 1 with clamping. The uv axes use
    align_corners=True. The foliage latent texture is this encoding with a single slice.
    """

    def __init__(self, resolution, phi_dim, feature_dim, periodic=False):
        super().__init__()
        if isinstance(resolution, int):
            H = W = resolution
        else:
            H, W = resolution

        self.H = H
        self.W = W
        self.phi_dim = phi_dim
        self.feature_dim = feature_dim
        self.periodic = periodic

        self.plane = nn.Parameter(torch.randn(1, feature_dim, phi_dim, H, W) * 0.01)

    def forward(self, positions, phi):
        """
        positions: (N, 2) with coordinates (u, v) each in [0, 1].
        phi: (N,) with the normalized azimuth in [0, 1].
        """
        assert positions.dim() == 2 and positions.shape[1] == 2
        N = positions.shape[0]
        pos = positions.clamp(0.0, 1.0)
        plane = self.plane

        u = (pos[:, 0] * 2.0 - 1.0).view(1, N, 1, 1)
        v = (pos[:, 1] * 2.0 - 1.0).view(1, N, 1, 1)
        if self.periodic:
            # Pad with a copy of the last slice before the first and of the first after the last, so that sampling
            # interpolates across the wrap. Slice k of the D slices is index k + 1 of the D + 2 padded ones, which
            # align_corners=True puts at -1 + 2 (k + 1) / (D + 1).
            D = plane.shape[2]
            plane = torch.cat([plane[:, :, -1:], plane, plane[:, :, :1]], dim=2)
            index = torch.remainder(phi, 1.0) * D + 0.5  # Padded index, in [0.5, D + 0.5]
            p = (index / (D + 1) * 2.0 - 1.0).view(1, N, 1, 1)
        else:
            p = (phi * 2.0 - 1.0).view(1, N, 1, 1)

        grid = torch.cat([u, v, p], dim=-1).view(1, N, 1, 1, 3)
        sample = F.grid_sample(plane, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return sample.view(self.feature_dim, N).transpose(0, 1).contiguous()


def view_phi(view):
    """Azimuth of a view direction stored in [0, 1] (as in the packed datasets), normalized to [0, 1]."""
    return torch.atan2(view[:, 1] - 0.5, view[:, 0] - 0.5) / (2 * torch.pi) + 0.5


def mlp_layers(n_inputs, width, hidden_layers, n_outputs):
    """linear1, relu1, ..., linear<hidden_layers + 1>: hidden_layers ReLU layers of the given width."""
    layers = OrderedDict()
    layers["linear1"] = nn.Linear(n_inputs, width)
    layers["relu1"] = nn.ReLU()
    i = 2
    while i < hidden_layers + 1:
        layers[f"linear{i}"] = nn.Linear(width, width)
        layers[f"relu{i}"] = nn.ReLU()
        i += 1
    layers[f"linear{i}"] = nn.Linear(width, n_outputs)
    return layers


class EncodedMLP(nn.Module):
    """An MLP on an encoding of the billboard's uv coordinates, plus inputs that are passed through unencoded.

    Encodings (config key [model] encoding):
        identity   raw uv
        freq       frequency encoding, freq_dim
        hash       multiresolution hash grid (tiny-cuda-nn), hash_*
        phi_plane  latent texture with slices over the view azimuth (clouds), phi_plane_*, periodic_phi
        latent     latent texture with a single slice (foliage), latent_*
    """

    def __init__(self, config, other_inputs, outputs, final_activation=None):
        super().__init__()
        model = config["model"]
        self.encoding = model["encoding"]

        encoded_input_count = 2
        if self.encoding == "identity":
            self.input_enc = nn.Identity()
        elif self.encoding == "freq":
            self.freq_dim = int(model["freq_dim"])
            encoded_input_count += 4 * self.freq_dim
            self.input_enc = FreqEnc(self.freq_dim)
        elif self.encoding == "hash":
            self.encoding_config = {
                "otype": "HashGrid",
                "n_levels": int(model["hash_n_levels"]),
                "n_features_per_level": int(model["hash_n_features_per_level"]),
                "log2_hashmap_size": int(model["hash_log2_hashmap_size"]),
                "base_resolution": int(model["hash_base_resolution"]),
                "per_level_scale": float(model["hash_per_level_scale"]),
            }
            self.input_enc = hash_grid(2, self.encoding_config)
            encoded_input_count = self.encoding_config["n_levels"] * self.encoding_config["n_features_per_level"]
        elif self.encoding == "phi_plane":
            self.input_enc = PhiPlaneEncoding(
                resolution=int(model["phi_plane_resolution"]),
                phi_dim=int(model["phi_plane_phi_dim"]),
                feature_dim=int(model["phi_plane_feature_dim"]),
                periodic=periodic_phi(config),
            )
            encoded_input_count = int(model["phi_plane_feature_dim"])
        elif self.encoding == "latent":
            self.input_enc = PhiPlaneEncoding(
                resolution=int(model["latent_resolution"]),
                phi_dim=1,
                feature_dim=int(model["latent_feature_dim"]),
            )
            encoded_input_count = int(model["latent_feature_dim"])
        else:
            raise ValueError(f"Unknown encoding '{self.encoding}'")

        layers = mlp_layers(
            encoded_input_count + other_inputs, int(model["layer_width"]), int(model["hidden_layers"]), outputs
        )
        if final_activation is not None:
            layers["exp3"] = final_activation
        self.network = nn.Sequential(layers)

    def encode(self, uv, phi):
        if self.encoding in ("phi_plane", "latent"):
            return self.input_enc(uv, phi).to(uv.dtype)
        return self.input_enc(uv).to(uv.dtype)

    def save(self, filename):
        """Write the .mlp file read by MLP.cpp."""
        content = bytearray()

        # Encoding header: 0 identity, 1 freq, 2 hash grid, 4 latent texture, 5 latent texture periodic in phi
        if self.encoding == "identity":
            content.extend(struct.pack("I", 0))
        elif self.encoding == "freq":
            content.extend(struct.pack("II", 1, self.freq_dim))
        elif self.encoding == "hash":
            content.extend(struct.pack("I", 2))
            content.extend(struct.pack("I", self.encoding_config["n_levels"]))
            content.extend(struct.pack("I", self.encoding_config["n_features_per_level"]))
            content.extend(struct.pack("I", self.encoding_config["log2_hashmap_size"]))
            content.extend(struct.pack("I", self.encoding_config["base_resolution"]))
            content.extend(struct.pack("f", self.encoding_config["per_level_scale"]))

            params = self.input_enc.params.detach().cpu().numpy()
            content.extend(struct.pack("I", len(params)))
            content.extend(params.astype("float32").tobytes())
        else:
            content.extend(struct.pack("I", 5 if self.input_enc.periodic else 4))
            content.extend(struct.pack("III", self.input_enc.H, self.input_enc.phi_dim, self.input_enc.feature_dim))
            plane = self.input_enc.plane.detach().cpu().numpy()
            # (1, C, phi_dim, H, W) -> (phi_dim, H, W, C), the order MLP.cpp reads the plane in
            plane = plane.squeeze(0).transpose(1, 2, 3, 0)
            content.extend(plane.astype("float32").tobytes())

        # The remaining parameters are the layers' weights and biases
        encoding_params = ("input_enc.params", "input_enc.plane")
        layer_params = [(name, p) for name, p in self.named_parameters() if name not in encoding_params]

        content.extend(struct.pack("I", len(layer_params) // 2))
        for name, param in layer_params:
            for dim in param.size():
                content.extend(struct.pack("I", dim))
            content.extend(param.data.to("cpu").numpy().astype("float32").tobytes())

        with open(filename, "wb") as file:
            file.write(content)


class CloudModel(EncodedMLP):
    """RGBA of a cloud billboard from its uv coordinates, the view direction and the light direction."""

    def __init__(self, config):
        super().__init__(config, other_inputs=6, outputs=4, final_activation=Exp3())  # View and light direction

    def forward(self, data):
        uv, light, view = data
        enc = self.encode(uv, view_phi(view))
        return self.network(torch.cat([enc, view, light], dim=-1))


class TreeModel(EncodedMLP):
    """RGB residual on the diffuse shading of a foliage billboard, from its uv coordinates, the light direction and
    the diffuse shading."""

    def __init__(self, config):
        super().__init__(config, other_inputs=6, outputs=3)  # Light direction and diffuse colour

    def forward(self, data):
        uv, light, diffuse = data
        enc = self.encode(uv, torch.zeros_like(uv[:, 0]))  # Single slice, any phi
        return self.network(torch.cat([enc, light, diffuse], dim=-1))


def sixway_basis(d):
    """Clamped cosine weights of the six axis directions, as in six-way lightmaps for billboarded effects."""
    return torch.cat([d.clamp(min=0.0), (-d).clamp(min=0.0)], dim=-1)


def sh_basis(d, order):
    """Real spherical harmonics up to the given order (band), (order + 1)^2 functions."""
    x, y, z = d[:, 0:1], d[:, 1:2], d[:, 2:3]
    bands = [0.282095 * torch.ones_like(x)]
    if order >= 1:
        bands += [0.488603 * y, 0.488603 * z, 0.488603 * x]
    if order >= 2:
        bands += [
            1.092548 * x * y,
            1.092548 * y * z,
            0.315392 * (3.0 * z * z - 1.0),
            1.092548 * x * z,
            0.546274 * (x * x - y * y),
        ]
    if order >= 3:
        bands += [
            0.590044 * y * (3.0 * x * x - y * y),
            2.890611 * x * y * z,
            0.457046 * y * (5.0 * z * z - 1.0),
            0.373176 * z * (5.0 * z * z - 3.0),
            0.457046 * x * (5.0 * z * z - 1.0),
            1.445306 * z * (x * x - y * y),
            0.590044 * x * (x * x - 3.0 * y * y),
        ]
    if order > 3:
        raise ValueError(f"Spherical harmonics up to order 3 are supported, not {order}")
    return torch.cat(bands, dim=-1)


class BasisModel(nn.Module):
    """Non-neural baseline: the latent texture stores per-texel coefficients of a fixed basis over the light direction
    (six-way lightmap or spherical harmonics), and the colour is their dot product with the basis. For foliage the
    output is a residual on the diffuse shading, as in TreeModel.

    Config: [model] decoder = sixway | sh, sh_order, basis_resolution, and for clouds basis_phi_dim.
    """

    def __init__(self, config):
        super().__init__()
        self.tree = config["general"]["model"] == "tree"
        self.channels = 3 if self.tree else 4
        self.decoder = config["model"]["decoder"]
        if self.decoder == "sixway":
            self.basis = sixway_basis
            self.basis_size = 6
        elif self.decoder == "sh":
            order = int(config["model"]["sh_order"])
            self.basis = lambda d: sh_basis(d, order)
            self.basis_size = (order + 1) ** 2
        else:
            raise ValueError(f"Unknown decoder '{self.decoder}' for a basis model")

        self.input_enc = PhiPlaneEncoding(
            resolution=int(config["model"]["basis_resolution"]),
            phi_dim=1 if self.tree else int(config["model"]["basis_phi_dim"]),
            feature_dim=self.basis_size * self.channels,
            periodic=periodic_phi(config),
        )

    def forward(self, data):
        if self.tree:
            uv, light, _ = data
            phi = torch.zeros_like(uv[:, 0])
        else:
            uv, light, view = data
            phi = view_phi(view)

        coefficients = self.input_enc(uv, phi).view(-1, self.channels, self.basis_size)
        direction = light * 2.0 - 1.0  # Back from [0, 1]; the sign convention does not matter to a full basis
        direction = direction / (direction.norm(dim=-1, keepdim=True) + 1e-8)
        return (coefficients * self.basis(direction)[:, None, :]).sum(-1)

    def save(self, filename):
        # The renderer has no shader for the baselines; evaluate them with metrics.py
        print(f"Basis models are not exported, skipping {filename}")


def build_model(config):
    """The model a config describes."""
    if config["model"].get("decoder", "mlp") != "mlp":
        return BasisModel(config)
    if config["general"].get("model", "cloud") == "tree":
        return TreeModel(config)
    return CloudModel(config)
