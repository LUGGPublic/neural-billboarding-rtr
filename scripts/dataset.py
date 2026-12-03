import math

import torch
import torch.utils.data

from pack_dataset import PACKED_FORMAT


class RandomPermutation:
    """A random bijection on [0, n), evaluated for a batch of positions at a time without being stored.

    torch.randperm needs memory for the whole permutation, which is too much for the ~500M samples of a dataset. This
    is a Feistel network on pairs in [0, a) x [0, b), with a * b just above n, so it costs a few integer operations
    per position. Values that land in [n, a * b) are cycle-walked.
    """

    ROUNDS = 6  # Even, so the halves end up back in [0, a) x [0, b)

    def __init__(self, n):
        self.n = n
        self.a = math.isqrt(n - 1) + 1 if n > 1 else 1  # ceil(sqrt(n))
        self.b = -(-n // self.a)
        # From the global generator, so torch.manual_seed makes the split and the order reproducible
        self.keys = torch.randint(0, 2**31 - 1, (self.ROUNDS,), device="cpu").tolist()

    @staticmethod
    def _round(r, key):
        # An integer hash kept below 2^63 at every step: r ^ key is below 2^31, the multiplier below 2^27
        h = ((r ^ key) * 0x45D9F3B) & 0xFFFFFFFF
        h = ((h ^ (h >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
        return h ^ (h >> 16)

    def _encrypt(self, x):
        left, right = x // self.b, x % self.b
        moduli = (self.a, self.b)
        for i, key in enumerate(self.keys):
            left, right = right, (left + self._round(right, key)) % moduli[i % 2]
        return left * self.b + right

    def __call__(self, positions):
        x = self._encrypt(positions)
        # Cycle-walking: re-encrypt values >= n until they fall inside [0, n)
        outside = torch.nonzero(x >= self.n).squeeze(-1)
        while outside.numel() > 0:
            walked = self._encrypt(x[outside])
            x[outside] = walked
            outside = outside[walked >= self.n]
        return x


class _PackedDataset(torch.utils.data.Dataset):
    """Batches of a file written by pack_dataset.py, served by indexing tensors kept on the dataset device.

    Only the colour is stored per sample. The per image values are looked up by the image a sample belongs to
    and the uv is worked out from its pixel, both of which follow from its row, since rows are image major.
    """

    def __init__(self, config, evaluate=False):
        self.config = config
        self.evaluate = evaluate

        path = config["training"]["dataset"]
        if not path.endswith(".pt"):
            raise ValueError("Packed dataset file must be a .pt file.")

        # Memory mapped, so the file is read from the file cache as it is used rather than copied into the
        # process whole first
        blob = torch.load(path, mmap=True)
        if blob.get("format") != PACKED_FORMAT:
            raise ValueError(f"{path} is not a dataset written by pack_dataset.py")

        self.resolution = blob["resolution"]
        self.H, self.W = int(self.resolution[0]), int(self.resolution[1])
        self.pixels_per_image = self.H * self.W

        self.device = config["general"]["dataset_device"]
        color = blob["color"]
        total = color.shape[0]

        # Reduce to fraction if requested. The kept rows are gathered, so a fraction also saves memory, and
        # which sample each came from is kept to find its image and pixel.
        fraction = 1.0 if evaluate else float(config["training"].get("dataset_fraction", 1.0))
        self.source = None
        if fraction < 1.0:
            keep = RandomPermutation(total)(torch.arange(int(total * fraction), device="cpu")).sort().values
            color = color[keep]
            self.source = keep.to(torch.int32 if total < 2**31 else torch.int64).to(self.device)

        self.color = color.to(self.device)
        self._load_tables(blob, self.device)

        torch.cuda.empty_cache()

        # Validation subset. A fixed permutation of the rows decides which are held out: positions below
        # train_size are training, the rest validation.
        rows = self.color.shape[0]
        validation_fraction = 0.0 if evaluate else float(config["training"].get("validation", 0.0))
        self.validation_size = int(rows * validation_fraction)
        self.train_size = rows - self.validation_size
        self.split = None if evaluate else RandomPermutation(rows)
        # The order training positions are visited in this epoch; set by shuffle()
        self.order = None

        # Batches
        if self.evaluate:
            self.batch_size = self.pixels_per_image
        else:
            self.batch_size = int(config["training"]["batch_size"])
        self.number_of_batches = self.train_size // self.batch_size
        self.validation_batches = self.validation_size // self.batch_size

        # Write size of dataset
        device_type = torch.device(self.device).type
        stored = [t for t in vars(self).values() if isinstance(t, torch.Tensor) and t.device.type == device_type]
        size_in_bytes = sum(t.nelement() * t.element_size() for t in stored)
        print("Dataset:")
        print(f"\tDevice: {self.color.device}")
        print(f"\t{rows:,} samples".replace(",", " "))
        print(f"\t{size_in_bytes / 10**9} GB")

    def _load_tables(self, blob, device):
        """Load the per image and per pixel tables of the file."""
        raise NotImplementedError

    def _batch(self, rows, image, pixel):
        """The (inputs, colour) pair for the given rows and the image and pixel each was sampled from."""
        raise NotImplementedError

    def _uv(self, pixel):
        # u across the width, v down the height, both 0 to 1 inclusive
        x = pixel % self.W
        y = pixel // self.W
        u = x.to(torch.float64) / max(self.W - 1, 1)
        v = y.to(torch.float64) / max(self.H - 1, 1)
        return torch.stack([u, v], dim=-1).to(self.color.dtype)

    def _gather(self, positions):
        rows = self.split(positions) if self.split is not None else positions
        sample = self.source[rows].long() if self.source is not None else rows
        image = sample // self.pixels_per_image
        return self._batch(rows, image, sample - image * self.pixels_per_image)

    def __len__(self):
        return self.number_of_batches

    def __iter__(self):
        for i in range(self.number_of_batches):
            yield self[i]

    def __getitem__(self, idx):
        if idx >= self.number_of_batches:
            raise IndexError(f"Batch index {idx} out of range.")

        start = idx * self.batch_size
        positions = torch.arange(start, start + self.batch_size, device=self.device)
        if self.order is not None:
            positions = self.order(positions)
        return self._gather(positions)

    def get_number_of_validation_batches(self):
        return self.validation_batches

    def get_validation_batch(self, idx):
        if idx >= self.validation_batches:
            raise IndexError(f"Validation batch index {idx} out of range.")

        start = self.train_size + idx * self.batch_size
        return self._gather(torch.arange(start, start + self.batch_size, device=self.device))

    def shuffle(self):
        """Shuffle dataset order for the next training epoch."""
        self.order = RandomPermutation(self.train_size)


class CloudDataset(_PackedDataset):
    def _load_tables(self, blob, device):
        self.light = blob["light"].to(device)
        self.view = blob["view"].to(device)

    def _batch(self, rows, image, pixel):
        return (self._uv(pixel), self.light[image], self.view[image]), self.color[rows]


class TreeDataset(_PackedDataset):
    """The inputs include the diffuse shading albedo * (max(n . l, 0) + k_a) the network adds its residual to."""

    def _load_tables(self, blob, device):
        self.light = blob["light"].to(device)

        # Kept as (H, W, C) images, metrics.py reads the albedo alpha from them
        self.albedo = blob["albedo"]
        self.normal = blob["normal"]

        normal = self.normal.reshape(-1, 3).to(device=device, dtype=torch.float32)
        self.normal_unit = normal / (normal.norm(dim=-1, keepdim=True) + 1e-8)
        self.albedo_rgb = self.albedo[..., 0:3].reshape(-1, 3).to(device=device, dtype=torch.float32)
        # Undo the [0, 1] shift and negate: light.csv holds the direction the light travels, n . l needs the direction
        # towards the light
        self.light_direction = -(self.light.to(torch.float32) * 2.0 - 1.0)
        self.ka = blob["ka"].to(device=device, dtype=torch.float32)

    def _batch(self, rows, image, pixel):
        ndotl = (self.normal_unit[pixel] * self.light_direction[image]).sum(-1, keepdim=True).clamp(min=0.0)
        diffuse = (self.albedo_rgb[pixel] * (ndotl + self.ka)).to(self.color.dtype)
        return (self._uv(pixel), self.light[image], diffuse), self.color[rows]
