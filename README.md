# Neural Billboarding for Real-Time Rendering

This is the source code for the paper [_Neural Billboarding for Real-Time Rendering_](https://fileadmin.cs.lth.se/graphics/research/papers/2026/neural_billboarding_for_real_time_rendering/).
It contains the real-time renderer (C++/Vulkan) and the Python pipeline that renders the training data in Blender, trains the neural billboards and exports them to the renderer.

## Build

Clone the repo, and make sure to also initialize the submodules:

	git clone --recurse-submodules https://github.com/LUGGPublic/neural-billboarding-rtr.git

If you cloned the repo but forgot to initialize the submodules, use:

	git submodule update --init --recursive

This project uses CMake to generate project files, and has been tested on Windows with Visual Studio.
It is built on [Mandrill](https://github.com/rikardolajos/Mandrill), which needs OpenVDB; on Windows the easiest way to get it is through [vcpkg](https://github.com/microsoft/vcpkg) (`vcpkg install openvdb`, with `VCPKG_ROOT` set, which `CMakePresets.json` uses).
Use Visual Studio's internal CMake support for setting up the project: after cloning the git repo as instructed above, start Visual Studio and pick `Open a local folder` and pick the folder where the repo was cloned to.

On other platforms, use the CMake command line interface to setup the project.
Navigate to the folder where the repo resides:

	cd neural-billboarding-rtr

Create a build folder:

	mkdir build

Change into the build folder and initialize CMake:

	cd build
	cmake ..

To build and compile the project use:

	cmake --build .

To run the project, change to the binary output folder and run the executable file:

	cd {Debug,Release}/bin
	./NeuralBillboarding

### Requirements

The renderer needs Vulkan 1.4.
By default the MLPs are evaluated with cooperative vectors (`VK_NV_cooperative_vector`), which needs an NVIDIA RTX GPU and a recent driver.
The MLP path and precision are chosen at compile time with `USE_COOP_VECTOR` and `COOP_VECTOR_TYPE`, defined at the top of both `src/MLP.h` and `src/MLP.glsl`, which must agree:

- FP16 cooperative vectors (default): `COOP_VECTOR_TYPE VK_COMPONENT_TYPE_FLOAT16_KHR`
- FP8 cooperative vectors: `COOP_VECTOR_TYPE VK_COMPONENT_TYPE_FLOAT_E4M3_NV`
- FP32 without cooperative vectors (any GPU): comment out `USE_COOP_VECTOR`

## Running

Without arguments the renderer opens the demo scene: the three trained foliage models and three trained cloud models from `res/`, spread over a terrain, under a physical sky whose sun is the light the billboards are relit by.

	NeuralBillboarding [DEVICE_INDEX] [--tree FILE.tree ...] [--cloud FILE.mlp ...]

`DEVICE_INDEX` picks another GPU. `--tree` and `--cloud` (each can be repeated) load your own models instead of the demo models; more can be added in the GUI.
The light direction, the number of billboards, the sky and the render modes are set in the GUI.
Keys: `P` starts a performance run (camera track with GPU timings, written to `<timestamp>_performance.csv`), `T` plays the camera track in real time, `L` sweeps the sun, `H` hides the GUI.

## Resources

The resources are downloaded into `res/` as part of the CMake initialization from Lund University's server ([link to resources (180 MB)](https://fileadmin.cs.lth.se/graphics/research/papers/2026/neural_billboarding_for_real_time_rendering/neural_billboarding_rtr_resources.zip)): the trained models of the paper, and the terrain and environment map of the demo scene.
See `res/README.txt` for what is in it and for the licenses of the third-party assets.

The Blender scenes the datasets of the paper were rendered from are a separate download: [link to Blender scenes (680 MB)](https://fileadmin.cs.lth.se/graphics/research/papers/2026/neural_billboarding_for_real_time_rendering/neural_billboarding_rtr_scenes.zip).
It has the three clouds, Jacaranda and Othonna with all their data packed, and a template of the Broadleaf scene without the tree, which is a BlenderKit asset that cannot be redistributed; its `README.txt` says how to add it.

## Training your own neural billboards

The scripts are in `scripts/` and are run from the root of the repo.
Install the Python dependencies with

	pip install -r requirements.txt

PyTorch should be a CUDA build (see [pytorch.org](https://pytorch.org)). The hash grid encoding additionally needs [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn); none of the configs of the paper use it.
The datasets are rendered with [Blender](https://www.blender.org) (tested with 4.5), which `render.py` runs in the background.
The commands below use the scenes of the paper (see [Resources](#resources)); the render engine and sample count come from the `.blend` files, the resolution from `render.py` (1000 x 1000 by default, as in the paper).

### Clouds

The `.blend` file must contain the cloud at the origin, a camera called `Camera` and a light called `Light`.
`render.py` places the camera and the light anew for every image and writes the images (`color*.exr`) with the camera positions and light directions.
The paper uses 500 training images and 25 evaluation images, rendered with different seeds:

	python scripts/render.py scenes/cloud3.blend -n 500 -cr 35 -cc -s 1 -o data/cloud3/train --blender <path to blender>
	python scripts/render.py scenes/cloud3.blend -n 25 -cr 35 -cc -s 2 -o data/cloud3/eval --blender <path to blender>

Pack each folder into the file the training reads:

	python scripts/pack_dataset.py cloud data/cloud3/cloud3_train.pt data/cloud3/train
	python scripts/pack_dataset.py cloud data/cloud3/cloud3_eval.pt data/cloud3/eval

Train:

	python scripts/train.py scripts/configs/paper/cloud3_latent128.cfg -o runs/cloud3_latent128 -c

The configs of the paper are in `scripts/configs/paper/` and read their dataset from `data/<asset>/<asset>_train.pt`; `-d` trains on another file.
`python scripts/run_batch.py runs scripts/configs/paper/*.cfg` trains all of them one after the other.
The training writes `runs/<name>/<timestamp>_250.mlp`, which the renderer loads with `--cloud` or in the GUI (`export_mlp.py` exports any other checkpoint).

Image metrics (PSNR and FLIP) on the evaluation set, optionally emulating the FP16 or FP8 precision of the renderer:

	python scripts/metrics.py runs/cloud3_latent128/checkpoints/<timestamp>_250.pt data/cloud3/cloud3_eval.pt --fp fp16

### Foliage

The foliage models are relit from a fixed view.
The `.blend` file must contain an orthographic camera called `Camera` looking at the tree, a light called `Light`, and a compositor File Output node with an `albedo` output (the Diffuse Color pass, with the render alpha) and a `normal` output (the Normal pass mapped from [-1, 1] to [0, 1], with the render alpha).
Render with the camera of the `.blend` and the albedo and normal passes:

	python scripts/render.py scenes/jacaranda.blend -n 500 --fixed_camera --albedo_normal -s 1 -o data/jacaranda/train --blender <path to blender>
	python scripts/render.py scenes/jacaranda.blend -n 100 --fixed_camera --albedo_normal -s 2 -o data/jacaranda/eval --blender <path to blender>

Packing fits the ambient term k_a of the diffuse shading that the network adds its residual to, and prints it.
Pack the evaluation set with the k_a of the training set:

	python scripts/pack_dataset.py tree data/jacaranda/jacaranda_train.pt data/jacaranda/train
	python scripts/pack_dataset.py tree data/jacaranda/jacaranda_eval.pt data/jacaranda/eval --ka R G B

Train as for clouds, then write the `.tree` file that the renderer loads with `--tree`, together with the albedo and normal textures:

	python scripts/train.py scripts/configs/paper/jacaranda_latent.cfg -o runs/jacaranda_latent -c
	python scripts/make_tree_files.py runs/jacaranda_latent

`make_tree_files.py` knows the size of the three trees of the paper in the demo scene; give `--scale` and `--offset` for others.

### Baselines

The configs `*_sixway.cfg`, `*_sh1.cfg` and `*_sh2.cfg` train the six-way lightmap and spherical harmonics baselines, and `*_freq.cfg` the frequency encoded MLP.
The baselines without an MLP have no renderer path; their metrics come from `metrics.py`.
