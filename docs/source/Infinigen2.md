# Infinigen 2.0

[Infinigen](https://infinigen.org/) is a procedural generator of 3D scenes, developed by [Princeton Vision & Learning Lab](https://pvl.cs.princeton.edu/). Infinigen is optimized for computer vision and robotics research and generates diverse high-quality 3D training data. Infinigen is based on Blender and is free and open-source (BSD 3-Clause License).

Infinigen 2.0 is a top-to-bottom refactor of the system which aims to create simple and controllable APIs for all asset generators while also improving efficiency, detail, and diversity. It is built on top of [`procfunc`](https://procfunc.readthedocs.io), a library for composing procedural generators out of small, randomizable building blocks. 

However, Infinigen 2.0 is in preview. It does not yet contain all asset types --- currently it only has new high quality indoor materials, a limited subset of indoor objects, and simple indoor room arrangements.

For instructions on using Infinigen 1.0, please see the [Infinigen 1.0 Getting Started guide](Infinigen1).

## Installation

Install `uv` if you don't already have it: `curl -LsSf https://astral.sh/uv/install.sh | sh`

Then create a virtual environment and install Infinigen 2.0 from PyPI via the `infinigen` package.
```bash
uv venv --python 3.11
uv pip install infinigen
```
or, inside a project:
```bash
uv add infinigen
```
Until the 2.0 interface is final, releases are numbered `1.XX.YY` and some interfaces may change between them, so we recommend pinning the version you develop against within a project. The `2.0.0` release will mark the final interface.

If you are modifying Infinigen itself, follow the [Contributing Guide](Contributing) to install from cloned source code. This is not necessary for most research projects - you can follow our [Example Projects](ExampleProjects) to create customized data using only the documented APIs.

## Examples

You can use `uv run infinigen <generator1> <generator2> ...` to execute a list of functions sequentially. Each generator can be the name of a sampler function e.g. `bricks_rand`, or other strings like a scene template (`material_cube1`) or an exporter (`render_cycles`). Use `uv run infinigen --list` to see the full list.  The system will chain together the inputs / outputs, e.g. using a produced material as the `material` keyword argument input for later steps. 

### Materials

<div class="example-grid">
<figure class="example-card">
<img src="https://infinigen.cs.princeton.edu/changes/v2.0.0a2/landing-bricks_rand-torus-cycles-0/Camera/0000.webp" alt="bricks material on a torus">
<pre><code>uv run infinigen bricks_rand material_torus_uv render_cycles --seed 0</code></pre>
</figure>
<figure class="example-card">
<img src="https://infinigen.cs.princeton.edu/changes/v2.0.0a2/material-metal_scratched_rand-cube-cycles-0/Camera/0000.webp" alt="scratched metal material on a cube">
<pre><code>uv run infinigen metal_scratched_rand material_cube render_cycles --seed 0</code></pre>
</figure>
<figure class="example-card">
<img src="https://infinigen.cs.princeton.edu/changes/v2.0.0a2/landing-fabric_patterned_rand-monkey-cycles-0/Camera/0000.webp" alt="patterned fabric material on a monkey">
<pre><code>uv run infinigen fabric_patterned_rand material_monkey render_cycles --seed 0</code></pre>
</figure>
</div>

### Objects

<div class="example-grid">
<figure class="example-card">
<img src="https://infinigen.cs.princeton.edu/changes/v2.0.0a2/object-sofa_rand-demo-cycles-0/Camera/0000.webp" alt="a procedurally generated sofa">
<pre><code>uv run infinigen sofa_rand object_demo render_cycles --seed 0</code></pre>
</figure>
<figure class="example-card">
<img src="https://infinigen.cs.princeton.edu/changes/v2.0.0a2/object-lamp_rand-demo-cycles-0/Camera/0000.webp" alt="a procedurally generated lamp">
<pre><code>uv run infinigen lamp_rand object_demo render_cycles --seed 0</code></pre>
</figure>
</div>

### Scenes

<div class="example-grid">
<figure class="example-card">
<img src="https://infinigen.cs.princeton.edu/changes/v2.0.0a2/scene-livingroom_rand-demo-cycles-0/Camera/0000.webp" alt="livingroom seed 0">
<pre><code>uv run infinigen room_livingroom_rand render_cycles --seed 0</code></pre>
</figure>
<figure class="example-card">
<img src="https://infinigen.cs.princeton.edu/changes/v2.0.0a2/scene-livingroom_rand-demo-cycles-1/Camera/0000.webp" alt="livingroom seed 1">
<pre><code>uv run infinigen room_livingroom_rand render_cycles --seed 1</code></pre>
</figure>
<figure class="example-card">
<img src="https://infinigen.cs.princeton.edu/changes/v2.0.0a2/scene-livingroom_rand-demo-cycles-2/Camera/0000.webp" alt="livingroom seed 2">
<pre><code>uv run infinigen room_livingroom_rand render_cycles --seed 2</code></pre>
</figure>
</div>

### Exporting

Export generated objects to USD (or FBX / OBJ) with every material baked to textures:
```bash
uv run infinigen bricks_rand material_sphere export_usd
```

From Python, `export_usd` exports the given objects, lights, and cameras, or the whole scene if `objects` is omitted. The scene's world is exported as a dome light unless you pass `environment=False`. Set `target` to `"rtx"` (default, for OVRTX, Omniverse, and Isaac Sim) or `"usd_general"` (standard UsdLux):
```python
from infinigen2.exporters.usd import export_usd

export_usd(output_folder="outputs/export")  # the whole scene
export_usd(objects=[table, chair], output_folder="outputs/furniture", target="usd_general")
```

`physics=True` also writes UsdPhysics colliders and rigid bodies. It needs the `physics` extra (`uv sync --extra physics`); see [Sim-ready scenes](SimReady.md).

To reopen an exported USD in Blender with materials and lights restored, use `import_usd` instead of File > Import.

### Other examples

Run a render with ground truth annotations:
```bash
uv run infinigen bricks_rand material_torus_uv render_cycles render_cycles_ground_truth visualize_gt --passes rgb surface-normal depth
```

Run many renders locally (increase `-P` to run more in parallel! warning - may crash your laptop):
```bash
seq 4 | xargs -P 1 -t -I{} uv run --no-sync python -m infinigen2.generate bricks_rand material_torus_uv render_cycles --seed {} --output outputs/bricks/{} --quiet | ./scripts/image-grid.py 4x render.png -o
```

Execute materials on different sizes / shapes of base objects.
```bash
uv run infinigen bricks_rand material_sphere render_cycles
uv run infinigen bricks_rand material_monkey render_cycles
uv run infinigen bricks_rand material_torus_uv render_cycles
uv run infinigen bricks_rand material_plane_uv render_cycles
uv run infinigen bricks_rand material_banana render_cycles
```

Trace execution to generate code or compute stats:
```bash
uv run infinigen bricks_rand material_torus_uv render_cycles --trace codegen
uv run infinigen bricks_rand --trace codestats
uv run infinigen bricks_rand --trace codegen codestats  # both on one graph
uv run infinigen bricks_rand --trace codestats --trace_level RANDOM_CONTROL  # finer granularity
```

See the [Contributing Guide](Contributing) for the full development workflow, including how to transpile Blender node graphs into `procfunc` generators.
