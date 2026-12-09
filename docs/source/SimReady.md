# Sim-ready scenes

Infinigen 2.0 can export a scene as one USD file with collision geometry, rigid bodies, masses and friction. `examples/indoor_robotics` loads it into Newton (stepped by MuJoCo Warp on the GPU or MuJoCo on the CPU), writes it as an MJCF for stock MuJoCo, and renders it with OVRTX.

## Quick start

```bash
# generate a scene and export it (Blender environment)
uv run python examples/indoor_robotics/generate.py room --seed 0 --output outputs/pp0

# run a scripted pick and place in it (simulator environment)
python examples/indoor_robotics/simulate.py outputs/pp0 --video pick.mp4
python examples/indoor_robotics/simulate.py outputs/pp0 --nworld 1024
python examples/indoor_robotics/simulate.py outputs/pp0 --cpu
```

## Installation

```bash
uv pip install "infinigen[physics]"
```

OVRTX rendering needs NVIDIA's `ovrtx` package (tested with 0.7.0) and an RTX GPU:

```bash
pip install ovrtx
export OVRTX_DATASTORE_CACHE=local:///tmp/ovrtx_ddc
```

The example uses the Franka Emika Panda from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie):

```bash
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie
export INFINIGEN_SIM_MENAGERIE=/path/to/mujoco_menagerie
```

## Scenes

`examples/indoor_robotics/generate.py` builds one of these scenes and exports it with physics:

| Scene | Description |
| --- | --- |
| `tabletop` | a bare room with one table and small objects on it |
| `kitchen`, `diningroom`, `livingroom`, `bedroom`, `bathroom` | a furnished room of that kind |
| `room` | one of the five furnished rooms at random |

Each scene has a work surface with a bowl and graspable objects, and cameras `camera_table_0` to `camera_table_2`. The robot is not part of the scene; the furnished rooms store where to put one in `userProperties:infinigen_robot_base` (x, y, z, yaw) on the work surface.

## Exporting with physics

```python
from infinigen2.exporters.usd import PhysicalMaterial, export_usd_physics

export_usd_physics(
    objects,
    output_folder="outputs/scene",
    static_objects=[o for o in objects if o.item().name.startswith("room_")],  # fixed, box colliders
    # density (kg/m3), static and dynamic friction, shell thickness (m)
    physical_material=lambda material: PhysicalMaterial(700.0, 0.5, 0.4, 0.018),
)
```

Objects passed as `no_collision_objects` get no collider. Of the rest, small ones are free rigid bodies and large ones are fixed. `examples/indoor_robotics/physical_materials.py` has values for Infinigen's materials.

To add physics to an existing visual export:

```bash
python -m infinigen2.exporters.usd.physics outputs/visual/scene.usdc --out outputs/visual/scene_physics.usdc
```

## Loading an export

Run from `examples/indoor_robotics`:

```python
from config import SimConfig
from mjcf import export_mjcf
from rtx_render import Renderer
from world import World

world = World("outputs/pp0", SimConfig(), nworld=16)  # SimConfig(cpu=True): MuJoCo on the CPU, one world
world.step(20)                                        # 20 control steps of SimConfig.control_dt
poses = world.body_poses()                            # (nworld, body, 7): x, y, z, qw, qx, qy, qz
names = world.free_bodies                             # the bodies that move, by prim name

xml = export_mjcf("outputs/pp0", "outputs/pp0/mjcf")  # the same scene for stock MuJoCo

moving = [world.labels[world.bodies[n]] for n in names]
with Renderer("outputs/pp0", ["camera_table_0"], moving=moving) as renderer:
    image = renderer.render(poses[0, [world.bodies[n] for n in names]])["camera_table_0"]
```

## Known limitations

- No articulation: doors and drawers are rigid.
