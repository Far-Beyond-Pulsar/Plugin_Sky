# Sky

Give a level a sky with air, a sun and moon, clouds and weather.

## Getting started

Open the **World** tab next to Properties, expand **Sky** and click **Create Sky**. With the Lights plugin on, this also adds a sun. **Create > Sky** adds the sky alone, which stays black until a directional light shines. A level has one sky.

## What you need

Pulsar. The plugin comes with the engine and is on by default, so there is nothing to install. A project can turn it off in its `Pulsar.toml`:

```toml
[plugins]
"pulsar.sky" = false
```

## For developers

`pulsar.sky` ("Sky") is a plugin of
[Pulsar-Native](https://github.com/Far-Beyond-Pulsar/Pulsar-Native), the engine and editor that renders with
[Helio](https://github.com/Far-Beyond-Pulsar/Helio). Pulsar-Native vendors this repository as a git submodule
at `plugins/vendor/sky`.

### What it owns

Every object kind is a plugin. A plugin owns its SceneDB components (their
data and scriptable methods; the editor calls the same methods scripts do),
the contracts other kinds read (its `api` crate: graph keys, row ABIs, WGSL
snippets), the Helio feature that renders it (passes, scene derivations,
settings), its file formats and its editor UI. Helio knows no object kind,
and other kinds meet this one only through frame contracts, extension points,
draw phases and api crates.

| Crate | Path | What |
|---|---|---|
| `sky_plugin` | `./` (`src/`) | The plugin's root crate: the one place it registers everything it contributes (`src/runtime.rs`; `src/editor.rs` with the `editor` feature). Its integration tests are in `tests/`. |
| `sky_component` | `component/` | Sky (pulsar.sky): the atmosphere component (the level's sky and its clouds), the climate (which planet's weather it has), their row, its row join and the plugin's Helio feature set (atmosphere tables, clouds and the sky composite) |
| `weather_sim` | `weather/` | The weather of a planet, Earth or any other, as state that moves: winds, storms, dust, clouds and rain, on a coarse grid on the CPU. No dependency and no engine type (`weather/MODEL.md`). `sky_component::weather` runs it in a game |
| `sky_editor` | `editor/` | Sky (pulsar.sky): the editor crate -- the level editor's sky entry and World Settings section |
| `sky-examples` | `examples/` | The sky plugin's standalone hosts on Helio: Earth's atmosphere over a lit scene |
| `helio-pass-sky` | `feature/` | Helio atmosphere (sky) passes |

- **Root crate** `sky_plugin`: the only crate that registers anything (the
  component class, its scene rows, the Helio feature, the one-sky level
  rule; with `editor`, the Create menu's sky and the World Settings
  section). A game links it without `editor`; the editor links it with.
  Other plugins never depend on it.
- **Requires**: nothing. A project enables or disables the plugin in its
  `Pulsar.toml` (`[plugins]`); disabled, the kind is absent and the frame
  draws without it.
- **Reads other kinds through**: `helio-light-api` (lights). The wind that carries the clouds is the frame's
  (`helio_frame_api::wind`), whoever makes it.
- **Its standalone hosts also compose**: `helio-pass-gi` (gi); `helio-light-api, helio-light-host` (lights); `helio-mats` (materials); `helio-mesh-api, helio-mesh-host, helio-pass-forward-lit` (meshes) (demos and GPU tests
  draw a whole scene; the plugin itself does not depend on these).

### Render graph nodes

Every pass the plugin's feature adds to the default pipeline is a node of `.rendergraph` assets, registered from its feature (`registrar.node`, so only while the plugin is enabled) with generated pins, an `Enabled` parameter and the default placement below. A graph naming one while `pulsar.sky` is disabled fails validation with the plugin named. Test: `tests/graph_node.rs`; see Pulsar-Native's `.agents/RENDER_GRAPH.md` ("Plugin nodes").

| Node kind | Title | Default placement |
|---|---|---|
| `helio.pass.atmosphere` | Sky: Atmosphere Tables | Prepare slot |
| `helio.pass.cloud_trace` | Sky: Cloud Trace | Lighting-inputs slot, order 10 |
| `helio.pass.atmosphere_composite` | Sky: Composite | Lighting slot |

### Lighting inputs it publishes

The atmosphere pass (`feature/src/atmosphere.rs`, `atmosphere_luts.wgsl`)
publishes the frame's sky contracts (Helio's `helio-frame-api`
`lighting::sky`): the sky frame (`SKY_FRAME`), the camera's sky-view LUT
(the full azimuth circle), the sky radiance table (`SKY_RADIANCE`: the sky's
radiance by direction for a unit sun at 16 altitudes and 40 sun angles,
the same integral as the sky-view LUT, read with `sky_radiance_eval` by
every ray that misses: the reference path tracer, GI's probe rays) and the
irradiance table (`SKY_TABLE`, six harmonics integrated from the radiance
table). Both tables are rebuilt only when the atmosphere's rows change. The
contract that a miss's sky equals the drawn sky over the whole sphere is
`feature/tests/sky_radiance_gpu.rs`.

### Where the clouds are

One density (`cloud_density` in `feature/src/shaders/clouds_common.wgsl`) serves the march, the light grid, the shadow
maps and the rays, from the ground to orbit:

- **A footprint wider than the clouds** holds cloudy and clear sky. `cloud_cloudy_part` finds the share of it that is
  cloudy, and `cloud_gathered` the density that hides as much as clouds of that share do.
  `feature/tests/cloud_far_gpu.rs` holds footprints of 3, 12 and 50 km to the clouds seen close.
- **The noise repeats, the clouds do not.** Its volumes are turned (`CLOUD_TURN`) and read along slow waves
  (`cloud_wave`). Read along the ground they would show the same clouds a few kilometres away, and rings from orbit.
  `feature/tests/cloud_copies_gpu.rs` holds both. `feature/src/weather.rs` is the CPU's twin of the cover.

### Several decks of clouds

A sky has its cloud layer and up to three more decks (`AtmosphereRow::cloud_decks`, **More Cloud Decks** in the
inspector), each a substance that condenses at its own height: sheets over cumulus, or the ammonia, ammonium
hydrosulphide and water of a gas giant.

- **A deck is a layer to every reader.** `cloud_deck_params` gives one in the form the density reads, so the march, the
  shadow maps, the light grid and the rays go through the decks one after the other. All follow the same wind. Each has
  its own band, cover, form, billows, density and colour, and in simulated weather its own substance's clouds.
- **They shade each other.** The light grid's 32 levels are shared among the decks, in blocks of eight, and what a cell
  knows of a light goes through every deck on the way. An upper deck is also lit from below by the ones it hides the
  ground with (`cloud_decks_under`).
- **Where two overlap**, what gets through both is exact, and the nearer one's light is taken whole before the other's.

The tests of `decks_drawn_as_path_traced` in `feature/tests/cloud_trace_gpu.rs` hold six skies to path traced ones: they
are 10% to 22% off. Rain, what a game takes from the clouds and the weather it asks for are those of the layer alone.

### The sizes of clouds

Clouds have no favourite size: their variance falls with the wave number as k^(-5/3), from storms to single heaps. So
`patterned` in `cloud_planet_weather.wgsl` lays a pattern between the weather's systems and the mesoscale's cells, and
takes its strength from that law and the two sizes, not from a setting. What it gives one place it takes from another:
a region keeps the mean cover that the weather gave it. Each pattern keeps the size it was made with, so when a game
changes its climate the clouds go over into the new sizes without a jump. `feature/tests/cloud_weather_gpu.rs` holds what a game knows of
it to what is drawn.

### Storms and lightning

The simulated weather says how much of a country's rain falls as showers and how often lightning strikes there.
`component/src/storms.rs` puts both into storms, which follow from their place, the weather's seed, its clock and the drift
of the clouds. Nothing is kept or sent, so all players and the server have the same ones.

- **The rain**: a shower under each, and the rest of the country's rain under all its clouds. The country's mean stays what
  the weather has. A storm grows as that rain does: it does not stand there at once.
- **The cloud**: a tower for each, a row among the clouds' changes (`CloudStateRow::tall`), which fills the sky up to the
  layer's top. The game finds the same one (`helio_pass_sky::changes::raised`).

`component/src/lightning.rs` gives the storms their flashes, and `pulsar_air::lightning::around` answers any plugin that
asks for them.

- **In the sky**: the row join packs the flashes that shine into `sky_flashes`, and the composite pass lights the clouds
  round each and draws its bolt (`feature/src/shaders/atmosphere_composite.wgsl`, `feature/tests/lightning_gpu.rs`).
- **On the ground**: the two brightest are lights of the lights plugin (`helio_light_api::LiveLight`) for as long as they
  shine.
- **For scripts**: the event `AtmosphereComponent.lightning_struck`.

### Holes in the clouds

What a game takes from the clouds (`Change`) is a column's: it is gone at all heights of the layer. What flies through
them leaves a `Hole` instead, round where it is, and holes that go on to each other are a tube
(`CloudsInPlay::cut` in `component/src/clouds.rs`).

- **For the look alone**: no water is taken, `cloud_cover` and the rain stay, and nothing is saved or sent. A game says
  every frame which holes there are, and opens and closes them as it likes.
- **Rows as the changes have** (`CloudStateRow::tall` below 0), so the march, the shadow maps, the light grid and the rays
  have the same ones: all read them in `cloud_densities_under`. `helio_pass_sky::changes::hole` is the CPU twin.
- **Empty to 0.7 of the radius**, with the clouds' own billows as the edge: a hole that thins them evenly from its middle
  can't be seen, as a little of a thick cloud hides as much as all of it.
- **The march** takes the part of a ray from the first hole it meets to the last by itself, in steps of half the narrowest
  one's radius as far as a march has them (`CLOUD_MAX_STEPS`): holes far apart along one ray are drawn coarser.

Changes, holes and storms share the 47 rows of a sky (`changes::MOST`). `feature/tests/cloud_weather_gpu.rs` holds the
clouds beside, over and under a hole to being the same as without it.

### The light under clouds

What the clouds take from the sun they give to the air below in part, from every way down. The clouds' shadow map says
how deep they are over each step of the air (`air_under_clouds` in `sky_layers.wgsl`): for the picture in the aerial
volume, and for the sky's light and the rays that meet nothing in `air_before` of `cloud_trace.wgsl`. Two functions
beside it say how much gets through: `cloud_lets_sun_through` of the sun, `cloud_lets_through` of the
light that the air had from all around. `feature/tests/closed_clouds_gpu.rs` holds both to paths followed through clouds
of nine depths and colours, and the air under an overcast sky to being dim and not black, and
`feature/tests/sky_radiance_gpu.rs` the sky that rays take to the one that is drawn.

### The skies of the planets

`feature/src/planets.rs` has the air and the clouds of Venus, Titan, Jupiter, Saturn and Neptune, beside
`AtmosphereRow::earth` and `mars`. **Sky of** in the inspector (`SkyKind`, `component/src/planets.rs`) and the method
`begin_from` write one of them into the component, whose numbers an author changes from there: the first change makes it
Custom.

### How the clouds are lit

Light turns hundreds of times inside a thick cloud before it reaches the eye, and most of a cloud's brightness comes
from that. The march asks three small networks for that light: one for the sun, one for the light of the sky and one for
the light of the ground. They were fitted to clouds that were path traced through the plugin's own cloud density.

The table gives how far a picture of the clouds is from the path traced one, as a share of its light. The clouds are
seen from the ground and lit by the sun alone, in skies that the networks never saw. The path traced picture has about
4% of noise of its own.

| Sun above the horizon | Droplets keep | Off the path traced light |
|---|---|---|
| 55 degrees | 0.9999 (water) | 14% |
| 25 degrees | 0.9999 (water) | 14% |
| 9 degrees | 0.9999 (water) | 19% |
| 25 degrees | 0.96 (brown) | 13% |

Each row of water is the mean of six skies, from a tenth to nine tenths of the view covered, and the brown row is one
sky. The furthest from the path tracer is a nearly clear sky under a sun 9 degrees up, where the networks are 32% off.

A network can only answer from what it is told about the cloud. That comes from the **light grid**
(`cloud_grid.wgsl`): four squares of cells about the camera, each wider than the one before, from the clouds overhead
out to the horizon. A cell holds how dense its clouds are, how open the way is from them to each of the two brightest
lights, and how open the sky is above them. Its coarser copies hold the same for a wider piece of the cloud. The squares
lie on the planet's sphere, so they work on a small planet and from orbit too. `cloud_grid_build.wgsl` makes 1/32
of the grid each frame, more while the camera or a light moves fast, and all of it when the clouds change. Its cost does
not depend on how many clouds the view shows. `feature/tests/cloud_grid_gpu.rs` holds it to the density, from the ground,
from orbit and on a planet a hundred times smaller than Earth.

The march itself follows the light only through the billow around a point, in two steps, and reads the rest of the way
from the grid. The networks are told of three pieces of the cloud ahead along the view ray (`CLOUD_AHEAD`), because
droplets turn light only a little: most of what reaches the eye from a point comes from further along the ray.

Each network answers at once for four kinds of droplet, from soot, which keeps half of the light at each turn, to
water, which keeps 0.9999 of it (`CLOUD_ALBEDOS`). The colour of a cloud layer (`albedo`) is read between those for red,
green and blue. A cloud of any colour therefore costs the same as a white one. The deepest shade under a
brown cloud comes out greyer than the path traced one.

`feature/src/shaders/cloud_light.wgsl` holds what the networks are asked, for the march and for their training alike.
The networks are the generated files `cloud_sun_network.wgsl` (244 numbers), `cloud_sky_network.wgsl` and
`cloud_ground_network.wgsl` (124 numbers each) beside it. Helio's `helio-network-fit` trains and writes them ("A small
network in a shader" in Helio's `docs/custom-render-pass.md`). A change to the clouds' density, to their phase function,
to the grid or to `cloud_light.wgsl` makes the networks wrong, so fit them again after one. On a computer without a
graphics card this takes about 25 minutes:

```bash
just test-crate helio-pass-sky --test cloud_light_gpu -- --ignored
```

`feature/tests/cloud_light_gpu.rs` holds the networks to the path traced light at points of the clouds, and
`feature/tests/cloud_trace_gpu.rs` holds the whole picture to it.

The networks were fitted to one layer of clouds whose droplets turn light as water's do. The grid follows the two
brightest lights. For any other light, the share that reaches a cloud is estimated from how open the sky is above it.

### Rays that cross the clouds

The clouds are a medium on the frame's ray streams (`feature/src/rays.rs`,
Helio's `rays::stream`): a stream made `through_media`, as the reference path
tracer's, meets the layer and the cirrus where a draw by their density says,
and scatters by one of the phase's two lobes. The density is the trace's
(`clouds_common.wgsl`) at its finest; what the trace stands in for (light
scattered many times, the sun through the shadow map) is not in it, so it is
what the trace is checked against. It leaves out the air between the clouds
and the eye, the night sky's fill and the moon's boost.
`feature/tests/cloud_rays_gpu.rs` holds the share of rays that get through to
the density summed along their way.

### Building and testing

Like [Plugin_Physics](https://github.com/Far-Beyond-Pulsar/Plugin_Physics), this plugin's crates are members
of Pulsar-Native's workspace: their dependencies are `workspace = true`, and
Helio comes from Pulsar-Native's `crates/renderer/helio` submodule. It builds
only inside a Pulsar-Native checkout:

```bash
git clone --recursive https://github.com/Far-Beyond-Pulsar/Pulsar-Native
cd Pulsar-Native
cargo check -p sky_component -p sky_editor -p sky_plugin --features sky_plugin/editor -p sky-examples -p helio-pass-sky --tests
cargo test -p sky_component -p sky_plugin -p helio-pass-sky
```

Suites that render real frames need a GPU; CI leaves them out by name
(Pulsar-Native's `.config/nextest.toml`, `ci` profile). This repository's CI
checks the plugin inside a Pulsar-Native checkout: rustfmt, clippy and the
`ci` profile's tests.

A change that spans this plugin and Pulsar-Native (or Helio) merges
dependency-first: merge here, re-pin `plugins/vendor/sky` in Pulsar-Native to
this repository's `main`, then merge the Pulsar-Native PR (Pulsar-Native's
`.agents/CRATES.md`, "Submodule pins").

### Architecture

- [Every object kind is a plugin](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/docs/architecture/plugin-migration.md): the
  rule, what Helio is, the plugin table and the "As built" notes of each
  phase.
- [The layered rewrite](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/docs/architecture/layered-rewrite.md): layers, buffer
  contracts, extension points and why the renderer has this shape.
- [The `helio-architecture` skill](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/.agents/skills/helio-architecture/SKILL.md): required reading for any change
  here (see `AGENTS.md`).
- Pulsar-Native's `.agents/PLUGIN_SYSTEM.md` and `.agents/CRATES.md`: plugin
  descriptors, the installed set and the submodule pins.

History before 2026-11-02 (when the plugin moved into Pulsar-Native) is in
Helio's repository; this repository's history starts with that move
(`git subtree split` of `plugins/vendor/sky`).

### License

MPL-2.0, as the rest of Pulsar (`LICENSE`).
