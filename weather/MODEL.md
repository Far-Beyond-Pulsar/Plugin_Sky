# The weather model

What `weather_sim` computes, why it is this and not more, and what it leaves out.

## State

The planet has six faces of `n` x `n` cells (the faces of a cube, blown up to a sphere). Over each cell there are
two layers of air: a lower, cooler one that holds what makes clouds, and an upper, warmer one. Each has a thickness
and a wind. The lower one has the vapour and the cloud of up to three substances, in kg/m² (mm of water). On Earth
both together are about 10 km.

| Side | Cells | A cell on Earth | Longest step | A step on one thread |
|---|---|---|---|---|
| 48 | 13 824 | 209 km | 473 s | about 20 ms |
| 64 | 24 576 | 156 km | 354 s | 35 ms |

In real time that is one step every six minutes. Measured on a cloud machine without a GPU.

## Flow

For each layer `l`, with `h` its thickness and `u` its wind:

    dh/dt    + div(h u)     = what rises or sinks between the layers
    d(hu)/dt + div(h u u)   = -h grad(p) - f up x (h u) + what the ground and the storms do
    p_upper = G (h_low + h_high + ground)
    p_lower = p_upper - g' h_high

`g'` is gravity times how much warmer the upper air is. `G` only sets how fast waves of the whole air are; it is
`2 g'`, less than the planet's gravity, so that steps can be longer. The storms are the same. With no more than `g'`
the two layers would be no fluid that can lie still, and the computation would break.

What crosses a side leaves one cell and enters the other, so air and water are exact to rounding. Vectors are kept in
the planet's axes and laid level after each step, so faces have no seams and there are no metric terms.

A wind in balance with its pressure (the second test of Williamson and others, 1992) is off by 35 m, 5.2 m and
0.9 m after two days with 8, 16 and 32 cells a side, of a slope of 3100 m.

## What drives it

- **Warmth.** The sun and the night sky pull the lower layer to a thickness by latitude: thin (warm) at the equator,
  thick (cold) at the poles. The winds that hold that slope are the jets.
- **Loss of heat.** Air loses heat to space, and on Earth the clouds give it back as they form: 80 W/m² on average, the
  heat of 2.7 mm of rain a day. `Climate::loses` is that at the warmest place, 120 W/m². It moves air from the upper to
  the lower layer, which makes it colder. The sea keeps its own warmth and gives water to air that is colder than itself,
  which becomes cloud there. One without the other does not do: with the loss alone the air was 15 to 25 K colder and it
  rained 0.5 mm.
- **The ground** stops the lower wind within days. Land gives less water than the sea. Mountains stand in the lower
  air's way, up to 1200 m of it, and the air over high ground holds less vapour: so it rains where the wind comes up
  to them, and less behind them. A cell has the mean of many places in it (`Land`), and the ground may change while
  the weather goes on (`Weather::lay`): the lower air then ends as high as before.
- **The soil** (`Soil`) keeps what falls on it. Its top takes 5 mm, which sink within two days as far as there is room
  below. What is below is a bucket (Manabe, 1969): it gives as much as a sea until it is less than three quarters full,
  then less in proportion, and what it cannot take runs off and is gone. Snow lies, melts by 4 mm a day for each degree
  over freezing, and gives a fifth of what wet ground does. Wind lifts dust only from ground that is neither wet on top
  nor under snow. A planet begins with 5 mm of snow for each degree under freezing, 200 at most: a winter is longer than
  weather takes to settle.
- **What lies below** a planet without ground is not still. It streams in belts, and the lower wind is pulled to those
  streams instead of to rest. The streams are warm on one side and cold on the other, as far as the planet's turning
  holds that up (`Held`): the lower layer is pulled to that height too. A belt is a few cells wide, and the waves that
  the sides make of a slope between cells would wear its height down in a day. What the streams hold up is taken out of
  those waves, so it stands. With both, the belts of `gas_giant` blow at 14 to 27 m/s, and without at 1 to 5.
- **What the deep gas brings** is not the same over belts and zones. In Juno's microwaves belts and zones change places
  with depth, which is read as belts with little ammonia above 5 bar and much below 10 (Fletcher and others 2021,
  "Jupiter's Temperate Belt/Zone Contrasts Revealed at Depth by Juno Microwave Observations"), carried by many cells of
  air (Duer and others 2021, doi 10.1029/2021GL095651). Two layers of air cannot find such cells, so each substance has
  a number for it (`Substance::in_belts`): where the deep gas sinks, it brings less of the substance and takes some
  down. With -0.6 for ammonia and 0.6 for water, ammonia clouds hide the zones and water clouds the belts. With 0 for
  all, the clouds of all three lie in the same places (0.9 alike).
- **Water**, or methane, ammonia or acid, rises from the sea by wind and dryness. What is over the most that the air holds becomes cloud, and its
  heat lifts air into the upper layer, which draws in more: this is what makes rain gather in bands and fronts. The
  lift spreads over the cells around, otherwise one cell draws in all the water near it and stays a point of rain.
  Cloud over a small amount rains out in hours. In dry air it is vapour again.
- **Dust** is lifted by wind over a threshold, by its square, from loose ground. It is a cloud at once, goes with the
  wind and settles in days.
- **Storms.** Lows and highs grow out of the jets on a real planet. In this model they do too, but at 0.12 a day at
  this size of cells, which is too slow against the ground's friction. So they are started, as models of the upper
  air do (Vallis and others, 2004): a push that turns the air about a place for two to five days and goes along with
  it. It moves no air together and makes no cloud. Fronts and rain are what the air does with it.

## Day and night

All of the above is the mean of a day. `Weather::day` says where the sun is, and the hours are what that adds.

The ground is as warm as heat that goes down into it leaves it. For a wave of sunshine that is a wave of warmth an eighth
of its length late, and smaller the quicker it is. `Day` has the two slowest waves of a day's sunshine, for any latitude
and season: warmest at a quarter past two, coldest a little before the sun rises. A test computes the ground layer by
layer and is within 0.07 of a swing that goes from -0.47 to 0.63. `Climate::swings` is how many degrees one is. Soil that
is wet through takes 0.3 of it, a closed sky 0.7, and the sea all.

- **The air** gets as much warmer up to 1000 m. It is lifted between the layers by what the ground changed since the last
  step, so a day leaves nothing behind, and a sun that stands still does nothing.
- **What the soil gives** goes with the sunshine. Where the sun stands still in the weather's time it is the mean.
- **Towers.** The air that warm ground stirs gets deeper for hours (3 of them). What rises in it gets 0.4 as much colder
  than the air around as the ground is warmer, so it becomes cloud sooner, and a tower rains out up to five times as fast
  as a sheet. It brings down gusts, which lift dust.
- **Mist** is what the night makes too cold for its vapour. The heat of that slows the cooling, 30 % of it stays in the
  air, and wind mixes it away. It forms under the gaps of the clouds, where the ground cools as under a clear sky, and in
  low land, which is 4 % damper than the country's mean.

`examples/day.rs`, 24 cells a side, 8 days, mm of rain a day:

| Hour | Land to 30 degrees | Land from 24 to 64 degrees | Sea to 30 degrees | Land with mist |
|---|---|---|---|---|
| 5 | 4.6 | 1.0 | 4.5 | 17 % and 17 % |
| 7 | 4.4 | 0.8 | 4.6 | 4 % and 4 % |
| 9 | 4.0 | 0.7 | 4.6 | 0 |
| 12 | 5.1 | 0.7 | 4.6 | 0 |
| 15 | 7.2 | 1.2 | 4.3 | 0 |
| 17 | 5.9 | 1.3 | 4.1 | 0 |
| 20 | 3.9 | 1.0 | 4.1 | 0 |

Over 30 days it rains 2.1 mm a day on land with these hours and 2.0 without, and 2.8 at sea with both.

On Earth it rains most over land in the late afternoon, and at sea a little more before dawn. Without the hours in which
the stirred air gets deeper it rained most at 11, which is a fault of many weather models.

## Patterns finer than a cell

The clouds in a cell are not the same all over, and whoever draws them needs to know how. `Weather::patterns` says where
the air of each cell was when a pattern was laid on it. That place goes with the lower wind: each step reads it where the
air came from, on a smooth curve through the cells (third order). Noise at that place is wound up by storms and drawn out
by jets.

There are two patterns, each laid anew when it is as old as the planet's storms get (1 to 15 days). How much one shows
goes from 0 to 1 and back in that time, and the other one is half of it behind. Air that goes round like a wheel brings
its pattern along to within a sixth of a cell after half a turn, over all edges of the faces.

It takes about 3 ms a step with 48 cells a side, and 8 of the 24 bytes a cell that are saved (30 where the planet has soil).

What is saved is the state: the air, the soil, the storms, the patterns, and how warm the planet is, how much warmer
its upper air and how deep its air, which drift towards what is asked (`Weather::drift_towards`). What falls and rises is found in a step, so it
is not saved, and it does not go over to cells of another size. `Weather::foresee` works it out before the first step, so
it rains and there is lightning from the first moment of a level or of a loaded game. Without it both began at zero and
grew for the length of a step, some minutes. What it finds is within 6 % of what fell before the weather was saved.

## What comes of it

40 days of an Earth with two continents, 48 cells a side, the last 12 days (`examples/climate.rs`):

| Latitude | Wind below, from the west | Wind above | Cover |
|---|---|---|---|
| 65 north | -9 m/s | -11 m/s | 0.52 |
| 45 north | 2 | 21 | 0.45 |
| 25 north | -5 | 11 | 0.21 |
| 5 north | -9 | -11 | 0.58 |
| 5 south | -9 | -10 | 0.58 |
| 25 south | -10 | 4 | 0.34 |
| 45 south | 2 | 22 | 0.51 |
| 65 south | -5 | -3 | 0.63 |

It rains 2.9 mm a day (Earth about 2.7), most of it in a narrow belt at the equator. Trade winds, jets, clear subtropics
and cloudy storm tracks are where Earth has them. What is not like Earth: the upper wind at the equator blows from the
east at 10 m/s, and the wind near the ground under the jets is weak (Earth has about 5 m/s from the west there).

On the engine's voxel Earth, 40 days after 15 to settle, it rains 3.0 mm a day. Deserts come to lie beside the equator's
belt, where the soil is empty at the end, and it is full under the belt and in the middle latitudes. Snow lies on land
beyond about 60 degrees.

### Showers

`Clouds::showers` is the share of the rain that falls from towers, each a shower of its own. Where all clouds are towers it
is 60 %, because the sheets that they leave bring the rest. In the tropics it comes to 57 %, where radar in orbit sees 60 %
(Schumacher and Houze, 2003; `showers_bring_most_of_the_rain_of_the_tropics`). Far from the equator it is 2 %, less than on
Earth. Where in a country each shower is belongs to `sky_component::storms`.

### Lightning

`Sky::flashes` is how many flashes an hour there are over a km². It is the rain that falls from towers times the energy
that the air frees between the freezing height and the tower's top (Romps and others, 2014): ice that meets drops there is
what charges a cloud. Snow at the ground takes from it, because a cold tower has no drops.

A planet like Earth has 27 flashes a second, where satellites count 46. Four times as many of them are over a km² of land
as of sea, where satellites count ten times as many, and most over land are in the afternoon
(`lightning_strikes_as_often_as_on_earth`). It says how often for a wide country only. Where in it each flash is belongs
to `sky_component::storms` and `sky_component::lightning`.

## Other planets

`World` has numbers to begin from. What the model makes of them (`examples/worlds.rs`, 24 to 40 cells a side):

| World | Like | What comes of it |
|---|---|---|
| `earth` | Earth | See above |
| `desert` | Mars | Jets of 34 to 38 m/s at 45 degrees, 40 K from the equator to the poles, dust over a quarter to two thirds of the sky |
| `methane` | Titan | Winds of 1 to 3 m/s, clouds and rain within 20 degrees of the equator, next to none at the poles |
| `acid` | Venus | All the air goes round against the planet's turning, 92 m/s at the equator. Closed clouds within 30 degrees, 0.8 of the sky at the poles, where the real ones are closed by a haze that this has not |
| `gas_giant` | Jupiter | A jet to the east of 56 m/s at the equator and 34 m/s above it, belts of 1 to 3 m/s elsewhere (Jupiter has 10 to 40), high clouds over the zones and deep ones over the belts |
| `one_face` | A planet that shows its sun one side | Air rises under the sun, clouds gather there and rain 4 mm a day, and the night side is clear |

A gas giant's belts are given from below, not found: what makes them on Jupiter is still argued about, and it is much
finer than a cell here.

`World::sound` changes numbers that the model cannot compute to the nearest that it can, so any an author writes are
weather. A test runs random planets with each number up to a hundred times more or less than Earth's. Where storms
make winds that outrun a step, that step goes in parts.

## What it leaves out

- Rivers and lakes: what runs off the land is gone. Snow does not make the land colder.
- Heights within a layer: which clouds are deep comes from how full the air is, how it rises and how warm it is.
- Clouds smaller than a cell. The cover of a cell is a share (Sundqvist's), and what shape that share has is for
  whoever draws it.
- The course of the seasons (where the sun is overhead is a number that a game can move), currents of the sea.
- Sea fog: warm air over cold water. Breezes finer than a cell.
- Light and chemistry: haze, and what makes acid out of light.
