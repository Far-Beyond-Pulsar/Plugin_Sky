# The weather model

What `weather_sim` computes, why it is this and not more, and what it leaves out.

## State

The planet has six faces of `n` x `n` cells (the faces of a cube, blown up to a sphere). Over each cell there are
two layers of air: a lower, cooler one that holds the water, and an upper, warmer one. Each has a thickness and a
wind. The lower one has vapour and cloud, in mm of water. Together both are about 10 km.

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
less than the planet's gravity, so that steps can be longer. The storms are the same.

What crosses a side leaves one cell and enters the other, so air and water are exact to rounding. Vectors are kept in
the planet's axes and laid level after each step, so faces have no seams and there are no metric terms.

A wind in balance with its pressure (the second test of Williamson and others, 1992) is off by 35 m, 5.2 m and
0.9 m after two days with 8, 16 and 32 cells a side, of a slope of 3100 m.

## What drives it

- **Warmth.** The sun and the night sky pull the lower layer to a thickness by latitude: thin (warm) at the equator,
  thick (cold) at the poles. The winds that hold that slope are the jets.
- **The ground** stops the lower wind within days. Land gives less water than the sea. Mountains stand in the lower
  air's way, up to 1200 m of it, and the air over high ground holds less vapour: so it rains where the wind comes up
  to them, and less behind them.
- **Water** rises from the sea by wind and dryness. What is over the most that the air holds becomes cloud, and its
  heat lifts air into the upper layer, which draws in more: this is what makes rain gather in bands and fronts. The
  lift spreads over the cells around, otherwise one cell draws in all the water near it and stays a point of rain.
  Cloud over a small amount rains out in hours. In dry air it is vapour again.
- **Storms.** Lows and highs grow out of the jets on a real planet. In this model they do too, but at 0.12 a day at
  this size of cells, which is too slow against the ground's friction. So they are started, as models of the upper
  air do (Vallis and others, 2004): a push that turns the air about a place for two to five days and goes along with
  it. It moves no air together and makes no cloud. Fronts and rain are what the air does with it.

## What comes of it

40 days of an Earth with two continents, 48 cells a side, the last 12 days (`examples/climate.rs`):

| Latitude | Wind below, from the west | Wind above | Cover |
|---|---|---|---|
| 65 north | -9 m/s | -12 m/s | 0.50 |
| 45 north | 0 | 20 | 0.33 |
| 25 north | -3 | 11 | 0.11 |
| Equator | -4 | -16 | 0.60 |
| 25 south | -5 | 7 | 0.20 |
| 45 south | 0 | 23 | 0.32 |
| 65 south | -9 | -9 | 0.59 |

Trade winds, jets, clear subtropics and cloudy storm tracks are where Earth has them. What is not like Earth: it
rains 1.0 mm a day (Earth about 2.7), the upper wind at the equator blows from the east at 16 m/s, and the wind near
the ground under the jets is weak (Earth has about 5 m/s from the west there).

## What it leaves out

- Heights within a layer: which clouds are deep comes from how full the air is, how it rises and how warm it is.
- Clouds smaller than a cell. The cover of a cell is a share (Sundqvist's), and what shape that share has is for
  whoever draws it.
- Seasons, day and night, currents of the sea.
