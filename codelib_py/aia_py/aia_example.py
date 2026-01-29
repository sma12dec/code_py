"""
==============
Plotting a map
==============

How to create a plot of a map.
"""
# sphinx_gallery_thumbnail_number = 2
import matplotlib.pyplot as plt
import astropy.units as u
import sunpy.map
from sunpy.data.sample import AIA_171_IMAGE

###############################################################################
# We start with the sample data.

aiamap = sunpy.map.Map(AIA_171_IMAGE)

##############################################################################
# Let's plot the result. Setting the projection is necessary to ensure that
# pixels can be converted accurately to coordinates values.

fig = plt.figure()
ax = fig.add_subplot(projection=aiamap)
aiamap.plot(axes=ax)
aiamap.draw_limb(axes=ax)
aiamap.draw_grid(axes=ax)
plt.show()

##############################################################################
# The above image looks "dark" because the color scale is accounting for the
# small set of pixels that are extremely bright. We can use the keyword
# ``clip_interval`` to clip out pixels with extreme values. Here, we clip out
# the darkest 1% of pixels and the brightest 0.01% of pixels.

fig = plt.figure()
ax = fig.add_subplot(projection=aiamap)
aiamap.plot(axes=ax, clip_interval=(1, 99.99)*u.percent)
aiamap.draw_limb(axes=ax)
aiamap.draw_grid(axes=ax)
plt.show()

# # Inspecting Map Metadata my_map.<attribute-name>

my_map.date
my_map.exposure_time
my_map.data[0, 0]
my_map.dimensions
my_map.dtype
my_map.min()
my_map.max()
my_map.mean()
my_map.coordinate_frame
my_map.observer_coordinate
my_map.center
my_map.bottom_left_coord
my_map.top_right_coord
my_map.wcs
center_pixel = my_map.wcs.world_to_pixel(my_map.center)
center_pixel
my_map.wcs.pixel_to_world(center_pixel[0], center_pixel[1])
my_map.wcs.pixel_to_world(0, 0)

# visualizing maps
# Basic plotting
import matplotlib.pyplot as plt

fig = plt.figure()
ax = fig.add_subplot(projection=my_map)
my_map.plot(axes=ax)
plt.colorbar()
plt.show()

fig = plt.figure()
ax = fig.add_subplot(projection=my_map)
my_map.plot(axes=ax, clip_interval=(1, 99.5)*u.percent)
plt.colorbar()
plt.show()

# map sequences
another_map = sunpy.map.Map(sunpy.data.sample.EIT_195_IMAGE)
map_seq = sunpy.map.Map([my_map, another_map], sequence=True)
map_seq.maps[0]
map_seq_array = map_seq.data
map_seq_array.shape


