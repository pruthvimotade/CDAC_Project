# India place-name index

The `india-place-names.sqlite3.gz` asset is derived from the **places** layer of [India Places, Health Facilities, Schools and Markets v1.0.0 by GISGeeks](https://gisgeeks.com/datasets/india-osm-places-and-facilities), based on the [Geofabrik India snapshot of November 5, 2026](https://download.geofabrik.de/asia/india-261105.osm.pbf).

© [OpenStreetMap contributors](https://www.openstreetmap.org/copyright). This derived database is available under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/).

The index retains named point features classified as a city, town, suburb, quarter, neighbourhood, village, hamlet, or locality. It stores `name_en` where available, falling back to `name`, plus latitude, longitude and a label priority derived from the place type. The SQLite table `places` has columns `name`, `latitude`, `longitude`, and `priority`, with an index on latitude. The database contains public reference points for India. A nearby label describes proximity to one of those points, with accuracy and coverage depending on the source data.
