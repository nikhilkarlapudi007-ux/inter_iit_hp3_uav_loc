# Store Directory

> **Note**: Per the updated configuration in `configs/pipeline_config.yaml`, all processed satellite tiles, visual previews, and FAISS vector embeddings are now consolidated directly under:
>
> `dataset/processed_satellite/`
> - `dataset/processed_satellite/tiles/`: Generated GeoTIFF tiles (`.tif`)
> - `dataset/processed_satellite/previews/`: Visual thumbnail previews (`.png`)
> - `dataset/processed_satellite/embeddings/`: FAISS index (`faiss.index`) and `metadata.json`
> - `dataset/processed_satellite/tile_manifest.json`: Tile catalogue manifest
>
> This directory remains available as a secondary store if configured in `pipeline_config.yaml`.

