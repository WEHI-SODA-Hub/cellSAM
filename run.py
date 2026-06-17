import numpy as np
import json
import xml.etree.ElementTree as ET
from typing import List
from pathlib import Path
from tifffile import TiffFile, imwrite
from cellSAM import cellsam_pipeline
from xarray import DataArray


def get_pixels_tag(xml_str: str) -> ET.Element:
    """
    Parses the OME-XML string and returns the Pixels tag.
    """
    root = ET.fromstring(xml_str)
    ns = {'ome': root.tag.split('}')[0].strip('{')}
    image_tag = root.find('ome:Image', ns)

    if image_tag is None:
        raise ValueError("No Image tag found in the XML.")

    pixels_tag = image_tag.find('ome:Pixels', ns)
    if pixels_tag is None:
        raise ValueError("No Pixels tag found in the Image tag.")

    return pixels_tag


def ome_extract_channel_names(xml_str) -> List[str]:
    """
    Extracts all channel 'Name' attributes from OME-XML in the order they
    appear. Returns a list of channel names by index.
    """
    pixels_tag = get_pixels_tag(xml_str)

    root = ET.fromstring(xml_str)
    ns = {'ome': root.tag.split('}')[0].strip('{')}
    channel_tags = pixels_tag.findall('ome:Channel', ns)

    channel_names = [ch.get('Name', 'Unknown') for ch in channel_tags]
    return channel_names


def json_extract_channel_names(pages) -> List[str]:
    """
    Extracts channel names from MIBI TIFF pages where each page has a JSON
    description containing channel metadata.
    """
    channel_names: List[str] = []
    for page in pages:
        desc = json.loads(page.description)
        channel_names.append(desc["channel.target"])

    return channel_names


def tiff_to_xarray(tiffPath: Path) -> DataArray:
    """
    Takes a TIFF and converts it to an xarray with relevant axis,
    coordinate and metadata attached. Supports MIBI TIFF and OME-TIFF.
    Uses memory mapping to avoid loading the entire image into memory.
    """
    channel_names: list[str] = []
    attrs: dict[str, float] = {}

    with TiffFile(tiffPath) as tiff:
        first_page = tiff.pages[0]
        try:
            json.loads(first_page.description)  # type: ignore
            channel_names = json_extract_channel_names(tiff.pages)
        except (json.JSONDecodeError, TypeError):
            channel_names = ome_extract_channel_names(first_page.description)  # type: ignore

        if len(tiff.pages) > 1:
            # Stack pages using memory mapping
            arrays = [page.asarray() for page in tiff.pages]
            data = np.stack(arrays, axis=0)
        else:
            data = tiff.asarray()

        return DataArray(data=data, dims=["C", "Y", "X"],
                         coords={"C": channel_names}, attrs=attrs)


def main():
    tiff_path = Path("/path/to/test.tiff")
    seg_channel = "DAPI"
    img_array = tiff_to_xarray(tiff_path)
    img = img_array.sel(C=[seg_channel]).values.astype(np.uint16).squeeze()

    from dask.distributed import Client
    client = Client()
    print(client.dashboard_link)
    mask = cellsam_pipeline(
        img, use_wsi=True, low_contrast_enhancement=False, gauge_cell_size=False, block_size=1000,
        overlap=100, gpu_ids=[0], workers_per_gpu=2, chunks=1000, debug_memory=True,
        tile_batch_size=2
    )

    if hasattr(mask, 'compute'):
        mask = mask.compute()

    # Write as TIFF
    output_path = "mask_parallel.tiff"
    imwrite(output_path, mask.astype(np.uint32))


if __name__ == "__main__":
    main()
