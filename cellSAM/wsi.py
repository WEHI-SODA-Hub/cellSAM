import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import dask
import dask.array as da
from dask.distributed import Client, LocalCluster
import numpy as np

from dask_image.ndmeasure._utils import _label
from sklearn import metrics as sk_metrics

from tqdm import tqdm

from .model import segment_cellular_image
from .model import get_local_model, get_model

_WORKER_MODEL_CACHE: Dict[Tuple[Any, ...], Any] = {}
_WORKER_GPU_ID: Optional[int] = None


def _worker_memory_stats() -> Dict[str, Any]:
    stats: Dict[str, Any] = {"pid": os.getpid(), "worker_gpu_id": _WORKER_GPU_ID}
    try:
        import psutil

        process = psutil.Process(os.getpid())
        stats["rss_gb"] = round(process.memory_info().rss / (1024 ** 3), 3)
    except Exception:
        stats["rss_gb"] = None

    try:
        import torch

        if torch.cuda.is_available():
            stats["cuda_alloc_gb"] = round(torch.cuda.memory_allocated() / (1024 ** 3), 3)
            stats["cuda_reserved_gb"] = round(torch.cuda.memory_reserved() / (1024 ** 3), 3)
        else:
            stats["cuda_alloc_gb"] = None
            stats["cuda_reserved_gb"] = None
    except Exception:
        stats["cuda_alloc_gb"] = None
        stats["cuda_reserved_gb"] = None

    return stats


def _should_log_tile(tile_index, memory_log_every: int) -> bool:
    if memory_log_every <= 1:
        return True
    if tile_index is None:
        return True
    if isinstance(tile_index, tuple) and len(tile_index) > 0:
        # Only use spatial indices for cadence.
        flat_index = 0
        for idx in tile_index[:-1]:
            flat_index = flat_index * 1024 + int(idx)
        return (flat_index % memory_log_every) == 0
    return False


def _normalize_gpu_ids(gpu_ids):
    if gpu_ids is None:
        return None
    if isinstance(gpu_ids, (int, np.integer)):
        return [int(gpu_ids)]
    normalized = [int(gpu_id) for gpu_id in gpu_ids]
    if len(normalized) == 0:
        raise ValueError("gpu_ids cannot be empty.")
    return normalized


def _build_worker_gpu_map(gpu_ids: Sequence[int], workers_per_gpu: int) -> List[int]:
    if workers_per_gpu < 1:
        raise ValueError("workers_per_gpu must be >= 1.")
    return [gpu_id for gpu_id in gpu_ids for _ in range(workers_per_gpu)]


def _set_worker_gpu(gpu_id: int):
    global _WORKER_GPU_ID
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    _WORKER_GPU_ID = int(gpu_id)
    _WORKER_MODEL_CACHE.clear()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
    except Exception:
        pass
    return {"worker_gpu_id": _WORKER_GPU_ID}


def _configure_worker_gpu_mapping(client: Client, worker_gpu_map: Sequence[int]):
    workers = sorted(client.scheduler_info().get("workers", {}).keys())
    if len(workers) != len(worker_gpu_map):
        raise ValueError(
            f"Expected {len(worker_gpu_map)} workers but found {len(workers)}."
        )
    for worker, gpu_id in zip(workers, worker_gpu_map):
        client.run(_set_worker_gpu, gpu_id=gpu_id, workers=[worker])


def _model_cache_key(model_spec: Dict[str, Any], device: str):
    return (
        model_spec.get("model_path"),
        model_spec.get("model_name"),
        model_spec.get("model_version"),
        device,
        _WORKER_GPU_ID,
    )


def _get_worker_model(model_spec: Dict[str, Any], device: str):
    key = _model_cache_key(model_spec, device)
    if key not in _WORKER_MODEL_CACHE:
        model_path = model_spec.get("model_path")
        if model_path is not None:
            model = get_local_model(model_path)
        else:
            model = get_model(
                model=model_spec.get("model_name", "cellsam_general"),
                version=model_spec.get("model_version"),
            )
        model = model.to(device)
        model.eval()
        _WORKER_MODEL_CACHE[key] = model
    return _WORKER_MODEL_CACHE[key]


def setup_cluster(gpu_ids, workers_per_gpu=1):
    gpu_ids = _normalize_gpu_ids(gpu_ids)
    if gpu_ids is None:
        raise ValueError("gpu_ids must be provided for setup_cluster.")
    worker_gpu_map = _build_worker_gpu_map(gpu_ids, workers_per_gpu)
    cluster = LocalCluster(
        n_workers=len(worker_gpu_map),
        threads_per_worker=1,
        processes=True,
    )
    client = Client(cluster)
    _configure_worker_gpu_mapping(client, worker_gpu_map)
    return client, cluster, worker_gpu_map


def segment_chunk(chunk, model=None, fail_to_empty=False, **kwargs):
    """Segment an individual tile and return (mask, max_label)."""
    tile_index = kwargs.pop("tile_index", None)
    debug_memory = bool(kwargs.pop("debug_memory", False))
    memory_log_every = int(kwargs.pop("memory_log_every", 1))

    if debug_memory and _should_log_tile(tile_index, memory_log_every):
        logging.warning(
            "segment_chunk start tile=%s mem=%s",
            tile_index,
            _worker_memory_stats(),
        )

    if model is None and kwargs.get("model_spec") is not None:
        model = _get_worker_model(kwargs.pop("model_spec"), kwargs.get("device", "cpu"))
    try:
        mask = segment_cellular_image(chunk, model, **kwargs)[0]
    except Exception:
        if not fail_to_empty:
            raise
        logging.exception("Error segmenting chunk, returning empty mask.")
        mask = np.zeros(chunk.shape[:-1], dtype=np.int32)

    if debug_memory and _should_log_tile(tile_index, memory_log_every):
        logging.warning(
            "segment_chunk end tile=%s nlabels=%s mem=%s",
            tile_index,
            int(mask.max()),
            _worker_memory_stats(),
        )

    return mask.astype(np.int32), mask.max()


def _create_client(
    gpu_ids=None,
    workers_per_gpu=1,
    dask_client: Optional[Client] = None,
    scheduler_address: Optional[str] = None,
):
    cluster = None
    created_client = False
    normalized_gpu_ids = _normalize_gpu_ids(gpu_ids)
    if dask_client is not None:
        client = dask_client
    elif scheduler_address is not None:
        client = Client(scheduler_address)
        created_client = True
    elif normalized_gpu_ids is not None:
        client, cluster, _ = setup_cluster(normalized_gpu_ids, workers_per_gpu=workers_per_gpu)
        created_client = True
    else:
        client = None
    return client, cluster, created_client


def _build_tile_futures(
    client: Optional[Client],
    image: da.Array,
    segmentation_kwargs: Dict[str, Any],
    model_spec: Optional[Dict[str, Any]],
    tile_batch_size: Optional[int] = None,
):
    delayed_blocks = image.to_delayed()
    tile_indices = list(np.ndindex(*image.numblocks))
    if client is None:
        results = []
        for index in tile_indices:
            block = delayed_blocks[index].compute()
            tile_kwargs = dict(segmentation_kwargs)
            tile_kwargs["tile_index"] = index
            if model_spec is not None:
                tile_kwargs["model_spec"] = model_spec
            results.append(segment_chunk(block, **tile_kwargs))
        return tile_indices, results

    if tile_batch_size is None or tile_batch_size < 1:
        tile_batch_size = len(tile_indices)

    results: List[Tuple[np.ndarray, np.int32]] = []
    for start in range(0, len(tile_indices), tile_batch_size):
        batch_indices = tile_indices[start:start + tile_batch_size]
        seg_futures = []
        for index in batch_indices:
            block_future = client.compute(delayed_blocks[index])
            tile_kwargs = dict(segmentation_kwargs)
            tile_kwargs["tile_index"] = index
            if model_spec is not None:
                tile_kwargs["model_spec"] = model_spec
            seg_futures.append(
                client.submit(
                    segment_chunk,
                    block_future,
                    pure=False,
                    **tile_kwargs,
                )
            )
        results.extend(client.gather(seg_futures))
    return tile_indices, results


def segment_wsi(
    image,
    block_size,
    overlap,
    iou_depth,
    iou_threshold,
    gpu_ids=None,
    workers_per_gpu=1,
    dask_client=None,
    scheduler_address=None,
    model_path=None,
    model_name="cellsam_general",
    model_version=None,
    debug_memory=False,
    memory_log_every=1,
    tile_batch_size=None,
    **segmentation_kwargs,
):
    """Segment a large image by tiles.

    For multi-worker GPU inference, pass ``gpu_ids`` and ``workers_per_gpu``.
    This creates one process worker per mapping entry
    ``[gpu for gpu in gpu_ids for _ in range(workers_per_gpu)]`` and pins each
    worker to one physical GPU via ``CUDA_VISIBLE_DEVICES``.
    """

    if image.ndim == 2:
        image = image[..., None]

    image = da.asarray(image)
    # balance=True may use suboptimal chunking and be slower
    image = image.rechunk({0:block_size, 1:block_size, -1: -1})

    depth = (overlap, overlap)
    boundary = "periodic"
    image = da.overlap.overlap(image, depth + (0,), boundary)

    client, cluster, created_client = _create_client(
        gpu_ids=gpu_ids,
        workers_per_gpu=workers_per_gpu,
        dask_client=dask_client,
        scheduler_address=scheduler_address,
    )
    normalized_gpu_ids = _normalize_gpu_ids(gpu_ids)
    if client is not None and normalized_gpu_ids is not None:
        worker_gpu_map = _build_worker_gpu_map(normalized_gpu_ids, workers_per_gpu)
        _configure_worker_gpu_mapping(client, worker_gpu_map)

    model = segmentation_kwargs.pop("model", None)
    model_spec = None
    if model is None:
        model_spec = {
            "model_path": model_path,
            "model_name": model_name,
            "model_version": model_version,
        }
    segmentation_kwargs = {
        **segmentation_kwargs,
        "debug_memory": debug_memory,
        "memory_log_every": memory_log_every,
    }

    try:
        labeled_blocks = np.empty(image.numblocks[:-1], dtype=object)
        running_total = np.int32(0)

        total_blocks = np.prod(image.numblocks)
        print(f"Total blocks: {total_blocks}")
        tile_indices, tile_results = _build_tile_futures(
            client=client,
            image=image,
            segmentation_kwargs={**segmentation_kwargs, "model": model},
            model_spec=model_spec,
            tile_batch_size=tile_batch_size,
        )

        for index, result in tqdm(zip(tile_indices, tile_results), total=len(tile_indices)):
            labeled_block, n = result
            n = np.int32(n)
            if n > 0:
                block_label_offset = np.where(labeled_block > 0, running_total, np.int32(0))
                labeled_block = labeled_block + block_label_offset
            running_total = np.int32(running_total + n)

            labeled_blocks[index[:-1]] = labeled_block

        block_labeled = da.block(labeled_blocks.tolist())

        depth = da.overlap.coerce_depth(len(depth), depth)

        if np.prod(block_labeled.numblocks) > 1:
            iou_depth = da.overlap.coerce_depth(len(depth), iou_depth)

            if any(iou_depth[ax] > depth[ax] for ax in depth.keys()):
                raise ValueError("iou_depth (%s) > depth (%s)" % (iou_depth, depth))

            trim_depth = {k: depth[k] - iou_depth[k] for k in depth.keys()}
            block_labeled = da.overlap.trim_internal(
                block_labeled, trim_depth, boundary=boundary
            )
            block_labeled = link_labels(
                block_labeled,
                running_total,
                iou_depth,
                iou_threshold=iou_threshold,
            )
        else:
            iou_depth = da.overlap.coerce_depth(len(depth), iou_depth)

        block_labeled = da.overlap.trim_internal(
            block_labeled, iou_depth, boundary=boundary
        )
        return block_labeled
    finally:
        if created_client and cluster is not None:
            client.close()
            cluster.close()
        elif created_client and client is not None:
            client.close()




def link_labels(block_labeled, total, depth, iou_threshold=1):
    """
    Build a label connectivity graph that groups labels across blocks,
    use this graph to find connected components, and then relabel each
    block according to those.
    """
    label_groups = label_adjacency_graph(block_labeled, total, depth, iou_threshold)
    new_labeling = _label.connected_components_delayed(label_groups)
    return _label.relabel_blocks(block_labeled, new_labeling)


def label_adjacency_graph(labels, nlabels, depth, iou_threshold):
    all_mappings = [da.empty((2, 0), dtype=np.int32, chunks=1)]

    slices_and_axes = get_slices_and_axes(labels.chunks, labels.shape, depth)
    for face_slice, axis in tqdm(slices_and_axes):
        face = labels[face_slice]
        mapped = _across_block_iou_delayed(face.compute(), axis, iou_threshold)
        #TODO: double check this
        if (isinstance(mapped, np.ndarray) and mapped.size == 0):
            continue
        all_mappings.append(mapped) # len is > 0

    i, j = da.concatenate(all_mappings, axis=1)
    result = _label._to_csr_matrix(i, j, nlabels + 1)
    return result


def _across_block_iou_delayed(face, axis, iou_threshold):
    """Delayed version of :func:`_across_block_label_grouping`."""
    _across_block_label_grouping_ = dask.delayed(_across_block_label_iou)
    grouped = _across_block_label_grouping_(face, axis, iou_threshold)
    return da.from_delayed(grouped, shape=(2, np.nan), dtype=np.int32)


def _across_block_label_iou(face, axis, iou_threshold):
    unique = np.unique(face)
    face0, face1 = np.split(face, 2, axis)

    intersection = sk_metrics.confusion_matrix(face0.reshape(-1), face1.reshape(-1))
    sum0 = intersection.sum(axis=0, keepdims=True)
    sum1 = intersection.sum(axis=1, keepdims=True)

    # Note that sum0 and sum1 broadcast to square matrix size.
    union = sum0 + sum1 - intersection

    # Ignore errors with divide by zero, which the np.where sets to zero.
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(intersection > 0, intersection / union, 0)

    labels0, labels1 = np.nonzero(iou >= iou_threshold)

    labels0_orig = unique[labels0]
    labels1_orig = unique[labels1]
    grouped = np.stack([labels0_orig, labels1_orig])
    # try:
    #     grouped = np.stack([labels0_orig, labels1_orig])
    # except Exception as e:
    #     print(e)
    #     return np.array([])

    valid = np.all(grouped != 0, axis=0)  # Discard any mappings with bg pixels
    return grouped[:, valid]


def get_slices_and_axes(chunks, shape, depth):
    ndim = len(shape)
    depth = da.overlap.coerce_depth(ndim, depth)
    slices = da.core.slices_from_chunks(chunks)
    slices_and_axes = []
    for ax in range(ndim):
        for sl in slices:
            if sl[ax].stop == shape[ax]:
                continue
            slice_to_append = list(sl)
            slice_to_append[ax] = slice(
                sl[ax].stop - 2 * depth[ax], sl[ax].stop + 2 * depth[ax]
            )
            slices_and_axes.append((tuple(slice_to_append), ax))
    return slices_and_axes
