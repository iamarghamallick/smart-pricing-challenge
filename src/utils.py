"""
Utility functions for image downloading, caching, and data handling.
"""

import os
import requests
from pathlib import Path
from typing import List, Optional
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_image_hash(url: str) -> str:
    """Generate a unique hash for an image URL."""
    return hashlib.md5(url.encode()).hexdigest()


def download_single_image(url: str, save_dir: str, timeout: int = 10) -> Optional[str]:
    """
    Download a single image from URL and save to disk.

    Args:
        url: Image URL
        save_dir: Directory to save images
        timeout: Request timeout in seconds

    Returns:
        Path to saved image or None if download failed
    """
    try:
        # Create unique filename from URL hash
        image_hash = get_image_hash(url)
        image_ext = url.split(".")[-1].split("?")[0][
            :4
        ]  # Get extension, handle query params
        if image_ext not in ["jpg", "jpeg", "png", "webp"]:
            image_ext = "jpg"

        save_path = os.path.join(save_dir, f"{image_hash}.{image_ext}")

        # Skip if already downloaded
        if os.path.exists(save_path):
            return save_path

        # Download image
        response = requests.get(url, timeout=timeout, stream=True)
        response.raise_for_status()

        # Save image
        with open(save_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        return save_path

    except Exception as e:
        logger.warning(f"Failed to download {url}: {str(e)}")
        return None


def download_images(
    image_urls: List[str],
    save_dir: str = "data/images",
    max_workers: int = 10,
    timeout: int = 10,
) -> List[Optional[str]]:
    """
    Download multiple images in parallel with caching.

    Args:
        image_urls: List of image URLs
        save_dir: Directory to save images
        max_workers: Number of parallel download threads
        timeout: Request timeout in seconds

    Returns:
        List of paths to saved images (None for failed downloads)
    """
    # Create save directory
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    # Download images in parallel
    image_paths = [None] * len(image_urls)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all download tasks
        future_to_idx = {
            executor.submit(download_single_image, url, save_dir, timeout): idx
            for idx, url in enumerate(image_urls)
        }

        # Process completed downloads with progress bar
        for future in tqdm(
            as_completed(future_to_idx),
            total=len(image_urls),
            desc="Downloading images",
        ):
            idx = future_to_idx[future]
            try:
                image_paths[idx] = future.result()
            except Exception as e:
                logger.error(f"Error processing image {idx}: {str(e)}")
                image_paths[idx] = None

    success_count = sum(1 for p in image_paths if p is not None)
    logger.info(
        f"Successfully downloaded/cached {success_count}/{len(image_urls)} images"
    )

    return image_paths


def create_placeholder_image_path(save_dir: str = "data/images") -> str:
    """
    Create a placeholder image for failed downloads.
    Returns path to placeholder image.
    """
    import numpy as np
    from PIL import Image

    placeholder_path = os.path.join(save_dir, "placeholder.jpg")

    if not os.path.exists(placeholder_path):
        # Create a simple gray placeholder image
        img = Image.fromarray(np.full((224, 224, 3), 128, dtype=np.uint8))
        img.save(placeholder_path)

    return placeholder_path
