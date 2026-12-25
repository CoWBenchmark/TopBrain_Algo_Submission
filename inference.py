"""
This is an example for an inference function for your models
"""

from enum import IntEnum

import numpy as np
import SimpleITK as sitk


class Task(IntEnum):
    VESSEL_SEGMENTATION = 1
    STENOSIS_DETECTION = 2


#######################################################################################
# TODO-0:
# Select your submission task:
#   1 = VESSEL_SEGMENTATION
TASK = Task.VESSEL_SEGMENTATION
#   2 = STENOSIS_DETECTION
TASK = Task.STENOSIS_DETECTION
# END OF TODO-0
#######################################################################################


#######################################################################################
# TODO-1:
# if you use pytorch, we have a util to show torch and cuda status
do_you_use_pytorch_cuda = False  # True or False
# END OF TODO-1
#######################################################################################


#######################################################################################
# TODO-2:
# place your own prediction algorithm here.
# You are free to change everything! Just return to us
#   > for task-1, a SimpleITK Image for the mask
#   > for task-2, a JSON for the detection
# NOTE: If you extract the array from SimpleITK, note that
#              SimpleITK npy array axis order is (z,y,x).
# NOTE: You can also put files in the `resources` folder (e.g. model weights),
# Remember to copy them in the Dockerfile!
# COPY --chown=user:user resources /opt/app/resources
# Or you can upload data to grandchallenge alongside your container, see below.


def infer_ct(img: sitk.Image) -> sitk.Image | dict:
    """Runs inference on CTA images

    Args:
        img (sitk.Image): The image to predict on.

    Returns:
        Task-1: sitk.Image: The generated mask
        Task-2: dict of "stenoses" and "missing" lists
    """
    # You can store everything your algorithm needs inside this container using Dockerfile:
    # # COPY --chown=user:user resources /opt/app/resources
    # Or you can upload data to grandchallenge alongside your container, for example model weights.
    # Your model weights will be extracted to the `model_dir` at runtime on Grand Challenge
    # Note: when testing locally, the local `./model` directory is mounted here.
    # Eventually, you should upload it as a tarball to Grand Challenge!
    # Go to Algorithm and upload it under Models.
    # Here's how you can access it in the container on GC
    # model_dir = Path("/opt/ml/model")
    # with open(
    #     model_dir / "a_tarball_subdirectory" / "some_tarball_resource.txt", "r"
    # ) as f:
    #     print(f.read())

    # Convert SimpleITK Image to a Numpy array
    # NOTE: SimpleITK npy axis ordering is (z,y,x)!
    img_array = sitk.GetArrayFromImage(img)

    # reorder from (z,y,x) to (x,y,z)
    img_array = img_array.transpose((2, 1, 0))

    if TASK == 1:
        # For now, let us make bogus predictions
        res_arr = np.ones_like(img_array, dtype=np.uint8)

        # Reorder array from (x,y,z) to (z,y,x) before using sitk.GetImageFromArray
        res_arr = res_arr.transpose((2, 1, 0)).astype(np.uint8)

        # Converting prediction array back to SimpleITK
        res = sitk.GetImageFromArray(res_arr.astype(np.uint8))

        # copying the metadata from the original image
        # Copies the Origin, Spacing, and Direction from the source image
        res.CopyInformation(img)

    else:
        # from test/expected_output/expected_output_dummy_cta.json
        res = {
            "stenoses": [{"vessel": "L-A1A2", "grade": "occlusion"}],
            "missing": ["L-ICA-C6-C7", "L-M1", "L-M2", "L-OA", "L-ICA-C1-C5", "R-TS"],
        }

    return res


def infer_mr(img: sitk.Image) -> sitk.Image | dict:
    """Runs inference on MRA images

    Args:
        img (sitk.Image): The image to predict on.

    Returns:
        Task-1: sitk.Image: The generated mask
        Task-2: dict of "stenoses" and "missing" lists
    """
    # You can store everything your algorithm needs inside this container using Dockerfile:
    # # COPY --chown=user:user resources /opt/app/resources
    # Or you can upload data to grandchallenge alongside your container, for example model weights.
    # Your model weights will be extracted to the `model_dir` at runtime on Grand Challenge
    # Note: when testing locally, the local `./model` directory is mounted here.
    # Eventually, you should upload it as a tarball to Grand Challenge!
    # Go to Algorithm and upload it under Models.
    # Here's how you can access it in the container on GC
    # model_dir = Path("/opt/ml/model")
    # with open(
    #     model_dir / "a_tarball_subdirectory" / "some_tarball_resource.txt", "r"
    # ) as f:
    #     print(f.read())

    # Convert SimpleITK Image to a Numpy array
    # NOTE: SimpleITK npy axis ordering is (z,y,x)!
    img_array = sitk.GetArrayFromImage(img)

    # reorder from (z,y,x) to (x,y,z)
    img_array = img_array.transpose((2, 1, 0))

    if TASK == 1:
        # For now, let us make bogus predictions
        res_arr = np.ones_like(img_array, dtype=np.uint8)

        # Reorder array from (x,y,z) to (z,y,x) before using sitk.GetImageFromArray
        res_arr = res_arr.transpose((2, 1, 0)).astype(np.uint8)

        # Converting prediction array back to SimpleITK
        res = sitk.GetImageFromArray(res_arr.astype(np.uint8))

        # copying the metadata from the original image
        # Copies the Origin, Spacing, and Direction from the source image
        res.CopyInformation(img)

    else:
        # from test/expected_output/expected_output_dummy_mra.json
        res = {
            "stenoses": [
                {"vessel": "L-P1P2", "grade": "occlusion"},
                {"vessel": "R-P1P2", "grade": "severe"},
                {"vessel": "L-VA", "grade": "moderate"},
                {"vessel": "R-M2", "grade": "occlusion"},
                {"vessel": "L-M2", "grade": "occlusion"},
                {"vessel": "R-ICA-C6-C7", "grade": "moderate"},
            ],
            "missing": [],
        }

    return res


# END OF TODO-2
#######################################################################################
