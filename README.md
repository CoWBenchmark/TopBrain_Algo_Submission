# TopBrain 2026 Algorithm Submission Template 🔝🧠

This repo is the **algorithm submission template** for [**TopBrain 2026 challenge**](https://topbrain2026.grand-challenge.org) on grand-challnge (GC).
With a few lines of code, you can modify this repo to generate the Docker container and take part in the TopBrain challenge!

## Important Notes

* **Input interface compatible with the TopAneu template:** This submission template uses the same input interface as the TopaNeu submission template, allowing participants to **migrate their existing `inference.py` directly with no changes** to the inference logic.

* **If you want more flexibility (i.e. customize this repo beyond `inference.py` file or not using this template repo at all)**, then simply ensure that your docker container can:
  1. read from the input interface that supplies **one `.mha` image**:

        > Head MR Angiography (Image) at **`/input/images/head-mr-angio/<uuid>.mha`**
        >
        > Head CT Angiography (Image) at **`/input/images/head-ct-angio/<uuid>.mha`**

  2. write to the output interface

    * **Task-1 -> one `.mha` segmentation mask**:

        > Vessel Segmentation to **`/output/images/extended-head-angio-segmentation/<uuid>.mha`**

    * **Task-2 -> one `.json` detection JSON**:

        > Stenosis Detection to **`/output/head-vessel-stenosis-detection.json`**

* **If you are new to the GC submission system**, we recommend that you clone this repo locally and use it as a template, **which only requires a few simple steps to build a submission container!**
The steps are easily done, and you just follow the `TODO` in one file!

    1. Clone this repo locally
    2. Add your algorithm by editing the **`./inference.py`** file
    3. Submit your algorithm by
        - `bash ./save.sh` to create a `tar.gz` of your docker container and upload to GC
        - see GC documentation "Option 2 (Uploading the container image)": [how to deploy your container](https://grand-challenge.org/documentation/test-and-deploy-your-container/)


  For more information on **using this repo as a template, please refer to [Use This Repo as a Template](#use-this-repo-as-a-template)** below.


* **Submission portal links**. We have four submission portals for TB56 track (Task-1) and stenosis-detection track (Task-2), each with one portal for the validation phase and one for the final-test phase:
    * Submit to [Validation TB56 Track](https://topbrain2026.grand-challenge.org/evaluation/validation-tb56-seg/submissions/create/)
    * Submit to [Final Test TB56 Track](https://topbrain2026.grand-challenge.org/evaluation/finaltest-tb56-seg/submissions/create/)
    * Submit to [Validation Stenosis-Det Track](https://topbrain2026.grand-challenge.org/evaluation/validation-stenosis-det/submissions/create/)
    * Submit to [Final Test Stenosis-Det Track](https://topbrain2026.grand-challenge.org/evaluation/finaltest-stenosis-det/submissions/create/)

    Please use the validation submission portals to make sure your docker containers work as intended.
    You can submit to validation phases with a daily limit until they close.
    But final test phases only allow for **one** submission.

---

## Use This Repo as a Template

### Edit `./inference.py`

You can adapt the `inference.py` file. We have marked the most relevant parts you need to change with **`TODO`**.

For each test case, the output of your algorithm must be a SimpleITK Image file with the same shape, orientation, and spacing as the input image.

Simply do the following **3** `TODO`s in the `inference.py` file:

Firstly, specify which task you are submitting to, whether it is the task-1 for vessel segmentation or task-2 for stenosis detection:

```python
#######################################################################################
# TODO-0:
# Select your submission task:
#   1 = VESSEL_SEGMENTATION
TASK = Task.VESSEL_SEGMENTATION 
#   2 = STENOSIS_DETECTION
TASK = Task.STENOSIS_DETECTION
# END OF TODO-0
#######################################################################################
```

Next, tell us if you use pytorch:

```python
#######################################################################################
# TODO-1:
# if you use pytorch, we have a util to show torch and cuda status
do_you_use_pytorch_cuda = False  # True or False
# END OF TODO-1
#######################################################################################
```

Then, in the `infer_ct()` and `infer_mr()` functions, implement your inference algorithm there, and whatever you do,
**just return us a `SimpleITK.Image` file** of the same geometry as the input image for segmentation task, **or a `JSON` file for stenosis detection**. We will handle the rest of the file conversion and output saving etc from there onwards.

```python
#######################################################################################
# TODO-2:
def infer_ct(img: sitk.Image) -> sitk.Image | dict:
    """Runs inference on CTA images"""
    # You are free to change everything! Just return to us
    #   > for task-1, a SimpleITK Image for the mask
    #   > for task-2, a JSON for the detection
    return res

def infer_mr(img: sitk.Image) -> sitk.Image | dict:
    """Runs inference on MRA images"""
    # You are free to change everything! Just return to us
    #   > for task-1, a SimpleITK Image for the mask
    #   > for task-2, a JSON for the detection
    return res

# END OF TODO-2
#######################################################################################
```

#### Running inference locally

You can run inference locally by executing the script `main.py`. The `main.py` also serves as the entrypoint for the Docker container.

**NOTE: You don't need to change anything in the `main.py` script.**

### Testing and building Docker container

Update your `requirements.txt` for your required python libraries.

Make the necessary changes to the `Dockerfile`:

* Choose a suitable base image if necessary to build your container (e.g., Tensorflow or Pytorch or even Ubuntu, or a different version of Python base image)
* Note on image selection:
  - **`cuda12.6` is required for the T4 GPU instances used on Grand Challenge!** The 'runtime' image is sufficient for inference; 'devel' is only needed if you compile custom CUDA kernels
* Make sure that all required source files (such as model weights and python scripts) are copied to the Docker container with `COPY` in your `Dockerfile`

```docker
COPY --chown=user:user <somefile> /opt/app/
```

Alternatively, you can upload your method's model separately from the container image as a tarball (.tar.gz) on Grand Challenge (Your algorithm > Models). (See `inference.py` comments for details.) If provided, the tarball will be extracted to `/opt/ml/model/` at runtime.

#### **Test your container!**

**Highly recommended to test your container by `bash ./test_run.sh <1|2>  (task 1 = segmentation, 2 = detection ; required)` locally**. This will mimic the GC docker running environment and input to your docker container any mha files you provide in the `./test/input` folder. It will check the output predictions against what you provide in `./test/expected_output/`:

```bash
################
# in test_run.sh
# TODO: Provide the expected output segmentation mask of your algorithm in ./test/expected_output/
# TODO: In the python code snippet below change the following if necessary:

  if [[ "$interface_dir" == "interf0" ]]; then
    EXPECTED_SEG_MASK="expected_output_dummy_mra.mha"
    EXPECTED_DET_JSON="expected_output_dummy_mra.json"
  else
    EXPECTED_SEG_MASK="expected_output_dummy_cta.mha"
    EXPECTED_DET_JSON="expected_output_dummy_cta.json"
  fi
################

bash ./test_run.sh <1|2>
```

**Change the input test images in `test/input/`, and the expected output in `test/expected_output/` to validate your algorithm works in the form of a Docker container**.

**Note:** the GC environment will process the test images sequentially one image at a time. So, there should only be a CT image or a MR image in the corresponding input folders.

Currently, you find `test/input/interf0/images/head-mr-angio/example_input_dummy_mra.mha` and `test/input/interf1/images/head-ct-angio/example_input_dummy_cta.mha` in the input folder.

Please note that GC environment has a limit on
* Container size must be under 10GB ⚠️
* Usable main memory of at most 31 GiB DRAM ⚠️ (1 GB is reserved by GC, so 32 - 1 = 31)
  * The `test_run.sh` simulates this limitation locally. So make sure you test your container with our `test_run.sh` first!
  * _The default for newly created algorithms is 16GB._  **New in GC: You need to update the memory setting AFTER algorithm upload!** Here are the steps to change the memory used for your algorithm. 1) **After** you have uploaded the algorithm Docker, go to your **algorithm's page** and click **"Update Settings"**; 2) Fill in a number of **at most 32** in **"Job requires memory gb**; 3) **32 GB** correspond to the **`2xlarge`** instance type. (_You do not have to adjust the memory if you are okay with the 16GB default._)
<img src="https://public.grand-challenge-user-content.org/i/2025/09/08/8dc690ed-5384-4733-b4f7-657b8963dde3.png" alt="step1" width="500" />
<img src="https://public.grand-challenge-user-content.org/i/2025/09/08/586c414f-f0ac-43f6-ad19-5a2c2c4ad56b.png" alt="step2" width="500" />
<img src="https://public.grand-challenge-user-content.org/i/2025/09/08/fd94c4b3-5114-42da-ab4f-562dd189747d.png" alt="step3" width="500" />

### Export and Submit

Run `bash ./save.sh` to package your docker container image. This will create a `.tar.gz` file ready for upload to one of our GC submission portals.

### Make a Challenge Submission

Please refer to the GC documentation on
* ["Submitting your Algorithm container"](https://grand-challenge.org/documentation/making-a-challenge-submission/#submitting-your-algorithm-container)
  * espeically the **["Submission tips"](https://grand-challenge.org/documentation/making-a-challenge-submission/#submission-tips)**.

_NOTE: It is **recommended to use the GC to "Try Out Algorithm" first**:_
> Once your container is active, please test it out before submitting it to the challenge, you can upload data using the "Try Out Algorithm" button. Please use a representative image and check that the outputs are what you expect. You can inspect the error messages on the Results page of your algorithm.

---

And that is it! 🤠
All the best for the submission process.
Please reach out to us by leaving an issue on this repo or on our challenge forum.
