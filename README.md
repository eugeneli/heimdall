# <img src="gui/icons/heimdall.png" width="40" alt=""> Heimdall

Local AI video upscaler built for old, low-res footage — DVD rips, TV captures, early web video, home videos — taking 480p or 576p up to ~1080p+ with real texture via a video diffusion model instead of the smeared look you get from basic sharpening. Everything runs locally on your GPU. NVIDIA 5000 series for now due to NVFP4 optimizations.

The upscaling itself is handled by [ReCaVSR](https://github.com/kopperx/ReCaVSR). It does well on hair, fabric, skin, and backgrounds, but like most diffusion models it struggles with small faces: below a certain size it starts hallucinating features that morph from frame to frame leading to what I call "freaky faces." Most of Heimdall exists to keep that under control so people still look like themselves.

The 10-second clips below show the original (just scaled up to match) on the left and the upscaled output on the right. The sitcom uses default settings; the other two change a few options as noted.

Sitcom from DVD, 704x528 -> 1440x1080 (model at 1408x1056):

https://github.com/user-attachments/assets/5804563c-8b70-4dd5-aad2-c651057999bf

Music video, 1280x720 -> 2560x1440. Here, the model works at the full 2560x1440, larger than the app suggests for this source. Part of it waits in main memory, which costs little; the extra pixels make this one render at a bit over half the sitcom's speed:

https://github.com/user-attachments/assets/f2f442ba-b303-43b5-afab-9afd1bcce378

Animation, 1024x576 -> 2048x1152, with the model at full 2048x1152 and **Keep original detail** turned off. Clean line art doesn't have much fine texture to preserve, so letting the model sharpen freely works better here:

https://github.com/user-attachments/assets/3286b874-ec0e-4804-bd63-94baab2615a1

## Screenshots

<img width="1480" height="900" alt="1_main" src="https://github.com/user-attachments/assets/7d4b9ceb-be6c-43ff-bc9b-d6ddf0b3e713" />
<img width="1480" height="900" alt="2_settings" src="https://github.com/user-attachments/assets/3e1f8ef6-568c-4304-a0b9-f7bdd12c7c5f" />
<img width="1480" height="900" alt="3_fix" src="https://github.com/user-attachments/assets/6c70f453-569b-492c-a410-b36a243d3029" />
<img width="1480" height="900" alt="4_render" src="https://github.com/user-attachments/assets/fdf10f2a-8b56-4807-9f3b-7de4a3a50d37" />


## How it works

Open a video and you get a side-by-side view of the original and the upscaled output. Before kicking off a multi-hour render, you can preview a single frame or a 5-second clip anywhere on the timeline, tweak settings, and compare results of different upscalers. Once it looks right, you can render the full video or just a range. Renders can be paused and resumed across restarts, and you can watch the output live as it processes.

Under the hood, the pipeline does the following:

- **Pre-pass:** Scans for scene cuts and faces. Rendering resets at every scene cut so details don't bleed across shots.
- **Face handling:** Faces too small for ReCaVSR are routed to a gentler upscaler (SPAN) that sharpens without hallucinating. Mid-sized faces are blended. Tilted faces are rotated upright for the model and rotated back afterward, since it handles upright faces much better. Faces are found with Windows' built-in face detector. When it misses a head (turned away, partly hidden, or at an odd angle), a pose model (Keypoint R-CNN) finds it from the body's keypoints instead.
- **Post-processing:** Matches brightness and color back to the source, restores real detail (like text and thin lines) where the model over-rewrote it, and re-applies the original grain.
- **Temporal stability:** Stabilizes fine detail along camera motion to cut down on shimmer.
- **Muxing:** Stream-copies the original audio untouched and verifies the output frame count against the source.

Auto-detecting whether a generated face looks "off" isn't reliable, so Heimdall flags likely problem spots on the timeline instead. If something looks weird, draw a box around it, compare a few alternate renders of that region, and pick the best one. It patches directly into the finished video without a full re-render, and changes are undoable.

Interlaced sources (common on DVDs and TV captures) are deinterlaced on input, and dropped or damaged frames are filled in.

## Settings

Heimdall picks reasonable defaults per video, so you usually don't need to touch Settings.

- **Model size:** The resolution ReCaVSR upscales at. Higher means more detail and slower renders. Defaults to the highest resolution that fits in your VRAM.
- **Output size:** Final video resolution. Usually slightly larger than the model size (1080p by default).
- **Small faces:** Controls how small faces are handled. 
  - **SPAN** (default) sharpens gently without inventing features. 
  - **Bicubic** just resizes them. 
  - **Leave to the model** disables "freaky face" protection.
- **Keep original detail:** Blends back source detail the model overwrote (text, logos, thin lines).
  - **Light** (default) keeps things sharp while pulling back minor artifacts.
  - **Auto** blends in more of the source than Light.
  - **Strong** stays closest to the source, at the cost of some softness.
  - **Off** is sharpest, though small faces are more likely to warp.
- **Grain:** Re-applies the source's film or sensor grain so the output doesn't look waxy.
- **Steady detail:** Reduces shimmer on fine detail during camera movement. On **Auto**, it only kicks in on shots that need it.
- **Deinterlacing:** Shown for interlaced sources. **Full motion** is smoothest but takes twice as long.

Under **Advanced**, you can change the output codec (H.264 for compatibility or AV1 for smaller files), quality, upright face rotation, the small-face size threshold, color matching strength, and deblocking for heavily compressed sources.

You can also adjust the **VRAM limit** in Settings. It defaults to a safe cap for your GPU, which you can lower if you need headroom for other apps or raise to give Heimdall more memory.

## Requirements

- **Windows 11** (uses the built-in Windows face detector, with a pose model as backup for heads it misses).
- **NVIDIA RTX 50-series GPU** with a recent driver. Older generations aren't currently supported because part of the model relies on 50-series-only precision formats (NVFP4). Developed and tested on an RTX 5070 (12 GB); other 50-series cards should work but haven't been tested. Minimum 8 GB VRAM—if a render needs more than you have, it offloads to system RAM (same quality but slower).
- **System RAM:** Up to ~6 GB free on top of your normal usage when offloading.
- **Disk space:** Enough for the final video plus temporary render files. Heimdall estimates this upfront and won't start if you're short.
- **Model files** (downloaded automatically on first launch, or manually if running from source).

On an RTX 5070, standard-definition footage runs at roughly 15–25 seconds per 300 frames, so a 2-hour movie takes around 2–4 hours. Your first preview on a new machine takes an extra minute or so while GPU kernels compile; Heimdall starts compiling them in the background on launch, so you usually won't hit the wait.

## Installing

Grab the zip from the [latest release](../../releases/latest), extract it somewhere writable, and run `Heimdall.exe`. On first launch, it downloads about 9 GB of dependencies (Python packages and model weights) from their original sources and verifies checksums. Downloads resume if interrupted.

Everything lives inside that folder: models, settings, projects, and compiled kernels. To uninstall, just delete the folder. Finished videos go wherever you choose to save them.

If the install path contains non-ASCII characters, Windows needs 8.3 short paths enabled (true on most systems). If setup complains about the path, move the folder somewhere simple like `C:\Heimdall`.

### From source

Requires Python 3.13, PyTorch with CUDA, the packages in `requirements.txt`, and PySide6. Download the model files into the following folders:

| File | Put it in | Source |
|---|---|---|
| `transformer_int8_convrot.safetensors` | `models/recavsr/` | [PedroMarinhoDev/ReCaVSR-ComfyUI](https://huggingface.co/PedroMarinhoDev/ReCaVSR-ComfyUI) |
| `flashdecoder.safetensors`, `prompt.safetensors` | `models/recavsr/` | [kopper/ReCaVSR](https://huggingface.co/kopper/ReCaVSR) |
| `2xNomosUni_span_multijpg.safetensors` | `models/` | [Phhofm/models](https://github.com/Phhofm/models/releases/tag/2xNomosUni_span_multijpg) |
| `keypointrcnn_resnet50_fpn_coco-fc266e95.pth` | `%USERPROFILE%\.cache\torch\hub\checkpoints\` | [download.pytorch.org](https://download.pytorch.org/models/keypointrcnn_resnet50_fpn_coco-fc266e95.pth) |

Then launch the GUI with `python -I -X utf8 upscaler_gui.py`, optionally followed by a video path.

## Licenses

The model code in `standalone/recavsr/` is Apache-2.0 (see [NOTICE](standalone/recavsr/NOTICE)). The model weights have their own licenses—check them before redistributing.
