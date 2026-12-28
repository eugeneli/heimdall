# <img src="gui/icons/heimdall.png" width="40" alt=""> Heimdall

<img width="1480" height="900" alt="1_start" src="https://github.com/user-attachments/assets/528898f9-c492-4708-bb54-8810fa53ecb7" />


Heimdall is a local AI video upscaler built for low-res footage.

It brings 480p/576p up to ~1080p+ on your GPU using [ReCaVSR](https://github.com/kopperx/ReCaVSR) with a desktop app built around keeping faces, detail, and motion accurate

ReCaVSR is great at hair, fabric, skin, and backgrounds, but like most video diffusion models it hallucinates on small, obscured, or sideways faces — morphing them from frame to frame ("freaky faces"). Most of Heimdall is built around fixing that.

## What Heimdall adds on top of ReCaVSR

- **Tilted-face uprighting:** ReCaVSR was mostly trained on upright faces, so tilted heads can come out distorted. Heimdall detects tilted faces (≥ 35°), crops and rotates them upright for ReCaVSR, then blends them back in.
- **Pose-detector backup for hidden faces:** The system's built-in face detector (Windows' or Apple's) misses heads that are turned away, partly obscured, or under hair. A pose model (Keypoint R-CNN) predicts them from body keypoints instead.
- **Small-face routing:** Faces too small for diffusion are sent to a gentler upscaler (SPAN) that sharpens without inventing features, with smooth blending across the cutoff size.
- **No hallucination buildup:** Restarts ReCaVSR at scene cuts and every 245 frames with a short crossfade so textures don't drift across a shot.
- **Original detail & grain:** Blends real thin detail (text, logos, wires) back in where the model redrew it, and matches the source's grain so the output doesn't look waxy.
- **Motion-aware steadying:** Stabilizes fine detail along camera motion to cut down shimmer on pans and handheld shots.
- **Region fix tool:** Flags risky spots on the timeline for manual review. Draw a tracking box, upscale using different methods, compare alternate versions side by side, and patch only the affected areas into the finished video.
- **Real-world video handling:** Deinterlaces on the fly, fills dropped/damaged frames to keep audio in sync, and supports pausing/resuming long renders across restarts.

## Samples

10-second clips — original on the left, upscaled on the right.

**Sitcom from DVD** — 704×528 → 1440×1080 (model at 1408×1056):

https://github.com/user-attachments/assets/5804563c-8b70-4dd5-aad2-c651057999bf

**Music video** — 1280x720 -> 2560x1440, with the model at the full 2560x1440 and **Keep original detail** turned off. The clip is cropped in to follow one singer:

https://github.com/user-attachments/assets/4d4e4df5-8482-4b8c-834f-a28ffcaadf5f

**Animation** — 1024×576 → 2048×1152 (model at full 2048×1152, **Keep original detail** off so clean line art sharpens freely):

https://github.com/user-attachments/assets/3286b874-ec0e-4804-bd63-94baab2615a1

## Screenshots

<img width="1480" height="900" alt="3_settings" src="https://github.com/user-attachments/assets/b4ced343-c05d-48de-82a2-8ec42efcdb36" />
<img width="1480" height="900" alt="4_fix" src="https://github.com/user-attachments/assets/5cbbc255-0e11-4a60-9663-20ae8091ffb1" />
<img width="1480" height="900" alt="5_render" src="https://github.com/user-attachments/assets/d1c5733f-fd05-4daa-8a9e-974a22925c2b" />

## Usage

Open a video to compare original vs. upscaled side by side. Preview a single frame or 5 seconds anywhere on the timeline, tweak settings if needed, then render the whole video or a range (with live preview and pause/resume). Audio is copied over directly when possible and frame counts are verified against the source.

## Settings

Heimdall picks reasonable defaults per video, so you usually don't need to change anything.

- **Model size:** The resolution ReCaVSR upscales at. Higher means more detail and slower renders. Defaults to the highest resolution that fits in your VRAM (on a Mac: in its memory).
- **Output size:** Final video resolution. (1080p by default).
- **Small faces:** Controls how small faces are handled. 
  - **SPAN** (default) sharpens gently without inventing features. 
  - **Bicubic** just resizes them. 
  - **Leave to the model** disables "freaky face" protection.
- **Keep original detail:** Blends back source detail the model overwrote (text, logos, thin lines).
  - **Light** (default) keeps things sharp while pulling back minor artifacts.
  - **Auto** blends in more of the source than Light.
  - **Strong** stays closest to the source, at the cost of some softness.
  - **Off** is sharpest, though small faces are more likely to warp.
- **Grain:** Re-applies the source's film/sensor grain so the output doesn't look waxy.
- **Steady detail:** Reduces shimmer on fine detail during camera movement. On **Auto**, it only kicks in on shots that need it.
- **Skip frames (beta):** Trades some quality for speed. Off by default. When on, frames that change little are made from the frames around them instead of going through the model. Renders take about 5 to 30% less time. Calm scenes gain the most, but their sharpness can vary. It also needs a bit more VRAM.
- **Deinterlacing:** Shown for interlaced sources, and under **More** for everything else. **Full motion** is smoothest but takes twice as long.

Under **More**, you can change the video format (H.264 in 10-bit or 8-bit, or AV1), quality, upright face rotation, the small-face size threshold, color matching strength, and deblocking for heavily compressed sources.

You can also adjust the **Memory limit** there. It defaults to a safe cap for your GPU, which you can lower if you need headroom for other apps or raise to give Heimdall more memory.

## Speed

| Model size | Good for | RTX 5070 (12 GB) | M2 Pro (19 GPU cores, 32 GB) |
|---|---|---|---|
| 1408×1056 | 4:3 SD video (suggested size) | ~16 fps | ~2 fps |
| 1472×832 | Widescreen video, below the suggested size | ~25 fps | ~3 fps |
| **2-hour movie** | | **about 2–3.5 hours** | **about 15–30 hours** |
| **Usage while rendering** | | ~97% GPU | ~95% GPU and ~95% Neural Engine |

### Mac Only:

The model is split across two parts of the Apple chip, which work simultaneously:

- **GPU (Metal):** attention, decoding, and the finishing steps, using custom Metal kernels.
- **Neural Engine (Core ML):** the rest of the work in most of the model's blocks (29 of 30 on an M2 Pro).

On first launch, Heimdall times both and picks the split that keeps them equally busy.


## Requirements

### Windows

- **Windows 11**
- **NVIDIA RTX 50-series GPU** (recent driver, ≥ 8 GB VRAM) — relies on 50-series NVFP4 precision. Developed and tested on an RTX 5070 (12 GB); smaller cards automatically offload parts of the model to system RAM (same output, slower, up to ~6 GB extra RAM).
- **Disk space:** About 16 GB for installing. Rendering needs the final output size plus temporary render segments.

Kernels compile in the background on launch, so your first preview usually won't wait the extra minute.

### Mac

- **Apple chip** with **24 GB of memory or more**, macOS 15 or newer. Developed and tested on an M2 Pro with 19 GPU cores and 32 GB; other chips should work but haven't been tried.
- **Disk space:** About 20 GB for installing.

Part of the model runs on the GPU and part on the Neural Engine. On the M2 Pro, SD video renders at roughly **2 frames per second** at the suggested model size, so a 2-hour movie takes about a day. A smaller **Model size** is faster, and you can pause and resume, even after a restart.

To keep previews quick, the model starts at most about 50 frames before the spot you preview (80 with **Skip frames**). Deep in a long shot, a preview is therefore very close to the finished video, but not identical.

## Installing

### Windows

Download the zip from the [latest release](../../releases/latest), extract it somewhere writable (e.g. `C:\Heimdall`), and run `Heimdall.exe`. First launch downloads ~9 GB of Python packages and model weights.

To uninstall, delete the folder. If your install path contains non-ASCII characters and setup fails, move it to a simple ASCII path.

### Mac

1. Download `Heimdall-…-mac.zip` from the [latest release](../../releases/latest), unzip it, and move `Heimdall.app` to Applications.
2. Open it. The app isn't signed with an Apple Developer ID, so macOS blocks it the first time. Click **Done**, then go to **System Settings > Privacy & Security**, scroll down, and click **Open Anyway** next to Heimdall.
3. The first start downloads ~7 GB of Python packages and model weights, then prepares the Neural Engine for your Mac. That happens once and takes a few minutes.

Everything is kept in `~/Library/Application Support/Heimdall`. To uninstall, delete that folder and the app.

### From source

On a Mac, install the packages listed in `mac/setup_mac.py` instead, and run `python mac/calibrate.py` once.

On Windows: requires Python 3.13, PyTorch with CUDA, `requirements.txt`, and PySide6. Place the weights here:

| File | Put it in | Source |
|---|---|---|
| `transformer_int8_convrot.safetensors` | `models/recavsr/` | [PedroMarinhoDev/ReCaVSR-ComfyUI](https://huggingface.co/PedroMarinhoDev/ReCaVSR-ComfyUI) |
| `flashdecoder.safetensors`, `prompt.safetensors` | `models/recavsr/` | [kopper/ReCaVSR](https://huggingface.co/kopper/ReCaVSR) |
| `2xNomosUni_span_multijpg.safetensors` | `models/` | [Phhofm/models](https://github.com/Phhofm/models/releases/tag/2xNomosUni_span_multijpg) |
| `keypointrcnn_resnet50_fpn_coco-fc266e95.pth` | `%USERPROFILE%\.cache\torch\hub\checkpoints\` (Mac: `~/.cache/torch/hub/checkpoints/`) | [download.pytorch.org](https://download.pytorch.org/models/keypointrcnn_resnet50_fpn_coco-fc266e95.pth) |

Run with `python -I -X utf8 upscaler_gui.py [video]`.

## Licenses

Model code in `standalone/recavsr/` is Apache-2.0 (see [NOTICE](standalone/recavsr/NOTICE)). Model weights have their own licenses — check them before redistributing.
