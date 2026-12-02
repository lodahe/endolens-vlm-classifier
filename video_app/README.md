# Endoscopy Video Archive

With Conda or the configured Python environment on PATH, run `Start_Video_App.cmd` to launch and open the browser. Keep its console open while using the app.

Use the [model dependencies and local files listed in the main README](../README.md#local-dependencies). From an Anaconda Prompt opened at the repository root:

```bat
conda activate vlm
python -m pip install -r video_app\requirements.txt
python video_app\main.py
```

Open [localhost:7861](http://127.0.0.1:7861). Choose an AVI or H.264 MP4, pick 0.5, 1 or 2 fps and select **Analyze video**. AVI and other non-MP4 uploads are automatically converted to a temporary H.264 preview without audio. Inference runs on the uploaded video. Playback ticks, the two colored tracks and the clickable segment list use the inferred timestamps. **Export JSON** saves the segment list and frame-level scores.

[HyperKvasir at Simula](https://datasets.simula.no/hyper-kvasir/) and the [official OSF project](https://osf.io/mh9sj/) provide the source videos. The [labeled video ZIP](https://datasets.simula.no/downloads/hyper-kvasir/hyper-kvasir-labeled-videos.zip) is 25.2 GB. Start with a short clip from the labeled video collection; the entire collection is unnecessary for a smoke test. Dataset class labels alone do not supply the onset and offset ground truth needed to validate this app.

## Inference and timestamps

- Uses the same local Qwen2.5-VL 3B base, final 23-class LoRA checkpoint and frozen class labels as the image app.
- Coarse sampling defaults to 1 fps. If the intended frame is weak, it looks for a nearby usable frame within 0.25 s. Exposure and sharpness checks are calculated on a cropped grayscale view with NumPy. Only near-black or near-white frames are hard rejected by these checks.
- Scores all 23 candidates using mean answer-token log probability and retains the top two scores. Candidate findings and landmark transitions trigger 4 fps local refinement. A second candidate within 0.5 mean log-probability units can also trigger refinement. This video rule and the quality cutoffs are provisional.
- Landmark labels need repeated support. A brief gap can inherit its landmark from matching neighbors. Findings need repeated positive support; isolated or competing findings are surfaced for review. A dyed lifted polyp contributes to the polyp finding.
- Finding boundaries are observed-positive timestamps. A review segment uses nearby sample midpoints for navigation. A segment with no confirmed finding says only what the classifier has confirmed. The browser plays the video with interactive annotations; JSON is the export format. Refreshing the page restores the current analysis and playback position while the server stays running.

For comparison, annotate a few real clips with visible event intervals and evaluate event recall, false alerts per minute, timestamp errors and inference runtime at 0.5/1/2 fps.
