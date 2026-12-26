# Stormlight — Phone Wallpaper Video

A seamless, vertical live wallpaper made from a single portrait mountain scene.

![Cover frame](output/cover.jpg)

**Direct files:** [storm-peak-wallpaper-1080x2400.mp4](output/storm-peak-wallpaper-1080x2400.mp4) · [cover.jpg](output/cover.jpg)

Open `index.html` (or serve this folder) to watch the loop in a phone frame and download the video or still.

## Specifications

| Property | Value |
| --- | --- |
| Resolution | 1080 × 2400 (9:20 portrait) |
| Length | 15.0 seconds, seamless loop (450 frames) |
| Frame rate | 30 fps |
| Video | H.264 High @ Level 5.0, yuv420p, BT.709 limited range |
| Audio | None (silent wallpaper) |
| Bitrate / size | about 9.0 Mb/s, 16.0 MiB |
| Container | MP4 with fast-start (moov before mdat) |

## What moves

- **Cloud ribbons.** Two procedural cloud layers slide left across the summit: broad billows wrap the lit face, and finer wisps curl over the top. The existing cloud bank and storm sky gently churn behind them, while the lit rock and green foreground stay rigid.
- **Valley mist.** Two cool fog layers drift in opposite directions between the dark ridges and the forested slope.
- **Light and shadow.** Drifting cloud shadow and a slow pulse change the sunlight on the warm rock. Soft sunbeams spill from the bright cloud gap on the right, and the glow there breathes.
- **Camera.** A slow 2.4% push-in and a few pixels of drift keep the frame alive without showing off.

Every motion uses whole cycles per 15-second loop, so the last frame flows into the first. A static fine dither protects dark gradients from banding.

## Using it as a phone wallpaper

The file has no audio and uses H.264 High profile with `yuv420p`, which most phones play. Pick this MP4 in your phone's built-in video-wallpaper feature, or use a live-wallpaper app:

- **Android:** Wallpaper settings → Live wallpaper → choose the video, or use a video live-wallpaper app. Enable looping if the app asks.
- **iPhone:** use a live-wallpaper app that turns the clip into a Live Photo, then set it as the lock screen.

## Preview page

`index.html` and `styles.css` are a small static page with a phone mockup playing the loop and download buttons for the MP4 and cover. No build step is needed.

```bash
python3 scripts/preview_server.py
# open http://localhost:3000
```

The tiny preview server adds HTTP Range support (206 Partial Content), which keeps video looping, pausing, and replaying reliable. Use `--port` or `--bind` to change where it listens.

## Files

| Path | Purpose |
| --- | --- |
| `output/storm-peak-wallpaper-1080x2400.mp4` | Final wallpaper video |
| `output/cover.jpg` | First frame at full resolution (also the page poster) |
| `assets/source.jpg` | Portrait base scene (752 × 1392) |
| `scripts/render_wallpaper.py` | Complete renderer and encoder |
| `scripts/preview_server.py` | Local static preview server with byte-range support |
| `index.html`, `styles.css` | Static preview and download page |
| `requirements.txt` | Python packages needed to rebuild |

## Rebuild

Requires Python 3.10+ (tested on Python 3.12). FFmpeg is taken from the system or from the `imageio-ffmpeg` wheel.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 scripts/render_wallpaper.py
```

The full render takes about 3.5–4 minutes on a 2-core cloud CPU and writes both the MP4 and `output/cover.jpg`. Useful options:

```bash
# Preview stills at chosen points in the loop (0 to 1)
python3 scripts/render_wallpaper.py --stills 0,0.25,0.5,0.75 --stills-dir work/preview

# Faster half-size draft
python3 scripts/render_wallpaper.py --width 432 --height 960 --preset veryfast --crf 20 --out work/draft.mp4
```

Run `python3 scripts/render_wallpaper.py --help` for all options (`--width`, `--height`, `--fps`, `--seconds`, `--preset`, `--crf`, `--seed`, `--source`, `--out`, `--cover`).

## How it works

1. The base scene is upscaled to a 1.08× working canvas (1166 × 2592) with Lanczos resampling and mild sharpening.
2. A periodic camera transform crops 1080 × 2400 from that canvas. A soft, cloud-only displacement field churns the storm sky and cloud bank in place while protecting the sunlit rock and green foreground.
3. Periodic tileable fractal noise, domain-warped on a 360 × 800 grid, drives the cloud ribbons, valley mist, drifting cloud shadows, and warm sunbeams. Screen and normal blends add the fog, bloom, and rays.
4. A static vignette and fine dither finish the frame. Frames are piped as raw RGB to libx264, converted explicitly to BT.709 limited-range `yuv420p`, and muxed with fast-start.

### Loop check

All renderer phases complete whole cycles. At full resolution in the raw rendered frames, the last frame → first frame change has a mean absolute difference of 0.317 code values, almost identical to the 0.313 change from frame 0 → 1. After encoding, the seam measures 1.37 code values mean, in line with the median of 1.30 at the 1-second keyframe boundaries (ordinary non-keyframe frames sit at 0.35). That step is the H.264 keyframe refresh, not a motion jump. There is no duplicate or ghost frame.

## Source image

The original 4:3 landscape photo in the chat could not be read as a file by the cloud workspace tools. To make the wallpaper, `assets/source.jpg` is a newly generated portrait scene made with an AI image generator to echo the supplied photo: a sunlit peak wrapped in low cloud, heavy storm sky, bright cloud bank on the right, and a dark forested ridge and valley below. It is not the uploaded image. All motion layers are generated procedurally by the included script; no stock footage, AI video service, or external music is used.

To animate a different photo instead, replace `assets/source.jpg` with a portrait image and rerun the renderer. The masks are tuned for this composition, so other crops may need small mask adjustments in `scripts/render_wallpaper.py`.
