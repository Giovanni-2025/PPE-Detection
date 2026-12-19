# Architecture & Algorithm Reference

This document details the classical computer vision pipeline implemented in [`ppe_detection_final.ipynb`](../ppe_detection_final.ipynb). All image processing uses only **OpenCV** (`cv2`) and **NumPy** (`numpy`).

---

## End-to-End Pipeline

`detect(photo)` checks the head and torso separately:
- **Helmet pass**: calls `find_helmet(photo)` to normalize brightness, extract the head search region, segment helmet colors, and validate helmet shapes.
- **Vest pass**: runs on the original BGR photo using `region(photo, "torso")` and `VEST_FILTER = "central_or_color"` to extract the torso search box, vest color mask, pale mask, and reflective-strip mask.

```mermaid
flowchart TD
    A["Input BGR Image (>= 32x32)"] --> B["Helmet Pass: find_helmet"]
    A --> C["Vest Pass: original BGR image"]
    B --> D["Resize (max side 320px) + 3x3 Median Blur"]
    C --> E["Resize (max side 320px) + 5x5 Median Blur (torso)"]
    D --> F["Foreground Estimation + Head ROI"]
    E --> G["Foreground Estimation + Torso ROI"]
    F --> H["HSV Thresholding (White, Yellow, Blue, Red)"]
    H --> I["Morphological Close/Open + Canny Edge Check"]
    I --> J["Helmet Decision"]
    G --> K["HSV Vest Fabric + Pale Region Masks"]
    K --> L["Directional Line Opening (Reflective Strips)"]
    L --> M["vest_rules(central_or_color)"]
    M --> N["Vest Decision"]
```

---

## Stage-by-Stage Breakdown

### 1. Input Validation & Resizing (`detect`, `region`)
- `detect(photo)` verifies that `photo` is not `None` and that its shortest side is at least `32` pixels (`read_photo()` decodes inputs as 3-channel BGR via `cv2.IMREAD_COLOR`).
- `region(image, part)` downscales the image with `cv2.INTER_AREA` so the longest side is at most `320 px` (`scale = min(1, 320 / max(height, width))`).
- Applies a `3 × 3` median blur for foreground/head processing and a `5 × 5` median blur for torso HSV segmentation.

### 2. Plain-Background Foreground Estimation (`foreground`)
- Samples border pixels (top, bottom, left, right edges) and computes their median BGR color.
- If at least `60%` of border pixels are within a max-channel distance `< 36` of the median, the image is treated as having a plain background.
- Thresholds the per-pixel distance map at a fixed distance of 36, cleans it morphologically (`clean`: `3×3` open then close), and keeps the largest external contour if:
  - Height `>= 0.40 * image_height`
  - Horizontal center lies in `(0.18, 0.82) * image_width`
  - Area share lies in `(0.08, 0.80)` of the image
- Dilates the filled contour twice (`3×3` kernel) to produce the foreground mask and bounding box `bounds`.

### 3. Head & Torso Search Regions (`region`)
- **With foreground bounds `(x, y, w, h)`**:
  - **Head box**: `[x - 0.10w, y - 0.09h]` to `[x + 1.10w, y + 0.33h]` (clamped to image bounds)
  - **Torso box**: `[x, y + 0.22h]` to `[x + w, y + 0.76h]`
- **Fallback (complex background, `bounds is None`)**:
  - **Head box**: `x in [0.15W, 0.85W]`, `y in [0, 0.37H]`
  - **Torso box**: `x in [0.14W, 0.86W]`, `y in [0.23H, 0.78H]`

### 4. Helmet Preprocessing & Detection (`find_helmet`, `helmet_candidate`)
- **Brightness Normalization**:
  - Converts BGR → YCrCb, applies `cv2.equalizeHist` to the luminance (`Y`) channel only, blends `0.55 * original + 0.45 * equalized`, converts back to BGR, and applies a `3 × 3` Gaussian blur.
- **Color Segmentation (HSV on head ROI via `HELMET_HSV` & `color_mask`)**:
  - **White**: low saturation (`S <= 78`) and fixed value `V >= 137`
  - **Yellow**: `H in [12, 44], S >= 86, V >= 110`
  - **Blue**: `H in [87, 132], S >= 110, V >= 86`
  - **Red**: `H in [0, 9] U [167, 179], S >= 145, V >= 111`
- **Mask Cleanup (`clean`, `helmet=True`)**: intersects with the cropped foreground mask (when foreground covers `>= 12%` of the ROI), then applies `3×3` closing followed by `3×3` opening.
- **Shape & Edge Verification (`helmet_candidate`)**:
  - Computes Canny edges (`55, 125`) on the grayscale head ROI and dilates by `3×3`.
  - Accepts a contour only if all criteria hold:
    - Area share in `[0.006, 0.48]` of head ROI
    - Aspect ratio `w / h` in `[0.98, 4.5]`
    - Center in `x: (0.13W, 0.87W)` and `y <= 0.77H`
    - Extent `area >= 0.43 * w * h`
    - Circularity `4 * pi * area / perimeter^2 >= 0.30`
    - At least `35%` of contour boundary pixels overlap the dilated Canny edge band.

### 5. Vest Segmentation & Reflective Strips (`vest_shape`, `reflective_strips`, `vest_rules`)
- **Torso Masks**:
  - `fabric`: high-visibility yellow/orange/green (`H in [3, 55], S >= 85, V >= 112`), cleaned via `clean`.
  - `pale`: low-saturation bright regions (`S <= 90, V >= 147`), cleaned via `clean`.
- **Reflective Strip Detection (`reflective_strips`)**:
  - Combines `fabric` with red vest fabric (`H in [0, 5] U [162, 179], S >= 125, V >= 100`) and requires total fabric `>= 4.5%` of the torso ROI.
  - Restricts candidate bright pixels (`pale`, plus bright yellow near red fabric) to a neighborhood around the colored fabric (`radius = max(2, round(0.055 * width))`).
  - Applies directional morphological opening with 4 line kernels (horizontal, vertical, and two diagonals of length `max(5, round(0.10 * width))`).
  - Accepts elongated contours (`long >= 0.15 * width`, `1 <= short <= 0.055 * height`, `long >= 3 * short`) that have at least `22%` local colored fabric support around their bounding box.
- **Vest Shape Check (`vest_shape`)**:
  - Checks external contours centered in `(0.16W, 0.84W)` with `h >= 0.21H`, `w >= 0.14W`.
  - Passes if area share is in `[0.095, 0.72]`, or in `[0.041, 0.095)` with at least `10%` pale pixels inside its bounding box.
- **Vest Filter Modes (`vest_rules`)**:

| Mode | Rule |
| --- | --- |
| **`central_or_color`** *(default)* | `central_strip or vest_shape(open_7x7(fabric), pale)` |
| `original` | `vest_shape(fabric, pale) or any(strips)` |
| `strip_only` | `any(strips)` |
| `color_only` | `vest_shape(fabric, pale)` |
| `color_and_strip` | `vest_shape(fabric, pale) and any(strips)` |
| `central_strip` | `strips` intersects central torso box (`y: 12%–88%`, `x: 20%–80%`) |
| `strong_color` | `vest_shape(open_7x7(fabric), pale)` |
| `strip_in_gap` | `central_strip` and strip pixels are flanked by fabric along at least one axis |
| `gap_or_color` | `(central_strip and gap_support) or vest_shape(open_7x7(fabric), pale)` |

---

## Return Value (`detect`)

`detect(photo)` returns a dictionary with:
- `"helmet"`: `bool` — final helmet detection decision.
- `"vest"`: `bool` — final vest decision from `rules[VEST_FILTER]`.
- `"rules"`: `dict[str, bool]` — outcomes for all nine vest rules.
- `"head"`, `"torso"`: `(left, top, right, bottom)` search boxes in original image coordinates.
- `"helmet_masks"`: `[raw_helmet, accepted_helmet]` binary masks.
- `"vest_masks"`: `[raw_vest, cleaned_fabric, reflective_strips]` binary masks.
