# Vehicle detection annotation guidelines (v1)

These rules keep labels consistent across annotators. They do not replace
owner acceptance of the final dataset.

## Classes

| ID | Name | Include | Do not include |
|---:|---|---|---|
| 0 | car | cars, SUVs, sedans, hatchbacks, vans, pickups, taxis | buses, trucks, two-wheelers |
| 1 | bus | city buses, coaches, minibuses | trucks, large vans, cars |
| 2 | truck | lorries, tippers, tankers, tractor-trailers, delivery trucks | buses, pickups, small vans |
| 3 | motorcycle | motorcycles, scooters, mopeds | bicycles, three-wheelers |

Never relabel a bus as a truck (or the reverse) to make the metrics look better.
If a vehicle is genuinely ambiguous, follow the visible body type: a passenger
body with rows of windows is a bus; a cargo body or cab with a load bed/trailer
is a truck. Record the ambiguity in the dataset notes instead of guessing.

## Boxes

- Draw one tight box around each visible vehicle body.
- Include mirrors and visible cargo only when they are part of the vehicle.
- Do not include the shadow, road markings, tow hitch or a detached trailer.
- If a vehicle is partly outside the frame, label the visible part.
- If a vehicle is heavily occluded and its class cannot be established, skip it
  and add a note; do not invent a class.
- Label distant vehicles only when a human can identify the class at native
  resolution. Tiny unidentifiable blobs are background.
- Empty frames and frames with no target vehicles are valid and useful; leave
  the label file absent or empty.

## Label format

One object per line:

```text
class_id x_center y_center width height
```

All coordinates are normalised to the image width/height and must satisfy
`0 <= value <= 1`, with positive width and height. The validator rejects boxes
whose edges fall outside the image.

## Frame selection and splits

- Extract frames from real recordings; keep the native aspect ratio.
- Name files `<recording-or-session-or-visit>__<frame>.<ext>`.
- Split by the prefix before `__`, never by adjacent frames. One visit,
  recording or session must belong to exactly one of train, val or test.
- Keep the test split untouched until final evaluation. Do not tune
  confidence, NMS IoU or image size on test.
- Cover day, night, shade, glare, front, side, rear, partial occlusion,
  distant and near vehicles, truck/bus together, and empty road.
- Do not use synthetic clips as accuracy evidence.

## Review checklist

1. Run `python tools/validate_dataset.py datasets/vehicle_detection_v1 --require-images`.
2. Resolve every error: undecodable images, invalid labels, class IDs, orphan
   labels, exact/near duplicates and split leakage.
3. Review a random sample visually, including at least 20 truck/bus pairs.
4. Freeze the test split and record its SHA-256 manifest before evaluation.
5. Update `dataset_manifest.json` (`status`, `split_counts`, `sources`,
   `image_scenarios`) without claiming accuracy before evaluation.
