from tribev2 import TribeModel
import numpy as np
import torch

# Force CPU on Mac because CUDA is only for NVIDIA GPUs.
torch.cuda.is_available = lambda: False

print("Loading model...")

model = TribeModel.from_pretrained(
    "facebook/tribev2",
    cache_folder="./cache"
)

print("Model loaded")

# Extra safety: force all TRIBE/neuralset extractors to CPU when possible.
try:
    for extractor in model.data.extractors.values():
        if hasattr(extractor, "device"):
            extractor.device = "cpu"
        if hasattr(extractor, "_device"):
            extractor._device = "cpu"
    print("Forced extractors to CPU")
except Exception as e:
    print("CPU force warning:", e)

df = model.get_events_dataframe(
    video_path="tiny_sample.mp4"
)

print("Video processed")
print("Dataframe shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())

preds, segments = model.predict(events=df)

print("✅ Prediction done")
print("Prediction shape:", preds.shape)
print("Prediction type:", type(preds))
print("Segments:", segments)

arr = np.asarray(preds)

print("Has NaN:", np.isnan(arr).any())
print("Min:", arr.min())
print("Max:", arr.max())
print("Mean:", arr.mean())
print("Std:", arr.std())

assert arr.ndim == 2, "Prediction should be 2D: time_steps x brain_vertices"
assert arr.shape[0] > 0, "No time steps predicted"
assert arr.shape[1] > 1000, "Brain vertex count looks too small"
assert not np.isnan(arr).any(), "Prediction contains NaN values"

print("✅ TRIBE v2 is working correctly")