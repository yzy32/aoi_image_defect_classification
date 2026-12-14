"""Class labels in dataset label order."""

AIDEA_CLASSES = (
    "normal", "void", "horizontal defect", "vertical defect", "edge defect", "particle",
)

MAGNETIC_CLASSES = ("Free", "Blowhole", "Break", "Crack", "Fray", "Uneven")

DATASET_CLASSES = {"aidea": AIDEA_CLASSES, "magnetic": MAGNETIC_CLASSES}
