LABEL_MAP = {
    0: "safe",
    1: "unsafe",
}

def get_label_name(idx):
    return LABEL_MAP.get(idx, f"unknown_{idx}")

def get_all_labels():
    return list(LABEL_MAP.values())
