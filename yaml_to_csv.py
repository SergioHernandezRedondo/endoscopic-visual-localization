import sys

def yaml_to_csv(path):
    params = {}

    with open(path, "r") as f:
        for line in f:
            if line.startswith("Camera.") and ":" in line:
                key, value = line.split(":", 1)
                params[key.strip()] = value.strip()

    keys = ["fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4"]

    return ",".join(params[f"Camera.{key}"] for key in keys)


if __name__ == "__main__":
    print(yaml_to_csv(sys.argv[1]))
