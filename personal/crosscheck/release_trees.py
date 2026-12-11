"""Reproduce D54's array hashes from the 11 SHA-256-pinned *local public* assets."""
from pathlib import Path
import json
import sys

from evidence import RELEASES
from protocol import canonical, file_at, require, sha


def layout(tree):
    import numpy as np
    def flatten(node, names):
        if hasattr(node, "items"):
            for key in sorted(node):
                yield from flatten(node[key], names + [str(key)])
        else:
            x = np.asarray(node)
            require(x.size > 0 and np.isfinite(x).all(), "empty or nonfinite array")
            yield "/".join(names), x

    items = list(flatten(tree, []))
    return (sum(x.size for name, x in items),
            sha(canonical([(name, x.shape, str(x.dtype)) for name, x in items])),
            sha(canonical([(name, sha(x.tobytes())) for name, x in items])))


def generate(root):
    import pickle
    import numpy as np
    out = {}
    for name, digest in RELEASES.items():
        folder = ("upstream/NeuralActuator/checkpoints/" if (root / "upstream/NeuralActuator/checkpoints" / name).is_file()
                  else "extra_weights/")
        data = file_at(root, folder+name).read_bytes()
        require(sha(data) == digest, "untrusted release")
        payload = pickle.loads(data)
        a, b = layout(payload["params"]), layout(payload["ema_params"])
        require(a[:2] == b[:2], "raw/EMA layout mismatch")
        if name.startswith("franka"):
            require("feature_mean" not in payload and "feature_std" not in payload, "Franka normalization")
            norm = "NA"
        else:
            norm = "42" if name.startswith("so101") else "36"
            for key in ("feature_mean", "feature_std"):
                x = np.asarray(payload[key])
                require(x.size == int(norm) and np.isfinite(x).all(), "normalization dimensions")
                if key == "feature_std":
                    require((x > 0).all(), "normalization scale")
        out[name] = dict(name=name, parameters=str(a[0]), finite="True", layout_sha256=a[1],
                         params_sha256=a[2], ema_params_sha256=b[2], normalization_dimension=norm)
    return out


if __name__ == "__main__":
    print(json.dumps(generate(Path(sys.argv[1]).resolve()), indent=2))
