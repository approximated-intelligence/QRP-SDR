import json
import sys
from pathlib import Path

import pcbnew

b = pcbnew.LoadBoard(sys.argv[1])
Path(sys.argv[2]).write_text(
    json.dumps(
        {
            f.GetReference(): [
                round(pcbnew.ToMM(f.GetPosition().x), 2),
                round(pcbnew.ToMM(f.GetPosition().y), 2),
                b.GetLayerName(f.GetLayer()),
                f.GetValue(),
            ]
            for f in b.GetFootprints()
        }
    ),
    encoding="utf-8",
)
