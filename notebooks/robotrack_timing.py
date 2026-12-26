"""One isolated, cold run per pipeline, on the same first Franka clip with robot queries."""
from pathlib import Path
import tempfile
import subprocess
import sys
import time
import json


def measure():
    # Separate interpreters keep JAX and torch dependencies independent.
    times = {}
    with tempfile.TemporaryDirectory() as work:
        for pipeline, script in [
            ('TAP-Net', 'import robotrack_tap as run'),
            ('RoMa v2 + Adaptive Chain + Hierarchy', 'import robotrack_fields as fields, robotrack_masks as masks, robotrack_eval as run')
        ]:
            cmd = f"""
{script}
from pathlib import Path
from robotrack_data import clips
name = list(clips)[1]
run.CACHE = Path({work!r})
"""
            if pipeline == 'TAP-Net':
                cmd += "run.clips = [name]; run.run()"
            else:
                cmd += """
fields.CACHE = masks.CACHE = run.CACHE
fields.clips = masks.clips = [name]
fields.generate()
masks.segment()
run.evaluate(1,name)
"""
            start = time.perf_counter()
            subprocess.run([sys.executable,'-c',cmd], cwd=Path(__file__).parent, check=True)
            times[pipeline] = round(time.perf_counter()-start,2)
    print(times)
    (Path(__file__).parent/'results/robotrack_timing.json').write_text(json.dumps(times,indent=2)+'\n')


if __name__ == '__main__':
    measure()
