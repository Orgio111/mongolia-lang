"""Single client, CPU, warm model; one time sample per independent request."""
import math
import platform
import resource
from pathlib import Path
from statistics import median
from time import perf_counter
from runtime import Service, load

model = Service(load(Path(__file__).with_name("decoder.mnlm")))
print(platform.platform(), platform.machine(), platform.python_version())
for count in (1, 8):
    samples = []
    for i in range(110):
        start = perf_counter()
        output = model.generate("abc", count)
        elapsed = perf_counter() - start
        assert output == "agafbaff"[:count]
        if i >= 10:
            samples.append(elapsed)
    samples.sort()
    print(f"{count} output token(s), n=100, p50={median(samples)*1000:.4f} ms, "
          f"p95={samples[math.ceil(.95*len(samples))-1]*1000:.4f} ms, "
          f"aggregate output tokens/s={count*len(samples)/sum(samples):.1f}")
print("Linux process max RSS (KiB)", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
