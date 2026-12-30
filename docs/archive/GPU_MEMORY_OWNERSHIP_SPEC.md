# Device allocation ownership

The worker owns one CUDA context for one operation. Each successful device allocation
belongs to one noncopyable context owner. Input and output allocations
are distinct. Normal teardown frees output and inputs before destroying the context. Exceptional teardown retires the whole context. On launch failure
or failed synchronization the worker terminates its context before returning
an error to the VM. No device pointer crosses the process boundary.
Future views must keep the allocation alive and carry checked offsets and bounds.
