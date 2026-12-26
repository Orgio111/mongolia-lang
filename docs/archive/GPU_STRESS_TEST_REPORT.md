# Host driver simulation

tools/cuda/check_host.sh passed. Eight concurrent independent worker processes returned
the VM oracle. A 96-byte cap admitted the 2×2 product; a 95-byte cap rejected it.
Zero, malformed and overflowing settings were rejected. An unavailable ordinal,
second allocation failure and event synchronization failure propagated errors. The
injected OOM and event failures each retired one context and published no result.
These tests cover process isolation. Cross-process aggregate quotas, same-context
concurrency and real device lifetime correctness remain unverified.
