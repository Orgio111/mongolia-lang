# In-process generation

From experimental/inference, run:

```sh
python3 -c "from runtime import Service,load; print(Service(load('decoder.mnlm')).generate('abc',8))"
```

Expected continuation is agafbaff. Generate accepts a nonempty string over a–h and a positive output length, with combined length up to 32. It returns newly generated tokens only. Callers may pass timeout in seconds (0–30) and a threading.Event as cancel. Cancellation and deadlines are cooperative at token boundaries. Bounded admission (default one slot, maximum 16) immediately raises Busy when full. TimeoutError and Cancelled release the slot. Metrics record aggregate completions, overloads, cancellations and timeouts. No prompt or output text is logged. No socket is opened. Embedding this API behind a network listener requires a separate authentication, quotas and transport review.
