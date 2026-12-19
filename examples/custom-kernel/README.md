# custom-kernel

A fused scale-and-relu kernel with tests that pin its behaviour.

```
tpt test examples/custom-kernel/main.tpts
```

Expected output:

```
test scaled_relu_clamps_negatives ... ok
test scale_of_one_is_identity_for_positives ... ok

test result: 2 passed, 0 failed, 0 skipped
```

`scaled_relu` is `@requires_gpu(true)`, but the tests call it through the host
interpreter. Its CPU semantics are checked here. Running it on a device is a
separate step that needs hardware.
