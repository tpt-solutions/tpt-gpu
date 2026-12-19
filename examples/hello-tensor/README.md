# hello-tensor

The smallest useful TPT Script program: one annotated function and three tests.

```
tpt test examples/hello-tensor/main.tpts
```

Expected output (the test names are the function names):

```
test add_of_two_vectors ... ok
test length_and_sum ... ok
test scalar_arithmetic_is_exact ... ok

test result: 3 passed, 0 failed, 0 skipped
```

`add` is annotated `@requires_gpu(true)`, so it is not run by `tpt test`. The tests
call the CPU semantics of `tpt.add` directly.

Run `tpt --help` to see the other subcommands.
