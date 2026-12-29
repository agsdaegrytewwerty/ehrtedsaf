# Mesa 26.2.3 D3D12 fix

The [patch](0001-pb-slab-avoid-provider-callbacks-under-lock.patch) moves provider callbacks outside the slab manager lock to prevent a deadlock during buffer reclamation.

Run the allocator tests from the repository root.

```sh
python3 -m unittest discover -s tests -p 'test_mesa_*.py' -v
```

Rebuild the Linux image before deploying the worker. Verify that EEVEE loads the patched libraries on an NVIDIA WSL host, then test Cycles on the same GPU.

The [test fixture](../../tests/mesa/upstream/pb_bufmgr_slab.c) is unmodified Mesa 26.2.3 and retains the VMware permission notice.
